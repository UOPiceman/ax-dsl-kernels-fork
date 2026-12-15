#!/usr/bin/env python3
"""Round 8: Real-weight AX8860 CRUN A/B for:
  1. Lever #5: Dynamic Top-K Expert Pruning (opt_prune_ratio in moe_opt.py) at T=20 (4x5) and T=40 (8x5).
  2. Lever #2: 64K DSpark Speculative Window Shared Indexer (opt_share_verify_index in attention_opt.py) at T=4 & T=8.

Saves per-case CRUN metrics + output tensors so exact Cosine Similarity & speedup vs baseline are reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import axnn.dsl as ax

from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
from ax_kernels.deepseek_v4_1_flash_c4.cache import verification_buffers
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint, DEFAULT_CHECKPOINT

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.tools.bench_r7_eu_opt_crun import analyze_eu_bubbles, make_inputs


def run_moe(case: str, rows: int, prune_ratio: float, affinity: bool, out_dir: Path) -> dict:
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = ckpt.bind_layer(2, 0, branch="moe", verify=True)

    dump_dir = Path("/tmp/r8_crun") / case
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_dsl_perf=True,
        dump_path=dump_dir,
    )(moe_opt.func)

    residual = make_inputs(rows, affinity)
    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1.0
    next_pre = torch.empty_like(pre)
    valid = torch.ones(rows, dtype=torch.uint8)
    scratch = {
        "partial": torch.empty(rows, 5120, dtype=torch.bfloat16),
        "post": torch.empty(rows, 4, dtype=torch.float32),
        "comb": torch.empty(rows, 4, 4, dtype=torch.float32),
    }

    t0 = time.perf_counter()
    runner[4, 4](
        residual=residual,
        incoming_pre=pre,
        valid=valid,
        **weights,
        **scratch,
        next_pre=next_pre,
        rank=0,
        opt_k_prefetch=False,
        opt_lanes16=False,
        opt_prune_ratio=prune_ratio,
    )
    wall = time.perf_counter() - t0
    partial = scratch["partial"].clone()
    torch.save(partial, out_dir / f"{case}.pt")

    m = analyze_eu_bubbles(dump_dir)
    m.update({
        "case": case,
        "kind": "moe",
        "rows": rows,
        "prune_ratio": prune_ratio,
        "affinity": affinity,
        "wall_s": round(wall, 2),
        "us_per_token": round(m.get("sim_us", 0.0) / rows, 2),
        "partial_rms": round(partial.float().square().mean().sqrt().item(), 6),
        "partial_sha256": hashlib.sha256(partial.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
    })
    shutil.rmtree(dump_dir, ignore_errors=True)
    return m


def run_attn_64k(case: str, rows: int, share_idx: bool, out_dir: Path) -> dict:
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = ckpt.bind_layer(2, 0, branch="attention", verify=True)

    dump_dir = Path("/tmp/r8_crun") / case
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_dsl_perf=True,
        dump_path=dump_dir,
    )(attention_opt.func)

    # Realistic consecutive DSpark tokens within each 4-token request group share contextual direction.
    g = torch.Generator().manual_seed(8860)
    n_groups = rows // 4
    base_g = torch.randn((n_groups, 1, 4, 5120), generator=g)
    delta_g = torch.randn((n_groups, 4, 4, 5120), generator=g)
    residual = (0.85 * base_g + 0.52 * delta_g).reshape(rows, 4, 5120).bfloat16().contiguous()

    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1.0
    next_pre = torch.empty_like(pre)
    state = cache_operands(2, 65536, rows, random_history=True)
    scratch = verification_buffers(state, weights, main_rows=rows)

    t0 = time.perf_counter()
    runner[4, 4](
        residual=residual,
        incoming_pre=pre,
        **weights,
        **state,
        **scratch,
        next_pre=next_pre,
        query_start=0,
        opt_prefetch_q_all_index=True,
        opt_shard_index=False,
        opt_share_verify_index=share_idx,
    )
    wall = time.perf_counter() - t0
    partial = scratch["partial"].clone()
    torch.save(partial, out_dir / f"{case}.pt")

    m = analyze_eu_bubbles(dump_dir)
    m.update({
        "case": case,
        "kind": "attn_64k",
        "rows": rows,
        "share_verify_index": share_idx,
        "wall_s": round(wall, 2),
        "partial_rms": round(partial.float().square().mean().sqrt().item(), 6),
        "partial_sha256": hashlib.sha256(partial.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
    })
    shutil.rmtree(dump_dir, ignore_errors=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("moe", "attn"), required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--prune-ratio", type=float, default=0.0)
    ap.add_argument("--affinity", type=int, default=0)
    ap.add_argument("--share-idx", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.kind == "moe":
        res = run_moe(args.case, args.rows, args.prune_ratio, bool(args.affinity), args.out_dir)
    else:
        res = run_attn_64k(args.case, args.rows, bool(args.share_idx), args.out_dir)
    (args.out_dir / f"{args.case}.json").write_text(json.dumps(res, indent=2))
    print(f"DONE {args.case}: sim_us={res.get('sim_us')} rms={res.get('partial_rms')}", flush=True)


if __name__ == "__main__":
    main()
