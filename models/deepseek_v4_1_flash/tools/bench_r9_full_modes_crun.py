#!/usr/bin/env python3
"""Round 9: Complete real-weight AX8860 CRUN coverage for all 6 layer modes + DSpark mtp.0.

Measures:
  - Attention modes not yet measured in Rounds 4-8:
      * L3  (reuse_r2, 15 layers): 4K & 64K at T=4 & T=8
      * L20 (publish,   1 layer ): 4K & 64K at T=4 & T=8 (+ 64K share_verify_index=True)
      * L21 (reuse_r1, 15 layers): 4K & 64K at T=4 & T=8
      * L24 (reindex,   4 layers): 4K & 64K at T=4 & T=8 (+ 64K share_verify_index=True)
  - DSpark draft `mtp.0` (represents 3 next-n layers):
      * `mtp.0` SWA Attention (real `mtp.0.attn.*` weights): T=4 & T=8
      * `mtp.0` MoE (real `mtp.0.ffn.*` weights, 32 MXFP4 experts/chip, top_k=3):
        T=4, T=16, T=20 (+aff), T=32, T=40 (+aff)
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

sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/axnn")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/ax-kernels")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/ax-dsl-kernels")

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
from ax_kernels.deepseek_v4_1_flash_c4.cache import verification_buffers
from ax_kernels.deepseek_v4_1_flash_c4.weights import (
    Checkpoint,
    DEFAULT_CHECKPOINT,
    pack_router_shared,
    store_expert_projection,
)
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.tools.bench_r7_eu_opt_crun import analyze_eu_bubbles, make_inputs


def bind_mtp_layer(ckpt: Checkpoint, mtp_idx: int, rank: int, *, branch: str) -> dict:
    """Bind real DSpark `mtp.{mtp_idx}` weights using unmodified c4 packing helpers."""
    base = f"mtp.{mtp_idx}."
    prefix = "attn" if branch == "attention" else "ffn"
    res: dict = {}
    res["hc"], res["hc_scale"] = ckpt.matrix(base + f"hc_{prefix}_fn")
    res["base"] = ckpt.vector(base + f"hc_{prefix}_base").float()
    res["gain"] = ckpt.vector(base + f"hc_{prefix}_scale").float()
    res["norm"] = ckpt.vector(base + f"{prefix}_norm.weight")

    if branch == "attention":
        for k in ("wc", "sc", "wg", "sg", "nc", "wk", "sk", "nk", "wi", "si", "wh", "sh"):
            res[k] = None
        ap = base + "attn."
        res["wqa"], res["sqa"] = ckpt.matrix(ap + "wq_a.weight")
        res["wqb"], res["sqb"] = ckpt.matrix(ap + "wq_b.weight")
        res["wkv"], res["skv"] = ckpt.matrix(ap + "wkv.weight")
        res["woa"], res["soa"] = ckpt.matrix(ap + "wo_a.weight")
        res["wob"], res["sob"] = ckpt.matrix(ap + "wo_b.weight")
        res["nq"] = ckpt.vector(ap + "q_norm.weight")
        res["nkv"] = ckpt.vector(ap + "kv_norm.weight")
        res["sink"] = ckpt.vector(ap + "attn_sink").bfloat16()
        return res

    def shared_w(proj: str):
        return ckpt.matrix(base + f"ffn.shared_experts.{proj}.weight", rank=rank, split=1 if proj == "w2" else 0)

    res["router_shared_gate_up"], res["router_shared_scale"] = pack_router_shared(
        ckpt.matrix(base + "ffn.gate.weight"), shared_w("w1"), shared_w("w3")
    )
    res["bias"] = ckpt.vector(base + "ffn.gate.bias")
    res["shared_down"], res["shared_down_scale"] = shared_w("w2")
    # DSpark MTP has 128 total experts -> 32 per EP4 rank.
    local_experts = 32
    for local in range(local_experts):
        ep = base + f"ffn.experts.{rank * local_experts + local}."
        for proj in ("w1", "w3", "w2"):
            store_expert_projection(res, local, local_experts, proj, ckpt.matrix(ep + proj + ".weight"))
    return res


def run_attn_case(case: str, layer: int, ctx_len: int, rows: int, share_idx: bool, is_mtp: bool, out_dir: Path) -> dict:
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    if is_mtp:
        weights = bind_mtp_layer(ckpt, 0, 0, branch="attention")
        state = cache_operands(0, ctx_len, rows, random_history=True)
    else:
        weights = ckpt.bind_layer(layer, 0, branch="attention", verify=True)
        state = cache_operands(layer, ctx_len, rows, random_history=True)

    dump_dir = Path("/tmp/r9_crun") / case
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

    g = torch.Generator().manual_seed(8860 + layer)
    n_groups = max(1, rows // 4)
    base_g = torch.randn((n_groups, 1, 4, 5120), generator=g)
    delta_g = torch.randn((n_groups, 4, 4, 5120), generator=g)
    residual = (0.85 * base_g + 0.52 * delta_g).reshape(rows, 4, 5120).bfloat16().contiguous()

    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1.0
    next_pre = torch.empty_like(pre)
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
    m = analyze_eu_bubbles(dump_dir)
    shutil.rmtree(dump_dir, ignore_errors=True)
    m.update({
        "case": case,
        "kind": "mtp_attn" if is_mtp else "attn",
        "layer": "mtp.0" if is_mtp else layer,
        "ctx_len": ctx_len,
        "rows": rows,
        "share_verify_index": share_idx,
        "wall_s": round(wall, 2),
        "partial_rms": round(partial.float().square().mean().sqrt().item(), 6),
        "partial_sha256": hashlib.sha256(partial.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{case}.json").write_text(json.dumps(m, indent=2))
    print(f"DONE {case}: sim_us={m.get('sim_us')} wall={m['wall_s']}s rms={m['partial_rms']}", flush=True)
    return m


def run_mtp_moe_case(case: str, rows: int, affinity: bool, out_dir: Path) -> dict:
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = bind_mtp_layer(ckpt, 0, 0, branch="moe")

    dump_dir = Path("/tmp/r9_crun") / case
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
        opt_prune_ratio=0.0,
        top_k=3,
    )
    wall = time.perf_counter() - t0
    partial = scratch["partial"].clone()
    m = analyze_eu_bubbles(dump_dir)
    shutil.rmtree(dump_dir, ignore_errors=True)
    m.update({
        "case": case,
        "kind": "mtp_moe",
        "layer": "mtp.0",
        "rows": rows,
        "affinity": affinity,
        "top_k": 3,
        "local_experts": 32,
        "wall_s": round(wall, 2),
        "us_per_token": round(m.get("sim_us", 0.0) / rows, 2),
        "partial_rms": round(partial.float().square().mean().sqrt().item(), 6),
        "partial_sha256": hashlib.sha256(partial.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{case}.json").write_text(json.dumps(m, indent=2))
    print(f"DONE {case}: sim_us={m.get('sim_us')} us/tok={m['us_per_token']} wall={m['wall_s']}s rms={m['partial_rms']}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("attn", "mtp_attn", "mtp_moe"), required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--share-idx", action="store_true")
    ap.add_argument("--affinity", action="store_true")
    ap.add_argument("--out-dir", default="/data/zhangbing/workspace/codex_debug/dsv41_rba/r9_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.kind == "mtp_moe":
        run_mtp_moe_case(args.case, args.rows, args.affinity, out_dir)
    else:
        run_attn_case(args.case, args.layer, args.ctx, args.rows, args.share_idx, args.kind == "mtp_attn", out_dir)


if __name__ == "__main__":
    main()
