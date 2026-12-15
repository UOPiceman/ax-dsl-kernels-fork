#!/usr/bin/env python3
"""CRUN / PYRUN A/B benchmark for optimized c4 kernels in ax-dsl-kernels/models/deepseek_v4_1_flash.

Evaluates real DeepSeek-V4.1-Flash checkpoint weights (/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash):
  1. Attention Verify T=4 (Layer 2 full & Layer 24 reindex): baseline c4 vs attention_opt
     (opt_prefetch_q_all_index + opt_shard_index) -> CRUN cycles, us, DDR bytes, MBU, SHA-256 N0 check.
  2. MoE Verify (Layer 2): baseline c4 T=8 (forced pad for DSpark block_size=5) vs moe_opt native T=5
     -> CRUN cycles, us, DDR bytes, MBU, numerical match on the 5 live tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import axnn.dsl as ax
from ax_kernels.utils import token_slice

from ax_kernels.deepseek_v4_1_flash_c4.attention import attention as base_attention
from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
from ax_kernels.deepseek_v4_1_flash_c4.cache import verification_buffers
from ax_kernels.deepseek_v4_1_flash_c4.moe import moe as base_moe
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint, DEFAULT_CHECKPOINT
from ax_kernels.deepseek_v4_1_flash_c4.workload import workspace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt


def parse_crun_dump(dump_dir: Path) -> dict:
    out = {}
    bc_path = dump_dir / "build_context.json"
    if bc_path.exists():
        bc = json.loads(bc_path.read_text())
        out["simulator_cycles"] = bc.get("simulator_cycles")
        out["conv_duty_cycle"] = bc.get("conv_duty_cycle")
        gi = bc.get("npu_graph_info", {})
        if isinstance(gi, dict):
            out["ddr_bytes"] = gi.get("total_ddr_bytes") or gi.get("ddr_bytes")
            out["mbu"] = gi.get("mbu")
    tr_path = dump_dir / "simulator_cycle_trace.json"
    if tr_path.exists():
        data = json.loads(tr_path.read_text())
        events = data["traceEvents"] if isinstance(data, dict) else data
        end_us = max((e.get("ts", 0) + e.get("dur", 0) for e in events if "ts" in e and "dur" in e), default=0.0)
        min_us = min((e.get("ts", 0) for e in events if "ts" in e and "dur" in e and e.get("dur", 0) > 0), default=0.0)
        out["sim_us"] = round(end_us - min_us, 3)
        out["trace_events"] = len(events)
    return out


def sha256_bf16(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def run_attention_case(
    *,
    program,
    layer: int,
    prefix: int,
    rows: int,
    rank: int,
    mode_str: str,
    dump_dir: Path,
    weights: dict,
    extra_kwargs: dict | None = None,
) -> tuple[torch.Tensor, dict]:
    phase = ax.RunMode(mode_str)
    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=phase,
        enable_cache=False,
        dump_dsl_perf=(phase == ax.RunMode.CRUN),
        dump_path=dump_dir,
    )(program.func)
    dump_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(8860)
    residual = torch.randn((rows, 4, 5120), generator=g).bfloat16()
    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1
    next_pre = torch.empty_like(pre)
    owned = token_slice(rank, 4, rows)
    main_rows = owned.stop - owned.start
    state = cache_operands(layer, prefix, rows, random_history=True)
    scratch = verification_buffers(state, weights, main_rows=main_rows)
    kw = dict(extra_kwargs or {})
    runner[4, 4](
        residual=residual,
        incoming_pre=pre,
        **weights,
        **state,
        **scratch,
        next_pre=next_pre,
        query_start=owned.start,
        **kw,
    )
    partial = scratch["partial"].clone()
    metrics = parse_crun_dump(dump_dir) if phase == ax.RunMode.CRUN else {}
    metrics["partial_sha256"] = sha256_bf16(partial)
    metrics["partial_rms"] = round(partial.float().square().mean().sqrt().item(), 6)
    return partial, metrics


def run_moe_case(
    *,
    program,
    rows: int,
    live_rows: int,
    rank: int,
    mode_str: str,
    dump_dir: Path,
    weights: dict,
) -> tuple[torch.Tensor, dict]:
    phase = ax.RunMode(mode_str)
    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=phase,
        enable_cache=False,
        dump_dsl_perf=(phase == ax.RunMode.CRUN),
        dump_path=dump_dir,
    )(program.func)
    dump_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(8860)
    res8 = torch.randn((8, 4, 5120), generator=g).bfloat16()
    residual = res8[:rows].contiguous()
    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1
    next_pre = torch.empty_like(pre)
    valid = torch.zeros(rows, dtype=torch.uint8)
    valid[:live_rows] = 1
    scratch = {
        "partial": torch.empty(rows, 5120, dtype=torch.bfloat16),
        "post": torch.empty(rows, 4, dtype=torch.float32),
        "comb": torch.empty(rows, 4, 4, dtype=torch.float32),
    }
    runner[4, 4](
        residual=residual,
        incoming_pre=pre,
        valid=valid,
        **weights,
        **scratch,
        next_pre=next_pre,
        rank=rank,
    )
    partial = scratch["partial"][:live_rows].clone()
    metrics = parse_crun_dump(dump_dir) if phase == ax.RunMode.CRUN else {}
    metrics["partial_sha256"] = sha256_bf16(partial)
    metrics["partial_rms"] = round(partial.float().square().mean().sqrt().item(), 6)
    return partial, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("PYRUN", "CRUN"), default="CRUN")
    ap.add_argument("--dump-root", type=Path, default=Path("/tmp/c4_opt_ab"))
    ap.add_argument("--case", choices=("all", "l2_attn", "l24_attn", "l2_moe_t5"), default="all")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    report = {"mode": args.mode, "cases": {}}

    if args.case in ("all", "l2_attn"):
        w = ckpt.bind_layer(2, 0, branch="attention", verify=True)
        p_base, m_base = run_attention_case(
            program=base_attention, layer=2, prefix=4096, rows=4, rank=0,
            mode_str=args.mode, dump_dir=args.dump_root / "l2_base", weights=w,
        )
        p_opt, m_opt = run_attention_case(
            program=attention_opt, layer=2, prefix=4096, rows=4, rank=0,
            mode_str=args.mode, dump_dir=args.dump_root / "l2_opt", weights=w,
            extra_kwargs={"opt_prefetch_q_all_index": True, "opt_shard_index": True},
        )
        max_diff = (p_base.float() - p_opt.float()).abs().max().item()
        report["cases"]["l2_full_v4_4k"] = {
            "base": m_base,
            "opt": m_opt,
            "bit_exact": torch.equal(p_base, p_opt),
            "max_abs_diff": max_diff,
            "speedup": round(m_base["sim_us"] / m_opt["sim_us"], 3) if "sim_us" in m_base and m_opt.get("sim_us") else None,
        }

    if args.case in ("all", "l24_attn"):
        w = ckpt.bind_layer(24, 0, branch="attention", verify=True)
        p_base, m_base = run_attention_case(
            program=base_attention, layer=24, prefix=4096, rows=4, rank=0,
            mode_str=args.mode, dump_dir=args.dump_root / "l24_base", weights=w,
        )
        p_opt, m_opt = run_attention_case(
            program=attention_opt, layer=24, prefix=4096, rows=4, rank=0,
            mode_str=args.mode, dump_dir=args.dump_root / "l24_opt", weights=w,
            extra_kwargs={"opt_prefetch_q_all_index": True, "opt_shard_index": True},
        )
        max_diff = (p_base.float() - p_opt.float()).abs().max().item()
        report["cases"]["l24_reindex_v4_4k"] = {
            "base": m_base,
            "opt": m_opt,
            "bit_exact": torch.equal(p_base, p_opt),
            "max_abs_diff": max_diff,
            "speedup": round(m_base["sim_us"] / m_opt["sim_us"], 3) if "sim_us" in m_base and m_opt.get("sim_us") else None,
        }

    if args.case in ("all", "l2_moe_t5"):
        w = ckpt.bind_layer(2, 0, branch="moe", verify=True)
        p_base, m_base = run_moe_case(
            program=base_moe, rows=8, live_rows=5, rank=0,
            mode_str=args.mode, dump_dir=args.dump_root / "l2_moe_t8_base", weights=w,
        )
        p_opt, m_opt = run_moe_case(
            program=moe_opt, rows=5, live_rows=5, rank=0,
            mode_str=args.mode, dump_dir=args.dump_root / "l2_moe_t5_opt", weights=w,
        )
        max_diff = (p_base.float() - p_opt.float()).abs().max().item()
        report["cases"]["l2_moe_dspark_t5_vs_t8pad"] = {
            "base_t8_pad": m_base,
            "opt_t5_native": m_opt,
            "bit_exact_live5": torch.equal(p_base, p_opt),
            "max_abs_diff": max_diff,
            "speedup": round(m_base["sim_us"] / m_opt["sim_us"], 3) if "sim_us" in m_base and m_opt.get("sim_us") else None,
        }

    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    main()
