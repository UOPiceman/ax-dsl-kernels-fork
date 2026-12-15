#!/usr/bin/env python3
"""Round 6: Real-weight AX8860 CRUN Pareto Sweep for 4/8-Concurrency DeepSeek-V4.1-Flash.

Measures exact 4-core AX8860 CRUN cycle counts (1 GHz) on real weights
(/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash):
  1. MoE (Layer 2, 96 local MXFP4 experts) across T = 4, 8, 16, 24, 32:
     - Verifies numerical equivalence of moe_opt(T=16, 24, 32)[:8] vs base c4 moe(T=8).
     - Captures exact sim_us, trace_events, per-token amortized us/tok.
  2. DP4 Attention (Layer 0 SWA & Layer 2 Full, 4K & 64K) with main_rows=rows (this chip
     owns ALL rows of its local request(s) in DP4 mode):
     - T=4 (1 req/chip) vs T=8 (2 reqs/chip fused linear weight reuse).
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
from ax_kernels.deepseek_v4_1_flash_c4.moe import moe as base_moe
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint, DEFAULT_CHECKPOINT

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


def run_moe(program, rows: int, res32: torch.Tensor, weights: dict, dump_dir: Path) -> tuple[torch.Tensor, dict]:
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_dsl_perf=True,
        dump_path=dump_dir,
    )(program.func)
    residual = res32[:rows].contiguous()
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
    )
    wall = time.perf_counter() - t0
    partial = scratch["partial"].clone()
    m = parse_crun_dump(dump_dir)
    m["rows"] = rows
    m["wall_s"] = round(wall, 2)
    m["partial_rms"] = round(partial.float().square().mean().sqrt().item(), 6)
    m["partial_sha256"] = sha256_bf16(partial)
    return partial, m


def run_attn_dp4(layer: int, prefix: int, rows: int, weights: dict, dump_dir: Path) -> dict:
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
    g = torch.Generator().manual_seed(8860)
    residual = torch.randn((rows, 4, 5120), generator=g).bfloat16()
    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1.0
    next_pre = torch.empty_like(pre)
    # DP4 mode: this chip owns ALL `rows` local queries (main_rows=rows, query_start=0)
    state = cache_operands(layer, prefix, rows, random_history=True)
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
    )
    wall = time.perf_counter() - t0
    partial = scratch["partial"].clone()
    m = parse_crun_dump(dump_dir)
    m["layer"] = layer
    m["prefix"] = prefix
    m["rows"] = rows
    m["wall_s"] = round(wall, 2)
    m["partial_rms"] = round(partial.float().square().mean().sqrt().item(), 6)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("moe", "attn", "all"), default="all")
    ap.add_argument("--dump-root", type=Path, default=Path("/tmp/c8_crun"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    report = {}

    if args.suite in ("moe", "all"):
        w_moe = ckpt.bind_layer(2, 0, branch="moe", verify=True)
        g = torch.Generator().manual_seed(8860)
        res32 = torch.randn((32, 4, 5120), generator=g).bfloat16()

        base8, m_base8 = run_moe(base_moe, 8, res32, w_moe, args.dump_root / "moe_base_t8")
        print("MOE_BASE_T8:", json.dumps(m_base8), flush=True)
        report["moe_base_t8"] = m_base8

        for t in (4, 8, 16, 24, 32):
            out_t, m_t = run_moe(moe_opt, t, res32, w_moe, args.dump_root / f"moe_opt_t{t}")
            cmp_rows = min(t, 8)
            diff = (out_t[:cmp_rows].float() - base8[:cmp_rows].float()).abs()
            m_t["max_diff_vs_base8"] = round(float(diff.max().item()), 6)
            m_t["mean_diff_vs_base8"] = round(float(diff.mean().item()), 6)
            m_t["us_per_token"] = round(m_t.get("sim_us", 0.0) / t, 2)
            print(f"MOE_OPT_T{t}:", json.dumps(m_t), flush=True)
            report[f"moe_opt_t{t}"] = m_t

    if args.suite in ("attn", "all"):
        w_l0 = ckpt.bind_layer(0, 0, branch="attention", verify=True)
        w_l2 = ckpt.bind_layer(2, 0, branch="attention", verify=True)
        for name, layer, prefix, rows, w in [
            ("attn_dp4_l0_4k_t4", 0, 4096, 4, w_l0),
            ("attn_dp4_l0_4k_t8", 0, 4096, 8, w_l0),
            ("attn_dp4_l2_4k_t4", 2, 4096, 4, w_l2),
            ("attn_dp4_l2_4k_t8", 2, 4096, 8, w_l2),
            ("attn_dp4_l2_64k_t4", 2, 65536, 4, w_l2),
            ("attn_dp4_l2_64k_t8", 2, 65536, 8, w_l2),
        ]:
            m = run_attn_dp4(layer, prefix, rows, w, args.dump_root / name)
            print(f"{name.upper()}:", json.dumps(m), flush=True)
            report[name] = m

    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
