#!/usr/bin/env python3
"""Verify MoE BF16 Router fix on real Layer 2 AX8860 CRUN vs official model.py."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/axnn")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/ax-kernels")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/ax-dsl-kernels")

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint, DEFAULT_CHECKPOINT
from models.deepseek_v4_1_flash.kernels.moe_opt import bind_moe_bf16_router, moe_opt
from models.deepseek_v4_1_flash.tools.bench_r7_eu_opt_crun import analyze_eu_bubbles, make_inputs
from models.deepseek_v4_1_flash.tools.eval_crun_vs_model_py_cos import model_py_moe_rank0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("moe_t20_bf16r", "moe_t40_aff_bf16r"), required=True)
    args = ap.parse_args()

    rows = 20 if args.case == "moe_t20_bf16r" else 40
    aff = args.case == "moe_t40_aff_bf16r"

    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = bind_moe_bf16_router(ckpt, 2, rank=0)

    dump_dir = Path("/tmp/r9_crun") / args.case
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

    residual = make_inputs(rows, aff)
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
        top_k=6,
    )
    wall = time.perf_counter() - t0
    crun_out = scratch["partial"].clone()
    eu = analyze_eu_bubbles(dump_dir)
    shutil.rmtree(dump_dir, ignore_errors=True)

    ref_orig = model_py_moe_rank0(2, residual, pre, use_mxfp4_dense=False)
    cos_orig = F.cosine_similarity(crun_out.float().reshape(-1), ref_orig.float().reshape(-1), dim=0).item()

    out_dir = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r9_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(crun_out, out_dir / f"{args.case}.pt")
    rec = {
        "case": args.case,
        "rows": rows,
        "affinity": aff,
        "router_bf16": True,
        "wall_s": round(wall, 2),
        "cos_vs_model_py_orig": round(cos_orig, 6),
        "us_per_token": round(eu.get("sim_us", 0.0) / rows, 2),
        **eu,
    }
    (out_dir / f"{args.case}.json").write_text(json.dumps(rec, indent=2))
    print(f"DONE {args.case}: sim_us={rec['sim_us']} us/tok={rec['us_per_token']} cos_vs_model_py={rec['cos_vs_model_py_orig']} wall={rec['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
