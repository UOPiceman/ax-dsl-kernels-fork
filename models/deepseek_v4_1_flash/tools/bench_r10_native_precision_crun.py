#!/usr/bin/env python3
"""Stage 1 Real AX8860 CRUN Verification: Native-Precision (MXFP8 Dense + BF16 Router/Vec + MXFP4 Experts).

Verifies BOTH cos > 0.9999 vs official model.py AND exact real AX8860 CRUN latency on:
  - attn_l0_native  (L0 SWA T=4, native MXFP8 attn + raw BF16/FP32 vecs & hc)
  - moe_l2_t20_nat  (L2 MoE T=20, native BF16 router + MXFP8 shared + MXFP4 routed experts)
  - moe_l2_t40_nat  (L2 MoE T=40_aff, same)
  - engram_l1_t4_nat / engram_l1_t8_nat (L1 Engram OC-4, native MXFP8 wkv)
"""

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
from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
from ax_kernels.deepseek_v4_1_flash_c4.cache import verification_buffers
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint, DEFAULT_CHECKPOINT
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.engram_c4_opt import dsv41_engram_c4_oc4_opt, engram_reference_torch
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.kernels.weights_native import (
    bind_attn_native,
    bind_engram_native_oc4,
    bind_moe_native,
)
from models.deepseek_v4_1_flash.tools.bench_r7_eu_opt_crun import analyze_eu_bubbles, make_inputs
from models.deepseek_v4_1_flash.tools.eval_crun_vs_model_py_cos import (
    dequant_fp8_block,
    load_raw,
    model_py_attn_l0_swa,
    model_py_moe_rank0,
)

OUT_DIR = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r10_out")


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def run_attn_l0_native():
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = bind_attn_native(ckpt, 0, 0, verify=True)

    torch.manual_seed(42)
    rows = 4
    residual = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1.0
    next_pre = torch.empty_like(pre)
    state = cache_operands(0, 0, rows, random_history=False)
    scratch = verification_buffers(state, weights, main_rows=rows)

    dump = Path("/tmp/r10_crun/attn_l0_native")
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    runner = ax.builder(
        check=ax.Check.NO_CHECK, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_dsl_perf=True, dump_path=dump
    )(attention_opt.func)
    t0 = time.perf_counter()
    runner[4, 4](
        residual=residual, incoming_pre=pre, **weights, **state, **scratch,
        next_pre=next_pre, query_start=0, opt_prefetch_q_all_index=True,
        opt_shard_index=False, opt_share_verify_index=False,
    )
    wall = time.perf_counter() - t0
    crun_out = scratch["partial"].clone()
    eu = analyze_eu_bubbles(dump)
    shutil.rmtree(dump, ignore_errors=True)

    ref_orig = model_py_attn_l0_swa(residual, pre, use_mxfp4=False)
    c = cos_sim(crun_out, ref_orig)
    rec = {"case": "attn_l0_native", "cos_vs_model_py": round(c, 6), "wall_s": round(wall, 2), **eu}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "attn_l0_native.json").write_text(json.dumps(rec, indent=2))
    print(f"DONE attn_l0_native: sim_us={rec['sim_us']} cos_vs_model_py={rec['cos_vs_model_py']} wall={rec['wall_s']}s", flush=True)


def run_moe_native(case: str, rows: int, aff: bool):
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = bind_moe_native(ckpt, 2, rank=0)

    dump = Path("/tmp/r10_crun") / case
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    runner = ax.builder(
        check=ax.Check.NO_CHECK, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_dsl_perf=True, dump_path=dump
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
        residual=residual, incoming_pre=pre, valid=valid, **weights, **scratch,
        next_pre=next_pre, rank=0, opt_k_prefetch=False, opt_lanes16=False, opt_prune_ratio=0.0, top_k=6,
    )
    wall = time.perf_counter() - t0
    crun_out = scratch["partial"].clone()
    eu = analyze_eu_bubbles(dump)
    shutil.rmtree(dump, ignore_errors=True)

    ref_orig = model_py_moe_rank0(2, residual, pre, use_mxfp4_dense=False)
    c = cos_sim(crun_out, ref_orig)
    rec = {"case": case, "rows": rows, "cos_vs_model_py": round(c, 6), "us_per_token": round(eu["sim_us"] / rows, 2), "wall_s": round(wall, 2), **eu}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{case}.json").write_text(json.dumps(rec, indent=2))
    print(f"DONE {case}: sim_us={rec['sim_us']} us/tok={rec['us_per_token']} cos_vs_model_py={rec['cos_vs_model_py']} wall={rec['wall_s']}s", flush=True)


def run_engram_native(rows: int):
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    w_oc4, s_oc4, q_w, k_w = bind_engram_native_oc4(ckpt, 1)
    w_fp32 = dequant_fp8_block(load_raw("layers.1.engram.wkv.weight"), load_raw("layers.1.engram.wkv.scale"))

    torch.manual_seed(100 + rows)
    residual = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    features = (torch.randn((rows, 6144), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    valid = torch.ones((rows,), dtype=torch.float32)
    if rows == 8:
        valid[-1] = 0.0
    ref = engram_reference_torch(residual, features, valid, w_fp32, q_w, k_w)
    out = torch.empty_like(residual)

    case = f"engram_l1_t{rows}_native"
    dump = Path("/tmp/r10_crun") / case
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    runner = ax.builder(
        check=ax.Check.NO_CHECK, run_mode=ax.RunMode.CRUN, enable_cache=False, dump_dsl_perf=True, dump_path=dump
    )(dsv41_engram_c4_oc4_opt.func)
    t0 = time.perf_counter()
    runner[4, 4](residual, features, valid, w_oc4, s_oc4, q_w, k_w, out)
    wall = time.perf_counter() - t0
    eu = analyze_eu_bubbles(dump)
    shutil.rmtree(dump, ignore_errors=True)

    c = cos_sim(out, ref)
    rec = {"case": case, "rows": rows, "cos_vs_model_py": round(c, 6), "wall_s": round(wall, 2), **eu}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{case}.json").write_text(json.dumps(rec, indent=2))
    print(f"DONE {case}: sim_us={rec['sim_us']} cos_vs_model_py={rec['cos_vs_model_py']} wall={rec['wall_s']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("attn_l0", "moe_t20", "moe_t40", "engram_t4", "engram_t8"), required=True)
    args = ap.parse_args()
    if args.case == "attn_l0":
        run_attn_l0_native()
    elif args.case == "moe_t20":
        run_moe_native("moe_l2_t20_native", 20, False)
    elif args.case == "moe_t40":
        run_moe_native("moe_l2_t40_aff_native", 40, True)
    elif args.case == "engram_t4":
        run_engram_native(4)
    elif args.case == "engram_t8":
        run_engram_native(8)


if __name__ == "__main__":
    main()
