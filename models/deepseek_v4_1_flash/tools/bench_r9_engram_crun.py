#!/usr/bin/env python3
"""Real-weight AX8860 CRUN benchmark: OC-4 sharded Engram vs upstream token-split baseline.

Loads real `layers.1.engram.{wkv,q_weight,k_weight}` from DeepSeek-V4.1-Flash checkpoint,
packs `wkv` to MXFP4, and runs real AX8860 CRUN (with EU bubble profiling) for a single
case (`base_t4`, `opt_t4`, `base_t8`, `opt_t8`) so cases run in parallel on 70.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/axnn")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/ax-kernels")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/ax-dsl-kernels")

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.weights import pack_mxfp4
from models.deepseek_v4_1_flash.kernels.engram_c4_opt import (
    dsv41_engram_c4_oc4_opt,
    dsv41_engram_c4_token_split_baseline,
    engram_reference_torch,
    pack_engram_wkv_oc4,
)
from models.deepseek_v4_1_flash.tools.bench_r7_eu_opt_crun import analyze_eu_bubbles

MODEL_DIR = Path("/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash")


def load_real_engram_weights(layer: int = 1, oc4: bool = True):
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]

    def get(name: str):
        with safe_open(MODEL_DIR / idx[name], framework="pt") as f:
            return f.get_tensor(name)

    prefix = f"layers.{layer}.engram"
    w_fp8 = get(f"{prefix}.wkv.weight")
    w_scale = get(f"{prefix}.wkv.scale")
    q_w = get(f"{prefix}.q_weight").to(torch.bfloat16).contiguous()
    k_w = get(f"{prefix}.k_weight").to(torch.bfloat16).contiguous()

    s = w_scale.float().repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    w_fp32 = w_fp8.float() * s
    if oc4:
        w_p, s_p = pack_engram_wkv_oc4(w_fp32)
    else:
        w_p, s_p = pack_mxfp4(w_fp32)
    return w_fp32, w_p, s_p, q_w, k_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("base_t4", "opt_t4", "base_t8", "opt_t8"), required=True)
    ap.add_argument("--out-dir", default="/data/zhangbing/workspace/codex_debug/dsv41_rba/r9_out")
    args = ap.parse_args()

    oc4 = args.case.startswith("opt_")
    rows = 4 if args.case.endswith("_t4") else 8
    ax.init(chip_num=1, chip_id=0)

    w_fp32, w_p, s_p, q_w, k_w = load_real_engram_weights(1, oc4=oc4)
    torch.manual_seed(100 + rows)
    residual = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    features = (torch.randn((rows, 6144), dtype=torch.float32) * 0.2).to(torch.bfloat16)
    valid = torch.ones((rows,), dtype=torch.float32)
    if rows == 8:
        valid[-1] = 0.0

    ref = engram_reference_torch(residual, features, valid, w_fp32, q_w, k_w)
    out = torch.empty_like(residual)

    dump_dir = Path("/tmp/r9_crun") / f"engram_{args.case}"
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)

    fn = dsv41_engram_c4_oc4_opt.func if oc4 else dsv41_engram_c4_token_split_baseline.func
    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_dsl_perf=True,
        dump_path=dump_dir,
    )(fn)
    t0 = time.perf_counter()
    runner[4, 4](residual, features, valid, w_p, s_p, q_w, k_w, out)
    wall = time.perf_counter() - t0

    eu = analyze_eu_bubbles(dump_dir)
    shutil.rmtree(dump_dir, ignore_errors=True)

    cos = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
    max_diff = (out.float() - ref.float()).abs().max().item()
    pad_diff = (out[-1].float() - residual[-1].float()).abs().max().item() if rows == 8 else 0.0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_dir / f"engram_{args.case}.pt")
    rec = {
        "case": f"engram_{args.case}",
        "kind": "engram",
        "oc4": oc4,
        "rows": rows,
        "wall_s": round(wall, 2),
        "cos_vs_fp32": round(cos, 6),
        "max_diff_vs_fp32": round(max_diff, 5),
        "pad_row_diff": round(pad_diff, 6),
        **eu,
    }
    (out_dir / f"engram_{args.case}.json").write_text(json.dumps(rec, indent=2))
    print(f"DONE {args.case}: sim_us={rec.get('sim_us')} wall={rec['wall_s']}s cos={rec['cos_vs_fp32']} pad_diff={rec['pad_row_diff']}", flush=True)


if __name__ == "__main__":
    main()
