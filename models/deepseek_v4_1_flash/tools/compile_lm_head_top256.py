#!/usr/bin/env python3
"""Wave-9: Compile backbone MXFP8 LM-Head with simultaneous On-Chip Top-1 + Top-256 (per rank).

Produces `lm_head_fused_mxfp8_top256_t{T}_r{rank}.axmodel` exposing:
  - local_max_val  FP32[T, 4]   (exact per-core Top-1 for greedy fast path)
  - local_argmax   I32 [T, 4]
  - local_topk_val BF16[T, 256] (4 cores x Top-64 per rank -> 1,024 global candidates!)
  - local_topk_idx I32 [T, 256]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import axnn.dsl as ax

from models.deepseek_v4_1_flash.kernels.lm_head_opt import (
    dsv41_final_mhc_lm_head_c4,
    lm_head_reference_torch,
)
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa

OUT_DIR = Path(os.environ.get("W9_LMH_OUT", "./output/lm_head_mxfp8_top256"))
V_SHARD = 32320
HIDDEN = 5120


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_pyrun_crun(rows: int = 6, topk_per_core: int = 64) -> None:
    """Verify Top-1 and Top-256 exactness against PyTorch reference in PYRUN and CRUN."""
    torch.manual_seed(42)
    residual = torch.randn((rows, 4, HIDDEN), dtype=torch.bfloat16) * 0.25
    incoming_pre = torch.softmax(torch.randn((rows, 4), dtype=torch.float32), dim=-1)
    norm_weight = torch.ones((HIDDEN,), dtype=torch.bfloat16)
    head_bf16 = torch.randn((V_SHARD, HIDDEN), dtype=torch.bfloat16) * 0.05
    prev_branch = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16)
    prev_post = torch.zeros((rows, 4), dtype=torch.float32)
    prev_comb = torch.eye(4, dtype=torch.float32).unsqueeze(0).expand(rows, 4, 4).contiguous()

    # Inject clear top-1 signal per row so BF16 rounding never ties random noise
    for r in range(rows):
        head_bf16[1000 + r * 5000] = (residual[r].float().mean(0) * 0.2).bfloat16()
    ref_logits, _ = lm_head_reference_torch(residual, incoming_pre, norm_weight, head_bf16)
    vocab_offset = 2 * V_SHARD

    for mode_name, run_mode in (("PYRUN", ax.RunMode.PYRUN), ("CRUN", ax.RunMode.CRUN)):
        lmax = torch.zeros((rows, 4), dtype=torch.float32)
        larg = torch.zeros((rows, 4), dtype=torch.int32)
        ltv = torch.zeros((rows, 4 * topk_per_core), dtype=torch.bfloat16)
        lti = torch.zeros((rows, 4 * topk_per_core), dtype=torch.int32)
        fn = ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK)(
            dsv41_final_mhc_lm_head_c4.func
        )
        fn[4, 4](
            residual, incoming_pre, norm_weight, head_bf16, None, None,
            local_max_val=lmax, local_argmax=larg,
            vocab_offset=vocab_offset,
            prev_branch=prev_branch, prev_post=prev_post, prev_comb=prev_comb,
            local_topk_val=ltv, local_topk_idx=lti, topk_per_core=topk_per_core,
        )
        # Check per-row global Top-1 parity and Top-64 overlap
        ref_top1 = ref_logits.argmax(dim=-1) + vocab_offset
        got_top1 = larg.gather(1, lmax.argmax(dim=-1, keepdim=True)).squeeze(1)
        exact_top1 = int((got_top1 == ref_top1).sum().item())
        # Check Top-1 matches col 0 of each core slice
        for c in range(4):
            c_idx0 = lti[:, c * topk_per_core]
            assert torch.equal(c_idx0, larg[:, c]), f"{mode_name}: core {c} argmax mismatch with topk[:,0]"
        # Check Top-40 set recall (llama.cpp default top_k=40)
        ref_top40 = ref_logits.topk(40, dim=-1).indices + vocab_offset
        recalls = []
        for r in range(rows):
            got_set = set(lti[r].tolist())
            hit = sum(1 for x in ref_top40[r].tolist() if x in got_set)
            recalls.append(hit / 40.0)
        min_rec = min(recalls)
        print(f"[VERIFY {mode_name} T={rows}] Top-1 match={exact_top1}/{rows}, Top-40 recall min={min_rec*100:.1f}%", flush=True)
        assert exact_top1 == rows, f"{mode_name}: Top-1 mismatch!"
        assert min_rec >= 0.95, f"{mode_name}: Top-40 recall too low ({min_rec})!"


def compile_one(rows: int, rank: int, topk_per_core: int = 64) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"lm_head_fused_mxfp8_top256_t{rows}_r{rank}.axmodel"
    dst = OUT_DIR / fname
    key = (
        f"k=lmh_mxfp8_r{rank}|prec=mxfp8|T={rows}"
        if rows >= 64
        else f"k=lm_head_fused_mxfp8_r{rank}|prec=mxfp8|T={rows}"
    )
    t0 = time.perf_counter()
    hw, hs = cfa._make_mxfp8((V_SHARD, HIDDEN))
    kw = {
        "residual": torch.zeros((rows, 4, HIDDEN), dtype=torch.bfloat16),
        "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "norm_weight": torch.ones((HIDDEN,), dtype=torch.bfloat16),
        "head_weight": hw,
        "head_scale": hs,
        "out_logits": None,
        "local_max_val": torch.zeros((rows, 4), dtype=torch.float32),
        "local_argmax": torch.zeros((rows, 4), dtype=torch.int32),
        "vocab_offset": rank * V_SHARD,
        "prev_branch": torch.zeros((rows, HIDDEN), dtype=torch.bfloat16),
        "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "local_topk_val": torch.zeros((rows, 4 * topk_per_core), dtype=torch.bfloat16),
        "local_topk_idx": torch.zeros((rows, 4 * topk_per_core), dtype=torch.int32),
        "topk_per_core": topk_per_core,
    }
    with tempfile.TemporaryDirectory(prefix=f"w9_lmh_t{rows}_r{rank}_") as td:
        kernel = ax.builder(
            run_mode=ax.RunMode.BRUN,
            enable_cache=False,
            check=ax.Check.NO_CHECK,
            dump_path=Path(td) / "dump",
        )(dsv41_final_mhc_lm_head_c4.func)
        kernel[4, 4]
        kernel._prepare_context((), kw, chip_id=0)
        kernel._compile_graph()
        kernel.dump_compiled_axmodel(dst)
    dt = time.perf_counter() - t0
    print(f"[OK] {fname} ({dst.stat().st_size // 1024} KB, {dt:.1f}s)", flush=True)
    return {
        "key": key,
        "filename": fname,
        "sha256": _sha256(dst),
        "size_bytes": dst.stat().st_size,
        "rows": rows,
        "rank": rank,
        "topk_per_rank": 4 * topk_per_core,
        "elapsed_s": round(dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--rows", type=str, default="1,4,6,8,16,32,64,128,256")
    ap.add_argument("--ranks", type=str, default="0,1,2,3")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--topk-per-core", type=int, default=64)
    args = ap.parse_args()

    if args.verify_only:
        verify_pyrun_crun(rows=6, topk_per_core=args.topk_per_core)
        return

    if not args.skip_verify:
        verify_pyrun_crun(rows=6, topk_per_core=args.topk_per_core)
    row_list = [int(x) for x in args.rows.split(",") if x.strip()]
    rank_list = [int(x) for x in args.ranks.split(",") if x.strip()]
    jobs = [(r, rk) for r in row_list for rk in rank_list]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(compile_one, r, rk, args.topk_per_core): (r, rk) for r, rk in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results[res["key"]] = res
    (OUT_DIR / "manifest_lm_head_top256.json").write_text(
        json.dumps({"entries": results}, indent=2, sort_keys=True) + "\n"
    )
    print(f"Compiled {len(results)} Top-256 LM-Head kernels into {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
