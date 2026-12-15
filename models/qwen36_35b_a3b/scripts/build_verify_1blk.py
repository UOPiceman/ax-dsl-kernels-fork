#!/usr/bin/env python3
"""Compile 1-Block (4-layer) Qwen3.6-35B-A3B verify kernels (1x8, 2x8, 4x8) & BF16 gdn_apply_t8."""
import argparse, os, shutil, sys, time
from pathlib import Path

os.environ["RUN_MODE"] = "BRUN"
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from kernels.verify_dflash_1blk import (
    gdn_apply_t8_bf16,
    verify_qwen36_dflash_1x8_1blk,
    verify_qwen36_dflash_2x8_1blk,
    verify_qwen36_dflash_4x8_1blk,
    verify_qwen36_dflash_1x8_bf16,
    verify_qwen36_dflash_2x8_bf16,
)
from scripts.build_mixed_decode import build_256k_multislot_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["apply", "1x8", "2x8", "4x8", "4x8_fp32", "1x8_full", "2x8_full"])
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--out", default=f"{ROOT}/out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    NB, T, H, KH, VH, KD, VD = 10, 8, 2048, 16, 32, 128, 128
    GDN_L, L = NB * 3, NB * 4
    t0 = time.time()

    if args.mode == "apply":
        compiled = gdn_apply_t8_bf16[4, 4].compile(
            torch.empty((GDN_L, 1, VH, KD, VD), dtype=torch.float32),
            torch.empty((GDN_L, T, VH, VD), dtype=torch.bfloat16),
            torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16),
            torch.empty((GDN_L, T, VH), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
            torch.empty((GDN_L, 1, VH, KD, VD), dtype=torch.float32),
        )
        dst = out_dir / "qwen36_gdn_apply_t8_bf16.axmodel"
    else:
        is_full = args.mode.endswith("_full")
        is_fp32_u = args.mode == "4x8_fp32"
        S = {"1x8": 1, "2x8": 2, "4x8": 4, "4x8_fp32": 4, "1x8_full": 1, "2x8_full": 2}[args.mode]
        ROWS = S * T
        layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=args.max_slots, pages=args.pages)
        if not is_full:
            paged_kv = banks["b3_kv0"]
            for bi in range(NB):
                banks.pop(f"b3_kv{bi}", None)
        slot_kw = {}
        for s in range(S):
            u_dt = torch.float32 if is_fp32_u else torch.bfloat16
            slot_kw[f"pu{s}"] = torch.empty((GDN_L, T, VH, VD), dtype=u_dt)
            slot_kw[f"pk{s}"] = torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16)
            slot_kw[f"pg{s}"] = torch.empty((GDN_L, T, VH), dtype=torch.float32)
            slot_kw[f"du{s}"] = torch.empty((GDN_L, T, VH, VD), dtype=u_dt)
            slot_kw[f"dk{s}"] = torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16)
            slot_kw[f"dg{s}"] = torch.empty((GDN_L, T, VH), dtype=torch.float32)
            slot_kw[f"cqsnap{s}"] = torch.empty((GDN_L, T, 3, KH * KD), dtype=torch.bfloat16)
            slot_kw[f"cksnap{s}"] = torch.empty((GDN_L, T, 3, KH * KD), dtype=torch.bfloat16)
            slot_kw[f"cvsnap{s}"] = torch.empty((GDN_L, T, 3, VH * VD), dtype=torch.bfloat16)
            slot_kw[f"dflash_taps{s}"] = torch.zeros((9, T, H), dtype=torch.bfloat16)
        extra = dict(valid_tokens=torch.tensor([ROWS], dtype=torch.int32)) if S == 4 else {}
        if is_full:
            fn = {1: verify_qwen36_dflash_1x8_bf16, 2: verify_qwen36_dflash_2x8_bf16}[S]
            blk_kw = {}
        else:
            fn = {1: verify_qwen36_dflash_1x8_1blk, 2: verify_qwen36_dflash_2x8_1blk, 4: verify_qwen36_dflash_4x8_1blk}[S]
            blk_kw = dict(block_index=torch.zeros((1,), dtype=torch.int32), paged_kv_cache=paged_kv)
        compiled = fn[4, 4].compile(
            torch.zeros((ROWS, H), dtype=torch.bfloat16),
            **blk_kw,
            position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
            mamba_slots=torch.arange(S, dtype=torch.int32),
            nprev=torch.zeros((S,), dtype=torch.int32),
            indptr=torch.arange(S + 1, dtype=torch.int32),
            indices=torch.arange(args.pages, dtype=torch.int32),
            valid_kv_len=torch.ones((S,), dtype=torch.int32),
            cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
            dflash_tap_slot=torch.full((L,), 8, dtype=torch.int32),
            output=torch.zeros((ROWS, H), dtype=torch.bfloat16),
            layout=layout,
            **extra,
            **slot_kw,
            **banks,
        )
        tag = "bf16" if is_full else ("1blk_fp32" if is_fp32_u else "1blk_bf16")
        dst = out_dir / f"qwen36_verify_dflash_{S}x8_{tag}_s{args.max_slots}_256k_fp8kv.axmodel"

    shutil.copy2(str(compiled), dst)
    print(f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
