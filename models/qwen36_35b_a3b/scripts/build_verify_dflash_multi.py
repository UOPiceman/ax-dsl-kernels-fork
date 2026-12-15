#!/usr/bin/env python3
"""Compile 40-layer Qwen3.6-35B-A3B multi-slot DFlash verify AXModel (2x8 or 4x8, 256K FP8 split-KV, MAX_SLOTS=16)."""
import argparse, os, shutil, sys, time
from pathlib import Path

os.environ['RUN_MODE'] = 'BRUN'

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from kernels.verify_dflash_multi import verify_qwen36_dflash_2x8_blocks, verify_qwen36_dflash_4x8_blocks
from scripts.build_mixed_decode import build_256k_multislot_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slots', type=int, default=2, choices=[2, 4])
    ap.add_argument('--max-slots', type=int, default=16)
    ap.add_argument('--pages', type=int, default=1024)
    ap.add_argument('--out', default=f'{ROOT}/out')
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    S, T, NB, H = args.slots, 8, 10, 2048
    ROWS = S * T
    GDN_L = NB * 3
    KH, VH, KD, VD = 16, 32, 128, 128
    L = NB * 4

    t0 = time.time()
    layout, bank_tensors = build_256k_multislot_metadata(nb=NB, max_slots=args.max_slots, pages=args.pages)
    print(f'Prepared {len(bank_tensors)} banks (NB={NB}, S={S}, T={T}, MAX_SLOTS={args.max_slots}, PAGES={args.pages}) in {time.time()-t0:.1f}s', flush=True)

    slot_kwargs = {}
    for s in range(S):
        slot_kwargs[f'pu{s}'] = torch.empty((GDN_L, T, VH, VD), dtype=torch.float32)
        slot_kwargs[f'pk{s}'] = torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16)
        slot_kwargs[f'pg{s}'] = torch.empty((GDN_L, T, VH), dtype=torch.float32)
        slot_kwargs[f'du{s}'] = torch.empty((GDN_L, T, VH, VD), dtype=torch.float32)
        slot_kwargs[f'dk{s}'] = torch.empty((GDN_L, T, VH, KD), dtype=torch.bfloat16)
        slot_kwargs[f'dg{s}'] = torch.empty((GDN_L, T, VH), dtype=torch.float32)
        if S == 4:
            # Contiguous 10-row conv snapshot: [GDN_L, T+2, C] -> 1 single DMA store per layer (2.4x less traffic!)
            slot_kwargs[f'cqsnap{s}'] = torch.empty((GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
            slot_kwargs[f'cksnap{s}'] = torch.empty((GDN_L, T + 2, KH * KD), dtype=torch.bfloat16)
            slot_kwargs[f'cvsnap{s}'] = torch.empty((GDN_L, T + 2, VH * VD), dtype=torch.bfloat16)
        else:
            slot_kwargs[f'cqsnap{s}'] = torch.empty((GDN_L, T, 3, KH * KD), dtype=torch.bfloat16)
            slot_kwargs[f'cksnap{s}'] = torch.empty((GDN_L, T, 3, KH * KD), dtype=torch.bfloat16)
            slot_kwargs[f'cvsnap{s}'] = torch.empty((GDN_L, T, 3, VH * VD), dtype=torch.bfloat16)
        slot_kwargs[f'dflash_taps{s}'] = torch.zeros((9, T, H), dtype=torch.bfloat16)

    fn = verify_qwen36_dflash_2x8_blocks if S == 2 else verify_qwen36_dflash_4x8_blocks
    t1 = time.time()
    compiled = fn[4, 4].compile(
        torch.zeros((ROWS, H), dtype=torch.bfloat16),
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
        **slot_kwargs,
        **bank_tensors,
    )
    dst = out_dir / f'qwen36_verify_dflash_{S}x8_s{args.max_slots}_256k_fp8kv.axmodel'
    shutil.copy2(str(compiled), dst)
    print(f'Compiled {dst} ({dst.stat().st_size:,} B) in {time.time()-t1:.1f}s', flush=True)


if __name__ == '__main__':
    main()
