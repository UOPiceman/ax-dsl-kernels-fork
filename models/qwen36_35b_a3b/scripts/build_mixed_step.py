#!/usr/bin/env python3
"""Compile 1-block (4-layer) Qwen3.6-35B-A3B ragged mixed-step T=256 AXModel (256K FP8 split-KV, MAX_SLOTS=16).

Runtime loops block_index=0..9 with paged_kv_cache=b3_kv[b] zero-copy (10x smaller .axmodel & 10x faster compile).
"""
import argparse, os, shutil, sys, time
from pathlib import Path

os.environ["RUN_MODE"] = "BRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from kernels.mixed_step_llama import mixed_step_qwen36_t256_blocks
from scripts.build_mixed_decode import build_256k_multislot_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--pages", type=int, default=1024)
    ap.add_argument("--rows", type=int, default=256, choices=[128, 256])
    ap.add_argument("--out", default=f"{ROOT}/out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    ROWS, NB, H = args.rows, 10, 2048
    L = NB * 4
    CAP = args.max_slots

    t0 = time.time()
    layout, bank_tensors = build_256k_multislot_metadata(nb=NB, max_slots=args.max_slots, pages=args.pages)
    kv_one = bank_tensors.pop("b3_kv0")
    for b in range(1, NB):
        bank_tensors.pop(f"b3_kv{b}", None)
    print(f"Prepared {len(bank_tensors)} banks + 1 paged_kv_cache (1-block 4-layer, NB={NB}, ROWS={ROWS}, CAP={CAP}) in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    compiled = mixed_step_qwen36_t256_blocks[4, 4].compile(
        torch.zeros((ROWS, H), dtype=torch.bfloat16),
        position_ids=torch.zeros((3, ROWS), dtype=torch.int32),
        qo_indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
        request_count=torch.tensor([1], dtype=torch.int32),
        mamba_slots=torch.arange(CAP, dtype=torch.int32),
        indptr=torch.zeros((CAP + 1,), dtype=torch.int32),
        indices=torch.arange(args.pages, dtype=torch.int32),
        valid_kv_len=torch.zeros((CAP,), dtype=torch.int32),
        cache_location=torch.zeros((ROWS, 2), dtype=torch.int32),
        dflash_tap_slot=torch.full((L,), 8, dtype=torch.int32),
        dflash_taps=torch.zeros((9, ROWS, H), dtype=torch.bfloat16),
        block_index=torch.zeros((1,), dtype=torch.int32),
        paged_kv_cache=kv_one,
        output=torch.zeros((ROWS, H), dtype=torch.bfloat16),
        layout=layout,
        **bank_tensors,
    )
    dst = out_dir / f"qwen36_mixed_step_t{ROWS}_1blk_s{CAP}_256k_fp8kv.axmodel"
    shutil.copy2(str(compiled), dst)
    print(f"Compiled {dst} ({dst.stat().st_size:,} B) in {time.time()-t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()
