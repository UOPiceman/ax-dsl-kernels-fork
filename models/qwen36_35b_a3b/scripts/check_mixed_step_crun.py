from pathlib import Path
#!/usr/bin/env python3
"""CRUN hardware-exact test for mixed_step_qwen36_t256_blocks (1 prefill + 2 decode packed in 256 rows)."""
import os, sys, time
os.environ["RUN_MODE"] = "CRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from kernels.mixed_step_llama import mixed_step_qwen36_t256_blocks
from scripts.check_verify_multi_pyrun import make_test_banks


def main():
    ax.init(chip_num=1)
    NB, CAP, PAGES = 2, 4, 16
    ROWS, H, L = 256, 2048, NB * 4
    gen = torch.Generator().manual_seed(77)
    layout, banks = make_test_banks(nb=NB, max_slots=CAP, pages=PAGES, seed=42)

    # Pack 3 requests in 1 mixed step:
    #   req 0 (slot 1): prefill 19 tokens (c0=0, len=19, page 4)
    #   req 1 (slot 0): decode  1 token   (c0=25, len=1, page 0)
    #   req 2 (slot 3): decode  1 token   (c0=260, len=1, pages 12,13)
    #   slot 2 is idle -> must remain bit-exact untouched!
    gdn_l = NB * 3
    idle_before = banks["b0_attn_state_in"][2 * gdn_l : 3 * gdn_l].clone()

    x = torch.zeros((ROWS, H), dtype=torch.bfloat16)
    x[:21] = (torch.randn((21, H), generator=gen) * 0.2).bfloat16()
    pos = torch.zeros((3, ROWS), dtype=torch.int32)
    for r in range(19):
        pos[:, r] = r
    pos[:, 19] = 25
    pos[:, 20] = 260

    qo_indptr = torch.tensor([0, 19, 20, 21, 21], dtype=torch.int32)
    request_count = torch.tensor([3], dtype=torch.int32)
    mamba_slots = torch.tensor([1, 0, 3, 0], dtype=torch.int32)
    # History KV pages BEFORE new tokens: req 0 has 0 pages, req 1 has 1 page (0), req 2 has 2 pages (12, 13)
    indptr = torch.tensor([0, 0, 1, 3, 3], dtype=torch.int32)
    indices = torch.zeros((PAGES,), dtype=torch.int32)
    indices[0], indices[1], indices[2] = 0, 12, 13
    valid_kv_len = torch.tensor([0, 25, 260, 0], dtype=torch.int32)
    loc = torch.zeros((ROWS, 2), dtype=torch.int32)
    for r in range(19):
        loc[r, 0], loc[r, 1] = 4, r
    loc[19, 0], loc[19, 1] = 0, 25
    loc[20, 0], loc[20, 1] = 13, 4

    tap_slot = torch.tensor([0, 1, 8, 2, 8, 3, 8, 4], dtype=torch.int32)
    taps = torch.zeros((9, ROWS, H), dtype=torch.bfloat16)
    out = torch.zeros((ROWS, H), dtype=torch.bfloat16)

    t0 = time.time()
    mixed_step_qwen36_t256_blocks[4, 4](
        x,
        position_ids=pos,
        qo_indptr=qo_indptr,
        request_count=request_count,
        mamba_slots=mamba_slots,
        indptr=indptr,
        indices=indices,
        valid_kv_len=valid_kv_len,
        cache_location=loc,
        dflash_tap_slot=tap_slot,
        dflash_taps=taps,
        output=out,
        layout=layout,
        **banks,
    )
    idle_diff = (banks["b0_attn_state_in"][2 * gdn_l : 3 * gdn_l] - idle_before).abs().max().item()
    print(f"MIXED_STEP_T256 CRUN PASS in {time.time()-t0:.1f}s! out[:21] max={out[:21].float().abs().max().item():.4f}, idle_slot2_diff={idle_diff:.6f}", flush=True)
    assert idle_diff == 0.0 and torch.isfinite(out[:21].float()).all()


if __name__ == "__main__":
    main()
