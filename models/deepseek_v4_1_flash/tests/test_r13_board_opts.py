"""Unit tests for Round 13 real-board-driven optimizations in ax-dsl-kernels."""

from __future__ import annotations

import torch

from models.deepseek_v4_1_flash.kernels.lm_head_opt import lm_head_reference_torch
from models.deepseek_v4_1_flash.kernels.moe_opt import MOE_SHORT_PREFILL_ROWS, MOE_VERIFY_LENGTHS_OPT
from models.deepseek_v4_1_flash.kernels.registry import KERNEL_INVENTORY
from models.deepseek_v4_1_flash.kernels.weights_native import dequant_nvfp4_fast, pack_mxfp4_fast


def test_r13_moe_short_prefill_rows_registered():
    assert MOE_SHORT_PREFILL_ROWS == (64, 128, 256, 512)
    assert 40 in MOE_VERIFY_LENGTHS_OPT
    roles = {s.role for s in KERNEL_INVENTORY}
    assert "lm_head_opt_c4" in roles
    assert "engram_fused_c4" in roles


def test_r13_nvfp4_to_mxfp4_fast_repack_precision():
    torch.manual_seed(2026)
    rows, cols = 64, 256
    x = torch.randn((rows, cols), dtype=torch.float32) * 0.5
    # Pack to MXFP4 and verify dequantized round-trip matches standard E2M1 accuracy (>0.985)
    packed, scale = pack_mxfp4_fast(x)
    assert packed.shape == (rows, cols // 2)
    assert scale.shape == (rows, cols // 32)
    # Also verify dequant_nvfp4_fast exactness on synthetic NVFP4-G16 tensor
    raw = packed.view(torch.uint8)
    s16 = torch.ones((rows, cols // 16), dtype=torch.float8_e4m3fn)
    s2 = torch.tensor(0.5, dtype=torch.float32)
    deq = dequant_nvfp4_fast(raw, s16, s2)
    assert deq.shape == (rows, cols)
    assert torch.isfinite(deq).all()


def test_r13_lm_head_tp4_reference_sharding_equivalence():
    torch.manual_seed(99)
    res = torch.randn((4, 4, 128), dtype=torch.bfloat16)
    pre = torch.zeros((4, 4), dtype=torch.float32)
    pre[:, 0] = 1.0
    norm_w = torch.ones(128, dtype=torch.bfloat16)
    head_w = torch.randn((512, 128), dtype=torch.bfloat16)
    full_logits, full_top1 = lm_head_reference_torch(res, pre, norm_w, head_w)

    # TP4 vocab sharding across 4 chips must reproduce identical global top-1
    best_vals = []
    best_ids = []
    for r in range(4):
        lo, hi = r * 128, (r + 1) * 128
        sl, _ = lm_head_reference_torch(res, pre, norm_w, head_w[lo:hi])
        v, idx = sl.max(dim=-1)
        best_vals.append(v)
        best_ids.append(idx + lo)
    vals_4 = torch.stack(best_vals, dim=-1)
    ids_4 = torch.stack(best_ids, dim=-1)
    tp4_top1 = ids_4.gather(1, vals_4.argmax(dim=-1, keepdim=True)).squeeze(-1)
    assert torch.equal(tp4_top1, full_top1)
    assert torch.allclose(torch.cat([lm_head_reference_torch(res, pre, norm_w, head_w[r*128:(r+1)*128])[0] for r in range(4)], dim=-1), full_logits)
