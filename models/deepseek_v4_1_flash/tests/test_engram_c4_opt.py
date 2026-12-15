"""Unit tests for OC-4 core-sharded Engram kernel packing and reference semantics."""

from __future__ import annotations

import torch

from models.deepseek_v4_1_flash.kernels.engram_c4_opt import (
    ENGRAM_IN_DIM,
    STREAM_COUNT,
    engram_reference_torch,
    pack_engram_wkv_oc4,
)


def test_pack_engram_wkv_oc4_shapes_and_zero_valid_mask():
    hidden = 5120
    # Use a lightweight synthetic weight with exact production shape to test packing & zero-mask semantics.
    torch.manual_seed(7)
    wkv = torch.randn((5 * 256, 256), dtype=torch.float32) * 0.05
    w_p, s_p = pack_engram_wkv_oc4(wkv)
    # 4 cores, each owns 5 * (256/4) = 320 rows, packed K = 256/2 = 128 bytes, scale K = 256/32 = 8.
    assert w_p.shape == (4, 320, 128)
    assert s_p.shape == (4, 320, 8)
    assert w_p.dtype == torch.float4_e2m1fn_x2
    assert s_p.dtype == torch.float8_e8m0fnu

    res = torch.randn((4, STREAM_COUNT, 256), dtype=torch.bfloat16)
    feat = torch.randn((4, 256), dtype=torch.bfloat16)
    valid = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    qw = torch.ones((STREAM_COUNT, 256), dtype=torch.bfloat16)
    kw = torch.ones((STREAM_COUNT, 256), dtype=torch.bfloat16)
    out = engram_reference_torch(res, feat, valid, wkv, qw, kw)
    assert out.shape == res.shape
    # Padded / image-span rows (valid == 0) must pass residual through bit-identically.
    assert torch.equal(out[2:].view(torch.uint16), res[2:].view(torch.uint16))
    # Live rows must receive non-zero gated residual updates.
    assert (out[:2].float() - res[:2].float()).abs().max().item() > 1e-4
    assert ENGRAM_IN_DIM == 6144 and hidden == 5120
