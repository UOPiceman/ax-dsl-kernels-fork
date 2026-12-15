"""Unit tests for native checkpoint-precision weight binding & TP4 sharding equivalence."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.deepseek_v4_1_flash.kernels.engram_c4_opt import engram_reference_torch
from models.deepseek_v4_1_flash.kernels.weights_native import (
    pack_mxfp8,
    pack_shared_gate_up_fp8,
    tile_decode_weight_fp8,
)


def test_pack_mxfp8_high_precision_and_tiling():
    torch.manual_seed(10)
    w = torch.randn((128, 1024), dtype=torch.float32) * 0.3
    q, s = pack_mxfp8(w)
    assert q.shape == (128, 1024) and q.dtype == torch.float8_e4m3fn
    assert s.shape == (128, 32) and s.dtype == torch.float8_e8m0fnu

    restored = q.float() * s.float().repeat_interleave(32, dim=-1)
    cos = F.cosine_similarity(restored.reshape(-1), w.reshape(-1), dim=0).item()
    assert cos > 0.999, f"MXFP8 precision too low: cos={cos}"

    wt, st = tile_decode_weight_fp8(q, s, max_tile=512)
    assert wt.shape == (2, 128, 512) and st.shape == (2, 128, 16)
    rebuilt_w = wt.transpose(0, 1).contiguous().reshape(128, 1024)
    rebuilt_s = st.transpose(0, 1).contiguous().reshape(128, 32)
    assert torch.equal(rebuilt_w.view(torch.uint8), q.view(torch.uint8))
    assert torch.equal(rebuilt_s.view(torch.uint8), s.view(torch.uint8))

    g_q, g_s = pack_mxfp8(torch.randn((576, 5120)))
    u_q, u_s = pack_mxfp8(torch.randn((576, 5120)))
    pw, ps = pack_shared_gate_up_fp8((g_q, g_s), (u_q, u_s))
    assert pw.shape == (4, 5, 288, 1024) and pw.dtype == torch.float8_e4m3fn
    assert ps.shape == (4, 5, 288, 32) and ps.dtype == torch.float8_e8m0fnu


def test_tp4_attention_and_engram_sharding_equivalence():
    torch.manual_seed(11)
    # 1. TP4 Head/Group-sharded Attention equivalence (16 heads, 2 groups, 1/4 wob per chip)
    T, H, D, G, R, C = 4, 64, 64, 8, 16, 128
    qr = torch.randn(T, 32)
    kv = torch.randn(T, D)
    wqb = torch.randn(H * D, 32) * 0.1
    woa = torch.randn(G * R, (H // G) * D) * 0.1
    wob = torch.randn(C, G * R) * 0.1
    sink = torch.randn(H) * 0.2

    def attn_fn(wqb_w, woa_w, wob_w, sk, h_cnt, g_cnt):
        q = (qr @ wqb_w.T).reshape(T, h_cnt, D)
        sc = torch.einsum("thd,sd->ths", q, kv) * (D ** -0.5)
        pr = F.softmax(torch.cat([sc, sk[None, :, None].expand(T, h_cnt, 1)], dim=-1), dim=-1)[..., :-1]
        o = torch.einsum("ths,sd->thd", pr, kv).reshape(T, g_cnt, (h_cnt // g_cnt) * D)
        oa = torch.einsum("tgd,grd->tgr", o, woa_w.reshape(g_cnt, R, -1)).reshape(T, g_cnt * R)
        return oa @ wob_w.T

    ref_a = attn_fn(wqb, woa, wob, sink, H, G)
    tp4_sum = sum(
        attn_fn(
            wqb[r * (H // 4) * D : (r + 1) * (H // 4) * D],
            woa[r * (G // 4) * R : (r + 1) * (G // 4) * R],
            wob[:, r * (G // 4) * R : (r + 1) * (G // 4) * R],
            sink[r * (H // 4) : (r + 1) * (H // 4)],
            H // 4,
            G // 4,
        )
        for r in range(4)
    )
    assert F.cosine_similarity(tp4_sum.reshape(-1), ref_a.reshape(-1), dim=0).item() > 0.999999

    # 2. TP4 D-sharded Engram equivalence (D/4 per chip + 12-float global stats AllReduce)
    rows, hidden, in_dim = 4, 256, 128
    res = torch.randn(rows, 4, hidden).bfloat16()
    feat = torch.randn(rows, in_dim).bfloat16()
    valid = torch.ones(rows)
    wkv = torch.randn(5 * hidden, in_dim) * 0.1
    qw = torch.randn(4, hidden).bfloat16()
    kw = torch.randn(4, hidden).bfloat16()
    ref_e = engram_reference_torch(res, feat, valid, wkv, qw, kw)

    d_chip = hidden // 4
    wkv_5 = wkv.reshape(5, hidden, in_dim)
    stats = []
    vals = []
    for r in range(4):
        lo, hi = r * d_chip, (r + 1) * d_chip
        proj = feat.float() @ wkv_5[:, lo:hi, :].reshape(5 * d_chip, in_dim).T
        key = proj[:, : 4 * d_chip].reshape(rows, 4, d_chip)
        val = proj[:, 4 * d_chip :]
        src = res[:, :, lo:hi].float()
        metric = src * qw[:, lo:hi].float().unsqueeze(0) * kw[:, lo:hi].float().unsqueeze(0)
        stats.append(torch.stack([(metric * key).sum(-1), src.square().sum(-1), key.square().sum(-1)], dim=0))
        vals.append(val)
    sg = sum(stats)
    dot, src_sq, key_sq = sg[0], sg[1], sg[2]
    score = (dot / (torch.sqrt(src_sq / hidden + 1e-20) * torch.sqrt(key_sq / hidden + 1e-20))) * (hidden ** -0.5)
    gate = torch.sigmoid(torch.sqrt(score.abs().clamp(min=1e-6)) * torch.where(score > 0, 1.0, -1.0)) * valid[:, None]
    out_e = torch.cat(
        [(res[:, :, r * d_chip : (r + 1) * d_chip].float() + gate.unsqueeze(-1) * vals[r].unsqueeze(1)).bfloat16() for r in range(4)],
        dim=-1,
    )
    assert F.cosine_similarity(out_e.float().reshape(-1), ref_e.float().reshape(-1), dim=0).item() > 0.999999
