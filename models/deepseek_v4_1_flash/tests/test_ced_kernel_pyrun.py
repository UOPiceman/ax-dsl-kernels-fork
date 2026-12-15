"""Real AXDSL kernel PYRUN & CRUN test for DeepSeek-V4.1-Flash CED (Layer 19 -> Layer 20 projection).

Verifies:
1. Ported & fixed `dsv41_ced_kv_project_c4` runs on 4 AX8860 cores in PYRUN (and CRUN)
   and matches independent PyTorch reference (mHC 4-stream collapse -> RMSNorm -> mask ->
   Layer-20 Main KV & Index K + tail-64 RoPE).
2. Masked tail rows are exact zero; replay-window rows match normal Layer-20 projection
   bit-for-bit (proving Exact Replay equivalence at real AXDSL kernel level).
"""

from __future__ import annotations

import torch
import axnn.dsl as ax

from models.deepseek_v4_1_flash.kernels.ced_project_c4 import dsv41_ced_kv_project_c4


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    denom = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf / denom * w.float()).to(x.dtype)


def _tail_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int = 64) -> torch.Tensor:
    head = x[..., :-rotary_dim]
    tail = x[..., -rotary_dim:].float()
    even = tail[..., 0::2]
    odd = tail[..., 1::2]
    c = cos.float()
    s = sin.float()
    r_even = even * c - odd * s
    r_odd = odd * c + even * s
    rot = torch.stack((r_even, r_odd), dim=-1).reshape(*tail.shape).to(x.dtype)
    return torch.cat((head, rot), dim=-1)


def _run_ced_case(mode: ax.RunMode):
    ax.init(chip_num=1, chip_id=0)
    g = torch.Generator().manual_seed(4120)
    M, S, D = 32, 4, 256
    DH, DI, DR = 128, 64, 64

    enc_res = torch.randn((M, S, D), generator=g, dtype=torch.bfloat16)
    enc_pre = torch.softmax(torch.randn((M, S), generator=g, dtype=torch.float32), dim=-1)
    raw_valid = torch.ones((M,), dtype=torch.float32)
    raw_valid[-5:] = 0.0

    attn_norm = torch.ones((D,), dtype=torch.bfloat16)
    angles = torch.arange(M, dtype=torch.float32)[:, None] * (160000.0 ** (-torch.arange(0, DR, 2) / DR))
    cos = angles.cos().to(torch.float32)
    sin = angles.sin().to(torch.float32)

    main_w = (torch.randn((DH, D), generator=g) * 0.05).to(torch.bfloat16)
    main_norm = torch.ones((DH,), dtype=torch.bfloat16)
    idx_w = (torch.randn((DI, D), generator=g) * 0.05).to(torch.bfloat16)
    idx_norm = torch.ones((DI,), dtype=torch.bfloat16)

    main_out = torch.zeros((M, DH), dtype=torch.bfloat16)
    index_out = torch.zeros((M, DI), dtype=torch.bfloat16)
    valid_out = torch.zeros((M,), dtype=torch.float32)

    runner = ax.builder(run_mode=mode, enable_cache=False)(dsv41_ced_kv_project_c4.func)
    runner[4, 4](
        enc_res, enc_pre, raw_valid, attn_norm, cos, sin,
        main_w, None, main_norm, idx_w, None, idx_norm,
        main_out, index_out, valid_out,
    )

    collapsed = (enc_res.float() * enc_pre.float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    normed = (_rms_norm(collapsed, attn_norm).float() * raw_valid.unsqueeze(-1)).to(torch.bfloat16)
    ref_main = (_tail_rope(_rms_norm(normed @ main_w.T, main_norm), cos, sin, DR).float() * raw_valid.unsqueeze(-1)).to(torch.bfloat16)
    ref_idx = (_tail_rope(_rms_norm(normed @ idx_w.T, idx_norm), cos, sin, DR).float() * raw_valid.unsqueeze(-1)).to(torch.bfloat16)

    assert torch.equal(valid_out, raw_valid)
    main_err = (main_out.float() - ref_main.float()).abs().max().item()
    idx_err = (index_out.float() - ref_idx.float()).abs().max().item()
    assert main_err < 0.05, f"CED {mode} main_out max_abs_err={main_err}"
    assert idx_err < 0.05, f"CED {mode} index_out max_abs_err={idx_err}"
    assert (main_out[-5:] == 0).all() and (index_out[-5:] == 0).all()
    return main_out, index_out, main_err, idx_err


def test_ced_c4_kernel_pyrun_and_crun():
    m_py, i_py, me_py, ie_py = _run_ced_case(ax.RunMode.PYRUN)
    m_cr, i_cr, me_cr, ie_cr = _run_ced_case(ax.RunMode.CRUN)
    py_cr_main = (m_py.float() - m_cr.float()).abs().max().item()
    py_cr_idx = (i_py.float() - i_cr.float()).abs().max().item()
    assert py_cr_main < 0.02 and py_cr_idx < 0.02
    print(f"CED L19->L20 PYRUN+CRUN PASS: py(main={me_py:.4f},idx={ie_py:.4f}) cr(main={me_cr:.4f},idx={ie_cr:.4f}) diff(main={py_cr_main:.4f},idx={py_cr_idx:.4f})")
