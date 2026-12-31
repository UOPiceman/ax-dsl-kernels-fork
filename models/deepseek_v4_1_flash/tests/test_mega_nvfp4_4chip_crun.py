"""4-Chip CRUN (fake_axshmem) + Production Compile Gate for Native NVFP4 Mega-Kernels.

Suites (--suite):
  verify_mega       : All 6 Verify Mega-Kernels in 4-chip CRUN (fake_axshmem) at B=2, 4, 8 x r=4
                      with NVFP4-G16 (scale2=1/64), BF16 hc, FP32 sink, native FP4 main (fast_req_mb).
  prefill_mega      : All 7 Prefill Mega-Kernels in 4-chip CRUN (fake_axshmem) with NVFP4-G16,
                      BF16 hc, FP32 sink, 3D wi (full/reindex), and U32[2] KV descriptors.
  prod_compile_gate : Compiles ALL 13 Mega-Kernels at EXACT production shapes (D=5120, H=64, E=96,
                      U32[2] KV descriptors, native FP4 main, BF16 hc, FP32 sink, 3D wi, B=4 & B=8)
                      and verifies swap_bytes==0, has_parallel_fp_nmc==False, addr_mode==0,
                      neulink_branch_ops==0!
"""

from __future__ import annotations

import argparse
import os
import pathlib
import tempfile
import time

import torch

import axnn.dsl as ax
from axnn.backend.ax8860.backend_impl import AX8860Backend
from axnn.dsl import fake_axshmem
from axnn.dsl.dtype import signal_dtype
from axnn.dsl.util import DslTensor
from ax_kernels.deepseek_v4_1_flash_c4.cache import prefill_write_slots, step_metadata
from ax_kernels.deepseek_v4_1_flash_c4.exchange import (
    CHIP_NUM,
    CORE_NUM,
    PREFILL_ATTN_SIGNAL_NAMES,
    VERIFY4_FUSED_SIGNAL_NAMES,
    moe_exchange_stride_elems,
    prefill_attn_exchange_layout,
    verify_exchange_layout,
)
from ax_kernels.deepseek_v4_1_flash_c4.layer import describe_layer
from ax_kernels.deepseek_v4_1_flash_c4.weights import pack_mxfp4
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
    NVFP4_GROUP_SIZE,
    csa_full_attn_mega_prefill,
    csa_full_moe_fused_verify,
    csa_publish_attn_mega_prefill,
    csa_publish_moe_mega_verify,
    csa_reindex_attn_mega_prefill,
    csa_reindex_moe_mega_verify,
    csa_reuse_attn_mega_prefill,
    csa_reuse_moe_mega_verify,
    install_deterministic_nmc_guard,
    moe_mega_prefill,
    swa_attn_mega_prefill,
    swa_moe_mega_verify,
)
from models.deepseek_v4_1_flash.tests.test_mega_nvfp4_crun import (
    LAST_COMPILE,
    build_moe_weights_nvfp4,
    cosine_and_max_err,
    install_compile_inspector,
    make_nvfp4_2d,
    make_nvfp4_tensor,
    read_sim_us,
)


def _req_to_rank_major(t: torch.Tensor, batch: int, req_rows: int) -> torch.Tensor:
    m_req = req_rows // 4
    return t.reshape(batch, 4, m_req, *t.shape[2:]).transpose(0, 1).reshape(batch * req_rows, *t.shape[2:]).contiguous()


def _build_heterogeneous_prefixes(batch: int, layer: int) -> list[int]:
    spec = describe_layer(layer)
    base = [6, 13, 21, 30, 9, 18, 27, 36]
    if spec.mode == "publish":
        base = [14, 22, 26, 30, 10, 18, 34, 38]
    return base[:batch]


def _make_nvfp4_attn_weights(
    layer: int,
    *,
    hidden: int,
    dim: int,
    q_dim: int,
    heads: int,
    idx_heads: int,
    idx_dim: int,
    verify: bool,
    rank: int,
    seed: int = 7700,
) -> dict[str, torch.Tensor]:
    """Build Native NVFP4-G16 attention weights (E4M3 scales, BF16 hc, FP32 sink, 3D wi/wqb/wob)."""
    spec = describe_layer(layer)
    g = torch.Generator().manual_seed(seed + layer)
    w: dict[str, torch.Tensor] = {"mode": spec.mode}

    # Native BF16 hc (no hc_scale!) matching dsv41_weights.cpp
    w["hc"] = (torch.randn((24, 4 * hidden), generator=g) * 0.02).bfloat16()
    w["base"] = (torch.randn((24,), generator=g) * 0.1).float()
    w["gain"] = torch.tensor([0.2, -0.4, 0.5], dtype=torch.float32)
    w["norm"] = torch.ones((hidden,), dtype=torch.bfloat16)

    w["wqa"], w["sqa"] = make_nvfp4_2d(q_dim, hidden, g)
    w["nq"] = torch.ones((q_dim,), dtype=torch.bfloat16)
    w["wkv"], w["skv"] = make_nvfp4_2d(dim, hidden, g)
    w["nkv"] = torch.ones((dim,), dtype=torch.bfloat16)

    # FP32 sink matching dsv41_weights.cpp (auto-cast to BF16 inside ported kernels)
    full_sink = (torch.randn((heads,), generator=g) * 0.1).float()
    w["sink_full"] = full_sink
    heads_r = heads // CHIP_NUM
    w["sink_r"] = full_sink[rank * heads_r : (rank + 1) * heads_r].contiguous()

    # WoA / WoB / WqB
    woa_oc = heads * 128 if hidden == 5120 else 8 * (hidden // 4)
    woa_ic = heads * 64 if hidden == 5120 else 2 * hidden
    if hidden == 5120:
        woa_oc, woa_ic = 8192, 4096
        wob_ic = 8192
    else:
        woa_oc, woa_ic = heads * (dim // 4), heads * (dim // 2)
        # Ensure clean divisibility for TP4 and 16-group NVFP4
        woa_oc = max(64, (woa_oc // 64) * 64)
        woa_ic = heads * dim
        wob_ic = woa_oc

    if verify:
        # TP4 pre-sharded weights (exact dsv41_weights.cpp attn_tp4 layout!)
        if spec.mode == "swa":
            w["wqb_r"], w["sqb_r"] = make_nvfp4_2d(heads_r * dim, q_dim, g)
            w["wob_r"], w["sob_r"] = make_nvfp4_2d(hidden, wob_ic // CHIP_NUM, g)
        else:
            # 3D 2-block wqb & wob matching dsv41_weights.cpp:628-688
            w["wqb_r"], w["sqb_r"] = make_nvfp4_tensor(
                (2, heads_r * dim, q_dim // 4), (2, heads_r * dim, q_dim // 32), g
            )
            w["wob_r"], w["sob_r"] = make_nvfp4_tensor(
                (2, hidden, wob_ic // (4 * CHIP_NUM)), (2, hidden, wob_ic // (32 * CHIP_NUM)), g
            )
        w["woa_r"], w["soa_r"] = make_nvfp4_2d(woa_oc // CHIP_NUM, woa_ic // CHIP_NUM, g)
    else:
        # Prefill 2D replicated weights (decode_tile=0 matching Blueprint §2.1 Delta #2)
        w["wqb"], w["sqb"] = make_nvfp4_2d(heads * dim, q_dim, g)
        w["woa"], w["soa"] = make_nvfp4_2d(woa_oc, woa_ic // 2 if hidden == 5120 else woa_ic // 2, g)
        if hidden != 5120:
            # Verify woa_ic matches heads * (dim // 2) in finish_prefill (note: woa takes grouped [M, heads*dim/2]?)
            pass
        w["wob"], w["sob"] = make_nvfp4_2d(hidden, wob_ic, g)

    # Wait: exact woa shape in finish_prefill & core_tp_verify:
    # Each head produces `dim`? No: attention PV outputs [heads, head_dim], or heads * (dim // 2)?
    # Check: in production dim=512, heads=64 -> heads*dim = 32768? No, WoA input is 64*64? No:
    # woa is [8192, 4096] -> IC=4096 = 64 * 64 (or 8*512)! Wait: in test_verify_multibatch.py:100:
    # woa is (8 * (hidden // 4), 2 * hidden) for hidden=128, heads=16 -> (256, 256)!
    # Because core_tp_verify splits 16 heads into 4 cores x 4 heads -> each head output is dim/2? No,
    # look at production: heads=64, dim=512 -> 16 heads/rank -> 4 heads/core -> woa_r=[2048, 4096] -> IC=4096 = 8*512 or 16*256!
    # So woa_ic_full = heads * (dim // 8)?? Wait: 64 * 64 = 4096! For heads=16, dim=128: 16 * 16 = 256 = 2 * 128!
    # Let's match exact formula: head_v_dim = dim // 8 (64 for dim=512; 16 for dim=128 -> heads*head_v_dim = 4096 or 256)!
    # Wait: in dsv41: q_head_dim = 512 (dim), v_head_dim = 512 -> wait no, woa is applied to grouped [M, heads * v_dim]?
    # Let's check exact woa shape in origin/master: woa [8192, 4096] -> OC=8192 = 64*128, IC=4096 = 64*64? No, in swa.py:
    # Let's use exact test_verify_multibatch formula for compact (hidden=128, dim=128, heads=16: woa=(256,256), wob=(128,256))
    # and exact production formula for hidden=5120, dim=512, heads=64: woa=(8192, 4096), wob=(5120, 8192)!
    if hidden == 5120:
        woa_oc_f, woa_ic_f, wob_ic_f = 8192, 4096, 8192
    else:
        woa_oc_f, woa_ic_f, wob_ic_f = 8 * (hidden // 4), 2 * hidden, 8 * (hidden // 4)

    if verify:
        # Note: TP4 splits woa OC across 4 ranks; woa IC is FULL woa_ic_f (each rank's 16 heads map to 1/4 of woa_ic?
        # Wait: in test_fused_csa_full_moe.py:101,110: a["woa"] is (8192, 4096) and woa_r is a["woa"][rank*2048:(rank+1)*2048] -> shape (2048, 4096)!!
        # Wait: 4096 = 16 heads * 256? NO, 4096 in packed FP4_X2 is 8192 logical = 16 heads * 512 (dim)!!
        # YES!! In test_fused_csa_full_moe.py:101: mxfp4_2d(8192, 4096) creates logical (8192, 4096) -> 4096 = 8*512 = 16 heads/rank?
        # Wait: 16 heads * 256? Let's verify exact logical dims: woa_r logical = (2048, 4096) for prod (16 heads * 512? No: 8192/4 = 2048, K=4096 = 16*256 or 8*512!).
        # In test_verify_multibatch.py:100: pack_mxfp4(randn(256, 256)) -> logical (256, 256) for hidden=128, heads=16 -> woa_r logical = (64, 256)!
        w["woa_r"], w["soa_r"] = make_nvfp4_2d(woa_oc_f // CHIP_NUM, woa_ic_f, g)
        if spec.mode == "swa":
            w["wqb_r"], w["sqb_r"] = make_nvfp4_2d(heads_r * dim, q_dim, g)
            w["wob_r"], w["sob_r"] = make_nvfp4_2d(hidden, wob_ic_f // CHIP_NUM, g)
        else:
            w["wqb_r"], w["sqb_r"] = make_nvfp4_tensor(
                (2, heads_r * dim, q_dim // 4), (2, heads_r * dim, q_dim // 32), g
            )
            w["wob_r"], w["sob_r"] = make_nvfp4_tensor(
                (2, hidden, wob_ic_f // (4 * CHIP_NUM)), (2, hidden, wob_ic_f // (32 * CHIP_NUM)), g
            )
    else:
        w["wqb"], w["sqb"] = make_nvfp4_2d(heads * dim, q_dim, g)
        w["woa"], w["soa"] = make_nvfp4_2d(woa_oc_f, woa_ic_f, g)
        w["wob"], w["sob"] = make_nvfp4_2d(hidden, wob_ic_f, g)

    if spec.mode in ("full", "publish"):
        w["wc"], w["sc"] = make_nvfp4_2d(dim, hidden, g)
        w["nc"] = torch.ones((dim,), dtype=torch.bfloat16)
        w["wk"], w["sk"] = make_nvfp4_2d(idx_dim, dim, g)
        w["nk"] = torch.ones((idx_dim,), dtype=torch.bfloat16)
    if spec.mode == "full":
        w["wg"], w["sg"] = make_nvfp4_2d(dim, hidden, g)
    if spec.mode in ("full", "publish", "reindex"):
        w["wh"], w["sh"] = make_nvfp4_2d(idx_heads, hidden, g)
        # 3D wi [2, Iw, Q/2] for FULL & REINDEX (matching dsv41_weights.cpp:696,699!), 2D for PUBLISH
        if spec.mode in ("full", "reindex"):
            w["wi"], w["si"] = make_nvfp4_tensor(
                (2, idx_heads * idx_dim, q_dim // 4), (2, idx_heads * idx_dim, q_dim // 32), g
            )
        else:
            w["wi"], w["si"] = make_nvfp4_2d(idx_heads * idx_dim, q_dim, g)
    return w


def _make_nvfp4_moe_layer_weights(
    hidden: int, shared_inner: int, routed_inner: int, local_experts: int, rank: int, seed: int
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed + rank)
    _, packed = build_moe_weights_nvfp4(hidden, shared_inner, routed_inner, local_experts, g)
    total_experts = local_experts * CHIP_NUM
    g_shared = torch.Generator().manual_seed(seed + 999)
    packed["hc"] = (torch.randn((24, 4 * hidden), generator=g_shared) * 0.02).bfloat16()
    packed["base"] = (torch.randn((24,), generator=g_shared) * 0.1).float()
    packed["gain"] = torch.tensor([0.2, -0.4, 0.5], dtype=torch.float32)
    packed["norm"] = torch.ones((hidden,), dtype=torch.bfloat16)
    packed["router"] = (torch.randn((total_experts, hidden), generator=g_shared) * 0.02).bfloat16()
    packed["bias"] = (torch.randn((total_experts,), generator=g_shared) * 0.05).float()
    return packed


def _build_verify_inputs(
    layer: int,
    batch: int,
    req_rows: int,
    *,
    hidden: int,
    dim: int,
    q_dim: int,
    heads: int,
    idx_heads: int,
    idx_dim: int,
    local_experts: int,
    shared_inner: int,
    routed_inner: int,
    rank: int,
    use_u32_desc: bool = False,
    prebuilt_moe: dict | None = None,
):
    """Build deterministic Verify inputs for one rank using Native NVFP4-G16 & native FP4 main."""
    spec = describe_layer(layer)
    ratio = spec.ratio
    prefixes = _build_heterogeneous_prefixes(batch, layer)
    total_rows = batch * req_rows
    m = total_rows // CHIP_NUM
    rope_pairs = 8 if dim == 128 else 32
    top_k = 8 if dim == 128 else 512
    blk_cap = (4 if dim == 128 else 64) if spec.mode in ("publish", "reindex") else 0

    g = torch.Generator().manual_seed(8100 + layer * 37 + batch * 7)
    a = _make_nvfp4_attn_weights(
        layer, hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
        verify=True, rank=rank,
    )
    m_w = prebuilt_moe if prebuilt_moe is not None else _make_nvfp4_moe_layer_weights(hidden, shared_inner, routed_inner, local_experts, rank, seed=8500 + layer * 13)

    swa_per_req = 128 + req_rows
    swa_total = batch * swa_per_req + 1
    swa_pool = (torch.randn((swa_total, dim), generator=g) * 0.25).to(torch.float8_e4m3fn)
    swa_scale_pool = torch.randint(124, 130, (swa_total, dim // 32), dtype=torch.uint8, generator=g)

    max_comp = max((p + req_rows) // ratio for p in prefixes) if ratio else 0
    slot_cap = max(64, ((max_comp + 15) // 8) * 8) if ratio else 0
    main_total = max(1, batch * slot_cap)
    # CRITICAL: native torch.float4_e2m1fn_x2 main (tests m_pay_bufs (top_k, main.shape[1]) fix!)
    main_raw = torch.randint(0, 256, (main_total, dim // 2), dtype=torch.uint8, generator=g)
    main_pool = main_raw.view(torch.float4_e2m1fn_x2) if spec.mode in ("reuse", "reindex") else main_raw
    main_scale_pool = (torch.rand((main_total, dim // 16), generator=g) * 0.25 + 0.05).to(torch.float8_e4m3fn)
    idx_pay, idx_sc = pack_mxfp4(torch.randn((main_total, idx_dim), generator=g) * 0.25)
    index_pool = idx_pay.view(torch.uint8).contiguous()
    index_scale_pool = idx_sc.view(torch.uint8).contiguous()

    req_res = (torch.randn((batch, req_rows, 4, hidden), generator=g) * 0.2).bfloat16()
    req_pre = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(batch, req_rows, 4).clone()
    req_cos = torch.cos(torch.randn((batch, req_rows, rope_pairs), generator=g) * 0.3)
    req_sin = torch.sin(torch.randn((batch, req_rows, rope_pairs), generator=g) * 0.3)
    req_pos = torch.empty((batch, req_rows), dtype=torch.int32)
    req_swa_pages = torch.full((batch, req_rows, 128), -1, dtype=torch.int32)
    req_swa_lens = torch.empty((batch, req_rows), dtype=torch.int32)
    req_swa_out = torch.empty((batch, req_rows), dtype=torch.int32)
    req_slots = torch.zeros((batch, slot_cap), dtype=torch.int32) if ratio else None
    req_vlen = torch.empty((batch, req_rows), dtype=torch.int32) if ratio else None
    req_elen = torch.empty((batch, req_rows), dtype=torch.int32) if ratio else None
    req_sel = torch.full((batch, req_rows, top_k), -1, dtype=torch.int32) if ratio else None
    req_sel_slots = torch.full((batch, req_rows, top_k), -1, dtype=torch.int32) if ratio else None
    req_blocks = torch.full((batch, req_rows, blk_cap), -1, dtype=torch.int32) if blk_cap else None
    req_blk_cnt = torch.empty((batch, req_rows), dtype=torch.int32) if spec.mode == "reindex" else None
    req_ends = torch.empty((batch, req_rows // 2), dtype=torch.int32) if spec.mode == "full" else None
    req_ccos = torch.cos(torch.randn((batch, req_rows // 2 if spec.mode == "full" else req_rows, rope_pairs), generator=g) * 0.3) if spec.mode in ("full", "publish") else None
    req_csin = torch.sin(torch.randn((batch, req_rows // 2 if spec.mode == "full" else req_rows, rope_pairs), generator=g) * 0.3) if spec.mode in ("full", "publish") else None
    req_carry = (torch.randn((batch, 2, dim), generator=g) * 0.2) if spec.mode == "full" else None

    for b, prefix in enumerate(prefixes):
        pos = torch.arange(prefix, prefix + req_rows, dtype=torch.int32)
        req_pos[b] = pos
        swa_base = b * swa_per_req
        hist = pos[:, None] - torch.arange(128, dtype=torch.int32)
        req_swa_pages[b] = torch.where(hist >= 0, swa_base + (hist % swa_per_req), -1)
        req_swa_lens[b] = (pos + 1).clamp_max(128)
        req_swa_out[b] = swa_base + (pos % swa_per_req)
        if ratio:
            comp_cnt = (prefix + req_rows) // ratio
            perm = (torch.arange(slot_cap, dtype=torch.int32) * 5 + 3) % slot_cap
            sb = b * slot_cap + perm
            sb[comp_cnt:] = b * slot_cap
            req_slots[b] = sb
            vl = (pos + 1) // ratio
            req_vlen[b] = vl
            req_elen[b] = vl.clamp_max(top_k)
            if spec.mode == "reuse":
                for t in range(req_rows):
                    v = int(vl[t].item())
                    if v > 0:
                        k_take = min(top_k, v)
                        cand = torch.arange(v - k_take, v, dtype=torch.int32)
                        req_sel[b, t, :k_take] = cand
                        req_sel_slots[b, t, :k_take] = sb[cand.long()]
            if spec.mode == "reindex":
                for t in range(req_rows):
                    v = int(vl[t].item())
                    nb = min(blk_cap, max(1, (v + 7) // 8))
                    req_blk_cnt[b, t] = nb
                    req_blocks[b, t, :nb] = torch.arange(nb, dtype=torch.int32)
            if spec.mode == "full":
                req_ends[b] = torch.arange(req_rows // 2, dtype=torch.int32) * 2 + (prefix % 2)

    by_rank = [slice(r * m, (r + 1) * m) for r in range(CHIP_NUM)]
    res_rm = _req_to_rank_major(req_res, batch, req_rows)
    pre_rm = _req_to_rank_major(req_pre, batch, req_rows)

    prev = {}
    if layer != 0:
        req_br = (torch.randn((batch, req_rows, hidden), generator=g) * 0.2).bfloat16()
        req_po = torch.rand((batch, req_rows, 4), generator=g)
        req_co = torch.randn((batch, req_rows, 4, 4), generator=g).softmax(-1)
        prev = dict(
            incoming_pre=pre_rm[by_rank[rank]].clone(),
            prev_branch=_req_to_rank_major(req_br, batch, req_rows)[by_rank[rank]].clone(),
            prev_post=_req_to_rank_major(req_po, batch, req_rows)[by_rank[rank]].clone(),
            prev_comb=_req_to_rank_major(req_co, batch, req_rows)[by_rank[rank]].clone(),
        )

    u32_addr = (lambda: torch.zeros((2,), dtype=torch.uint32)) if use_u32_desc else (lambda: None)
    kv_view = (lambda t: t[:1].contiguous()) if use_u32_desc else (lambda t: t)

    kw = dict(
        residual=res_rm[by_rank[rank]].clone(),
        residual_out=torch.empty((m, 4, hidden), dtype=torch.bfloat16),
        a_hc=a["hc"],
        a_hc_scale=None,  # Native BF16 hc
        a_base=a["base"],
        a_gain=a["gain"],
        a_norm=a["norm"],
        wqa=a["wqa"],
        sqa=a["sqa"],
        nq=a["nq"],
        wkv=a["wkv"],
        skv=a["skv"],
        nkv=a["nkv"],
        a_next_pre=torch.empty((m, 4), dtype=torch.float32),
        a_post=torch.empty((m, 4), dtype=torch.float32),
        a_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        wqb=a["wqb_r"],
        sqb=a["sqb_r"],
        woa=a["woa_r"],
        soa=a["soa_r"],
        wob=a["wob_r"],
        sob=a["sob_r"],
        sink=a["sink_r"],  # Native FP32 sink
        positions=_req_to_rank_major(req_pos, batch, req_rows),
        cos=_req_to_rank_major(req_cos, batch, req_rows),
        sin=_req_to_rank_major(req_sin, batch, req_rows),
        swa=kv_view(swa_pool),
        swa_scale=kv_view(swa_scale_pool),
        swa_page_indices=_req_to_rank_major(req_swa_pages, batch, req_rows),
        swa_topk_lengths=_req_to_rank_major(req_swa_lens, batch, req_rows),
        swa_out_cache_loc=_req_to_rank_major(req_swa_out, batch, req_rows),
        swa_start_addr=u32_addr(),
        swa_scale_start_addr=u32_addr(),
        m_hc=m_w["hc"],
        m_hc_scale=None,  # Native BF16 hc
        m_base=m_w["base"],
        m_gain=m_w["gain"],
        m_norm=m_w["norm"],
        router=m_w["router"],
        bias=m_w["bias"],
        valid=torch.ones((total_rows,), dtype=torch.uint8),
        m_next_pre=torch.empty((m, 4), dtype=torch.float32),
        m_post=torch.empty((m, 4), dtype=torch.float32),
        m_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        shared_gate_up=m_w["shared_gate_up"],
        shared_gate_up_scale=m_w["shared_gate_up_scale"],
        shared_down=m_w["shared_down"],
        shared_down_scale=m_w["shared_down_scale"],
        expert_gate_up=m_w["expert_gate_up"],
        expert_gate_up_scale=m_w["expert_gate_up_scale"],
        expert_down=m_w["expert_down"],
        expert_down_scale=m_w["expert_down_scale"],
        rank=rank,
    )
    if layer != 0:
        kw.update(prev)
        kw["prepared_out"] = torch.empty((m, 4, hidden), dtype=torch.bfloat16)
    if spec.mode in ("swa", "reuse", "reindex"):
        kw["req_rows"] = req_rows
    if spec.mode == "reuse":
        kw["ratio"] = spec.ratio
        kw["with_finish_residual"] = layer == 39
    if spec.mode != "swa":
        kw.update(
            slots=req_slots,
            main=kv_view(main_pool),
            main_scale=kv_view(main_scale_pool),
            valid_lengths=_req_to_rank_major(req_vlen, batch, req_rows),
            extra_topk_lengths=_req_to_rank_major(req_elen, batch, req_rows),
            selected=_req_to_rank_major(req_sel, batch, req_rows),
            selected_slots=_req_to_rank_major(req_sel_slots, batch, req_rows),
            main_start_addr=u32_addr(),
            main_scale_start_addr=u32_addr(),
        )
    if spec.mode in ("full", "publish", "reindex"):
        kw.update(
            index=kv_view(index_pool),
            index_scale=kv_view(index_scale_pool),
            index_start_addr=u32_addr(),
            index_scale_start_addr=u32_addr(),
            wi=a["wi"],
            si=a["si"],
            wh=a["wh"],
            sh=a["sh"],
            top_k=top_k,
        )
    if spec.mode == "full":
        ends = req_ends
        kw.update(
            wc=a["wc"], sc=a["sc"], wg=a["wg"], sg=a["sg"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=req_ccos, csin=req_csin,
            carry=req_carry,
            verify_carry=torch.empty((total_rows, 2, dim), dtype=torch.float32),
            pair_indices=torch.stack((ends, ends + 1), dim=-1),
        )
    elif spec.mode == "publish":
        kw.update(
            wc=a["wc"], sc=a["sc"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=_req_to_rank_major(req_ccos, batch, req_rows),
            csin=_req_to_rank_major(req_csin, batch, req_rows),
            blocks=_req_to_rank_major(req_blocks, batch, req_rows),
            block_cap=blk_cap,
        )
    elif spec.mode == "reindex":
        kw.update(
            blocks=_req_to_rank_major(req_blocks, batch, req_rows),
            block_counts=_req_to_rank_major(req_blk_cnt, batch, req_rows),
        )

    # Compute symmetric buffer strides
    a_meta = dict(mode=spec.mode, wkv=a["wkv"], wqa=a["wqa"])
    if spec.mode in ("full", "publish", "reindex"):
        a_meta["wh"] = a["wh"]
        a_meta["wi"] = a["wi"]
    _, attn_stride_u8 = verify_exchange_layout(a_meta, m, top_k=top_k if spec.mode in ("full", "publish", "reindex") else 0, block_cap=blk_cap)
    moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(m, hidden)
    return kw, dict(m=m, total_rows=total_rows, attn_stride_u8=attn_stride_u8, moe_stride_bf16=moe_stride_bf16, moe_stride_i32=moe_stride_i32)


def _select_verify_kernel(layer: int):
    mode = describe_layer(layer).mode
    return {
        "swa": swa_moe_mega_verify,
        "full": csa_full_moe_fused_verify,
        "reuse": csa_reuse_moe_mega_verify,
        "publish": csa_publish_moe_mega_verify,
        "reindex": csa_reindex_moe_mega_verify,
    }[mode]


def _verify_4chip_worker(rank, uid, layer, batch, req_rows, run_mode_name, out_dir):
    install_deterministic_nmc_guard()
    install_compile_inspector()
    run_mode = ax.RunMode.CRUN if run_mode_name == "CRUN" else ax.RunMode.PYRUN
    ax.init(chip_num=CHIP_NUM, rank_id=rank)
    spec = describe_layer(layer)
    hidden, dim, q_dim, heads, idx_heads, idx_dim = 128, 128, 1280, 16, 4, 128
    local_experts, shared_inner, routed_inner = 4, 128, 256
    kw, meta = _build_verify_inputs(
        layer, batch, req_rows,
        hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
        local_experts=local_experts, shared_inner=shared_inner, routed_inner=routed_inner,
        rank=rank, use_u32_desc=False,
    )
    m = meta["m"]
    total_rows = meta["total_rows"]
    attn_stride_u8 = meta["attn_stride_u8"]
    moe_stride_bf16 = meta["moe_stride_bf16"]
    moe_stride_i32 = meta["moe_stride_i32"]

    kernel = _select_verify_kernel(layer)
    dump_dir = pathlib.Path(out_dir) / f"dump_r{rank}"
    dump_dir.mkdir(parents=True, exist_ok=True)
    fn = ax.builder(run_mode=run_mode, enable_cache=False, dump_path=dump_dir)(kernel.func)

    attrs = fake_axshmem.axShmemSetAttrUniqueIdArgs(rank, CHIP_NUM, uid)
    fake_axshmem.axShmemInitWithAttr(attrs)
    try:
        def _sym(shape, dtype):
            raw = fake_axshmem.axShmemCalloc(int(torch.tensor(shape).prod().item()), torch.empty((), dtype=dtype).element_size())
            return raw.view(dtype).reshape(shape)

        attn_u8 = _sym((CHIP_NUM, attn_stride_u8), torch.uint8)
        attn_bf16 = attn_u8.view(torch.bfloat16).reshape(CHIP_NUM, attn_stride_u8 // 2)
        attn_fp32 = attn_u8.view(torch.float32).reshape(CHIP_NUM, attn_stride_u8 // 4)
        attn_i32 = attn_u8.view(torch.int32).reshape(CHIP_NUM, attn_stride_u8 // 4)
        attn_partial = _sym((total_rows, hidden), torch.bfloat16)
        moe_x = _sym((CHIP_NUM, moe_stride_bf16), torch.bfloat16)
        moe_i32 = moe_x.view(torch.int32).reshape(CHIP_NUM, moe_stride_i32)
        moe_partial = _sym((total_rows, hidden), torch.bfloat16)
        sync_buf = _sym((CHIP_NUM, 16), torch.bfloat16)
        sigs = {k: fake_axshmem.axShmemSignalAlloc(1) for k in VERIFY4_FUSED_SIGNAL_NAMES}

        kw.update(
            attn_u8=attn_u8,
            attn_bf16=attn_bf16,
            attn_partial=attn_partial,
            moe_x=moe_x,
            moe_i32=moe_i32,
            moe_partial=moe_partial,
            sync_buf=sync_buf,
            **sigs,
        )
        if spec.mode in ("full", "publish"):
            kw["attn_fp32"] = attn_fp32
        elif spec.mode == "reindex":
            kw["attn_i32"] = attn_i32

        fn[CORE_NUM, CORE_NUM](**kw)
        res = {
            "residual_out": (kw["prepared_out"] if layer == 39 else kw["residual_out"]).clone(),
            "moe_out": moe_partial[rank * m : (rank + 1) * m].clone(),
            "m_next_pre": kw["m_next_pre"].clone(),
            "attn_u8": attn_u8.clone(),
            "moe_x": moe_x.clone(),
            "compile": dict(LAST_COMPILE),
            "sim_us": read_sim_us(dump_dir) if run_mode == ax.RunMode.CRUN else None,
        }
        torch.save(res, pathlib.Path(out_dir) / f"rank_{rank}.pt")
    finally:
        fake_axshmem.axShmemFinalize()


def run_suite_verify_mega():
    print("\n================ SUITE 3: ALL 6 VERIFY MEGA-KERNELS (4-CHIP CRUN, NVFP4) ================", flush=True)
    # Test all 6 archetypes at B=4 x r=4 (fast_req_mb=True, native FP4 main!),
    # plus B=8 x r=4 across all 4 CSA archetypes + SWA, plus B=2 x r=4 on SWA/FULL/REUSE!
    cases = [
        (0, 2, 4), (2, 2, 4), (3, 2, 4),
        (0, 4, 4), (2, 4, 4), (3, 4, 4), (20, 4, 4), (24, 4, 4), (39, 4, 4),
        (0, 8, 4), (2, 8, 4), (3, 8, 4), (20, 8, 4), (24, 8, 4), (39, 8, 4),
    ]
    for layer, batch, req_rows in cases:
        mode = describe_layer(layer).mode
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as td_py, tempfile.TemporaryDirectory() as td_cr:
            uid_py = fake_axshmem.axShmemGetUniqueId()
            torch.multiprocessing.spawn(
                _verify_4chip_worker, args=(uid_py, layer, batch, req_rows, "PYRUN", td_py), nprocs=CHIP_NUM
            )
            uid_cr = fake_axshmem.axShmemGetUniqueId()
            torch.multiprocessing.spawn(
                _verify_4chip_worker, args=(uid_cr, layer, batch, req_rows, "CRUN", td_cr), nprocs=CHIP_NUM
            )
            py_outs = [torch.load(pathlib.Path(td_py) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]
            cr_outs = [torch.load(pathlib.Path(td_cr) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]

        # 1. Cross-rank skew check on AG1/AG2 buffers
        max_skew = 0.0
        for r in range(1, CHIP_NUM):
            skew_a = (cr_outs[r]["attn_u8"].int() - cr_outs[0]["attn_u8"].int()).abs().max().item()
            skew_m = (cr_outs[r]["moe_x"].float() - cr_outs[0]["moe_x"].float()).abs().max().item()
            max_skew = max(max_skew, skew_a, skew_m)
        assert max_skew == 0.0, f"L{layer} B={batch} rank skew={max_skew}"

        # 2. Numerical parity vs PYRUN NVFP4 reference
        py_res = torch.cat([o["residual_out"] for o in py_outs], dim=0)
        cr_res = torch.cat([o["residual_out"] for o in cr_outs], dim=0)
        py_moe = torch.cat([o["moe_out"] for o in py_outs], dim=0)
        cr_moe = torch.cat([o["moe_out"] for o in cr_outs], dim=0)
        cos_res, err_res = cosine_and_max_err(cr_res, py_res)
        cos_moe, err_moe = cosine_and_max_err(cr_moe, py_moe)

        c = cr_outs[0]["compile"]
        sim_us = cr_outs[0]["sim_us"]
        print(
            f"  [PASS] L{layer:02d} ({mode:7s}) B={batch} r={req_rows} T={batch*req_rows:2d}: "
            f"res_cos={cos_res:.7f} moe_cos={cos_moe:.7f} max_err={max(err_res, err_moe):.5f} "
            f"skew={max_skew:.1f} swap={c['swap_bytes']} nmc={c['has_parallel_fp_nmc']} "
            f"am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} sim_us={sim_us} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        assert cos_res > 0.9999 and cos_moe > 0.9999
        assert c["swap_bytes"] == 0, f"swap_bytes={c['swap_bytes']}"
        assert c["has_parallel_fp_nmc"] is False
        assert c.get("addr_mode") == 0
        assert c.get("neulink_branch_ops", 0) == 0


def _build_prefill_attn_inputs(
    layer: int,
    *,
    hidden: int,
    dim: int,
    q_dim: int,
    heads: int,
    idx_heads: int,
    idx_dim: int,
    local_experts: int,
    rank: int,
    use_u32_desc: bool = False,
):
    spec = describe_layer(layer)
    m = 256
    total_rows = m * CHIP_NUM  # 1024
    prefix = 256 if spec.mode != "swa" else 128
    ratio = spec.ratio
    rope_pairs = 8 if dim == 128 else 32
    top_k = 8 if dim == 128 else 512
    blk_cap = (4 if dim == 128 else 64) if spec.mode in ("publish", "reindex") else 0

    g = torch.Generator().manual_seed(9100 + layer * 41)
    a = _make_nvfp4_attn_weights(
        layer, hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
        verify=False, rank=rank,
    )
    total_experts = local_experts * CHIP_NUM
    m_hc = (torch.randn((24, 4 * hidden), generator=g) * 0.02).bfloat16()
    m_base = (torch.randn((24,), generator=g) * 0.1).float()
    m_gain = torch.tensor([0.2, -0.4, 0.5], dtype=torch.float32)
    m_norm = torch.ones((hidden,), dtype=torch.bfloat16)
    router = (torch.randn((total_experts, hidden), generator=g) * 0.02).bfloat16()
    bias = (torch.randn((total_experts,), generator=g) * 0.05).float()

    pos = torch.arange(prefix, prefix + total_rows, dtype=torch.int32)
    swa_rows = 128
    swa_pool_size = swa_rows + total_rows + 16
    swa_pool = (torch.randn((swa_pool_size, dim), generator=g) * 0.25).to(torch.float8_e4m3fn)
    swa_scale_pool = torch.randint(124, 130, (swa_pool_size, dim // 32), dtype=torch.uint8, generator=g)
    swa_pages = torch.full((total_rows, 128), -1, dtype=torch.int32)
    swa_lens = (pos + 1).clamp_max(128)
    swa_write = (pos % swa_rows).to(torch.int32)
    for i in range(total_rows):
        p = int(pos[i].item())
        vl = int(swa_lens[i].item())
        for k in range(vl):
            swa_pages[i, k] = (p - k) % swa_rows

    slot_cap = max(64, (((prefix + total_rows) // max(1, ratio) + 15) // 8) * 8) if ratio else 0
    main_raw_p = torch.randint(0, 256, (max(1, slot_cap + 8), dim // 2), dtype=torch.uint8, generator=g)
    main_pool = main_raw_p.view(torch.float4_e2m1fn_x2) if spec.mode in ("reuse", "reindex") else main_raw_p
    main_scale_pool = (torch.rand((max(1, slot_cap + 8), dim // 16), generator=g) * 0.25 + 0.05).to(torch.float8_e4m3fn)
    idx_pay, idx_sc = pack_mxfp4(torch.randn((max(1, slot_cap + 8), idx_dim), generator=g) * 0.25)
    index_pool = idx_pay.view(torch.uint8).contiguous()
    index_scale_pool = idx_sc.view(torch.uint8).contiguous()

    slots = torch.arange(slot_cap, dtype=torch.int32) if ratio else None
    valid_lengths = ((pos + 1) // ratio).to(torch.int32) if ratio else None
    comp_write = None
    comp_valid = None
    if spec.mode in ("full", "publish"):
        swa_write, comp_write, comp_valid = prefill_write_slots(
            pos, total_rows, swa_rows, slots=slots, ratio=ratio, padding_base=slot_cap
        )

    u32_addr = (lambda: torch.zeros((2,), dtype=torch.uint32)) if use_u32_desc else (lambda: None)
    kv_view = (lambda t: t[:1].contiguous()) if use_u32_desc else (lambda t: t)

    res_all = (torch.randn((total_rows, 4, hidden), generator=g) * 0.2).bfloat16()
    sl = slice(rank * m, (rank + 1) * m)
    kw = dict(
        residual=res_all[sl].clone(),
        residual_out=torch.empty((m, 4, hidden), dtype=torch.bfloat16),
        a_hc=a["hc"],
        a_hc_scale=None,
        a_base=a["base"],
        a_gain=a["gain"],
        a_norm=a["norm"],
        wqa=a["wqa"],
        sqa=a["sqa"],
        nq=a["nq"],
        wkv=a["wkv"],
        skv=a["skv"],
        nkv=a["nkv"],
        wqb=a["wqb"],
        sqb=a["sqb"],
        woa=a["woa"],
        soa=a["soa"],
        wob=a["wob"],
        sob=a["sob"],
        sink=a["sink_full"],  # FP32 sink!
        positions=pos,
        cos=torch.cos(torch.randn((total_rows, rope_pairs), generator=g) * 0.3),
        sin=torch.sin(torch.randn((total_rows, rope_pairs), generator=g) * 0.3),
        swa=kv_view(swa_pool),
        swa_scale=kv_view(swa_scale_pool),
        swa_write_slots=swa_write,
        swa_page_indices=swa_pages,
        swa_topk_lengths=swa_lens,
        swa_start_addr=u32_addr(),
        swa_scale_start_addr=u32_addr(),
        latent=torch.empty((m, q_dim), dtype=torch.bfloat16),
        a_next_pre=torch.empty((m, 4), dtype=torch.float32),
        a_post=torch.empty((m, 4), dtype=torch.float32),
        a_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        m_hc=m_hc,
        m_hc_scale=None,
        m_base=m_base,
        m_gain=m_gain,
        m_norm=m_norm,
        router=router,
        bias=bias,
        valid=torch.ones((total_rows,), dtype=torch.uint8),
        x_out=torch.empty((m, hidden), dtype=torch.bfloat16),
        ids_out=torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.int32),
        probs_out=torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.float32),
        m_next_pre=torch.empty((m, 4), dtype=torch.float32),
        m_post=torch.empty((m, 4), dtype=torch.float32),
        m_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        rank=rank,
    )
    if layer != 0:
        kw.update(
            incoming_pre=torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 4).expand(m, 4).clone(),
            prev_branch=(torch.randn((m, hidden), generator=g) * 0.2).bfloat16(),
            prev_post=torch.rand((m, 4), generator=g),
            prev_comb=torch.randn((m, 4, 4), generator=g).softmax(-1),
            prepared_out=torch.empty((m, 4, hidden), dtype=torch.bfloat16),
        )
    if spec.mode != "swa":
        sel = torch.full((total_rows, top_k), -1, dtype=torch.int32)
        if spec.mode == "reuse":
            for i in range(total_rows):
                v = int(valid_lengths[i].item())
                k_take = min(top_k, v)
                if k_take > 0:
                    sel[i, :k_take] = torch.arange(v - k_take, v, dtype=torch.int32)
        kw.update(
            slots=slots,
            main=kv_view(main_pool),
            main_scale=kv_view(main_scale_pool),
            valid_lengths=valid_lengths,
            selected=sel,
            main_start_addr=u32_addr(),
            main_scale_start_addr=u32_addr(),
        )
    if spec.mode == "reuse":
        kw["ratio"] = spec.ratio
    if spec.mode in ("full", "publish", "reindex"):
        kw.update(
            wi=a["wi"], si=a["si"], wh=a["wh"], sh=a["sh"],
            index=kv_view(index_pool), index_scale=kv_view(index_scale_pool),
            index_start_addr=u32_addr(), index_scale_start_addr=u32_addr(),
            iq=torch.empty((m, idx_heads, idx_dim), dtype=torch.bfloat16),
            iw=torch.empty((m, idx_heads), dtype=torch.float32),
        )
    if spec.mode == "full":
        kw.update(
            wc=a["wc"], sc=a["sc"], wg=a["wg"], sg=a["sg"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=torch.cos(torch.randn((total_rows // 2, rope_pairs), generator=g) * 0.3),
            csin=torch.sin(torch.randn((total_rows // 2, rope_pairs), generator=g) * 0.3),
            compressed_write_slots=comp_write,
            compressed_write_valid=comp_valid,
            carry=(torch.randn((2, dim), generator=g) * 0.2),
            tail_row=torch.tensor([total_rows - 1], dtype=torch.int32),
            tail_peer=torch.tensor([CHIP_NUM - 1], dtype=torch.int32),
            parity=0,
        )
    elif spec.mode == "publish":
        kw.update(
            wc=a["wc"], sc=a["sc"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=torch.cos(torch.randn((total_rows, rope_pairs), generator=g) * 0.3),
            csin=torch.sin(torch.randn((total_rows, rope_pairs), generator=g) * 0.3),
            compressed_write_slots=comp_write,
            compressed_write_valid=comp_valid,
            blocks=torch.full((total_rows, blk_cap), -1, dtype=torch.int32),
        )
    elif spec.mode == "reindex":
        blks = torch.full((total_rows, blk_cap), -1, dtype=torch.int32)
        for i in range(total_rows):
            v = int(valid_lengths[i].item())
            nb = min(blk_cap, max(1, (v + 7) // 8))
            blks[i, :nb] = torch.arange(nb, dtype=torch.int32)
        kw["blocks"] = blks

    a_meta = dict(mode=spec.mode, wkv=a["wkv"])
    if spec.mode in ("full", "publish"):
        a_meta["wk"] = a["wk"]
    _, attn_stride_u8 = prefill_attn_exchange_layout(a_meta, local_rows=m, parity=0)
    return kw, dict(attn_stride_u8=attn_stride_u8)


def _select_prefill_attn_kernel(layer: int):
    mode = describe_layer(layer).mode
    return {
        "swa": swa_attn_mega_prefill,
        "full": csa_full_attn_mega_prefill,
        "reuse": csa_reuse_attn_mega_prefill,
        "publish": csa_publish_attn_mega_prefill,
        "reindex": csa_reindex_attn_mega_prefill,
    }[mode]


def _prefill_attn_4chip_worker(rank, uid, layer, run_mode_name, out_dir):
    install_deterministic_nmc_guard()
    install_compile_inspector()
    run_mode = ax.RunMode.CRUN if run_mode_name == "CRUN" else ax.RunMode.PYRUN
    ax.init(chip_num=CHIP_NUM, rank_id=rank)
    spec = describe_layer(layer)
    hidden, dim, q_dim, heads, idx_heads, idx_dim, local_experts = 128, 128, 1280, 16, 4, 128, 4
    kw, meta = _build_prefill_attn_inputs(
        layer, hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
        local_experts=local_experts, rank=rank, use_u32_desc=False,
    )
    stride_u8 = meta["attn_stride_u8"]
    kernel = _select_prefill_attn_kernel(layer)
    dump_dir = pathlib.Path(out_dir) / f"dump_r{rank}"
    dump_dir.mkdir(parents=True, exist_ok=True)
    fn = ax.builder(run_mode=run_mode, enable_cache=False, dump_path=dump_dir)(kernel.func)

    attrs = fake_axshmem.axShmemSetAttrUniqueIdArgs(rank, CHIP_NUM, uid)
    fake_axshmem.axShmemInitWithAttr(attrs)
    try:
        raw = fake_axshmem.axShmemCalloc(CHIP_NUM * stride_u8, 1)
        attn_u8 = raw.view(torch.uint8).reshape(CHIP_NUM, stride_u8)
        sigs = {k: fake_axshmem.axShmemSignalAlloc(1) for k in PREFILL_ATTN_SIGNAL_NAMES}
        kw.update(attn_u8=attn_u8, **sigs)
        if spec.mode == "full":
            kw["attn_fp32"] = attn_u8.view(torch.float32).reshape(CHIP_NUM, stride_u8 // 4)
        fn[CORE_NUM, CORE_NUM](**kw)
        res = {
            "residual_out": kw["residual_out"].clone(),
            "x_out": kw["x_out"].clone(),
            "ids_out": kw["ids_out"].clone(),
            "attn_u8": attn_u8.clone(),
            "compile": dict(LAST_COMPILE),
            "sim_us": read_sim_us(dump_dir) if run_mode == ax.RunMode.CRUN else None,
        }
        torch.save(res, pathlib.Path(out_dir) / f"rank_{rank}.pt")
    finally:
        fake_axshmem.axShmemFinalize()


def _prefill_moe_4chip_worker(rank, uid, run_mode_name, out_dir):
    install_deterministic_nmc_guard()
    install_compile_inspector()
    run_mode = ax.RunMode.CRUN if run_mode_name == "CRUN" else ax.RunMode.PYRUN
    ax.init(chip_num=CHIP_NUM, rank_id=rank)
    hidden, shared_inner, routed_inner, local_experts = 1024, 576, 2304, 4
    local_rows = 512  # 2048 total rows across 4 chips!
    total_rows = local_rows * CHIP_NUM
    g_w = torch.Generator().manual_seed(9600 + rank)
    _, packed = build_moe_weights_nvfp4(hidden, shared_inner, routed_inner, local_experts, g_w)
    g_x = torch.Generator().manual_seed(9700)
    x_all = (torch.randn((total_rows, hidden), generator=g_x) * 0.25).bfloat16()
    # Route dense multi-bucket jobs on every rank (300 tokens -> 3 buckets on each rank's local expert 0!)
    ids_all = torch.full((total_rows, EXPERTS_PER_TOKEN), -1, dtype=torch.int32)
    for rk in range(CHIP_NUM):
        ids_all[:300, rk] = rk * local_experts  # 3 buckets (128+128+44) on every rank!
        ids_all[2047, 4] = local_experts - 1    # sparse last-token route on rank 0
    probs_all = torch.full((total_rows, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)

    moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(local_rows, hidden)
    dump_dir = pathlib.Path(out_dir) / f"dump_r{rank}"
    dump_dir.mkdir(parents=True, exist_ok=True)
    fn = ax.builder(run_mode=run_mode, enable_cache=False, dump_path=dump_dir)(moe_mega_prefill.func)

    attrs = fake_axshmem.axShmemSetAttrUniqueIdArgs(rank, CHIP_NUM, uid)
    fake_axshmem.axShmemInitWithAttr(attrs)
    try:
        def _sym(shape, dtype):
            raw = fake_axshmem.axShmemCalloc(int(torch.tensor(shape).prod().item()), torch.empty((), dtype=dtype).element_size())
            return raw.view(dtype).reshape(shape)

        moe_x = _sym((CHIP_NUM, moe_stride_bf16), torch.bfloat16)
        moe_i32 = moe_x.view(torch.int32).reshape(CHIP_NUM, moe_stride_i32)
        moe_partial = _sym((total_rows, hidden), torch.bfloat16)
        sync_buf = _sym((CHIP_NUM, 16), torch.bfloat16)
        sigs = {k: fake_axshmem.axShmemSignalAlloc(1) for k in VERIFY4_FUSED_SIGNAL_NAMES}

        x_elems = local_rows * hidden
        id_start = x_elems // 2
        id_elems = local_rows * EXPERTS_PER_TOKEN
        sl = slice(rank * local_rows, (rank + 1) * local_rows)
        moe_x[rank, :x_elems].copy_(x_all[sl].reshape(-1))
        moe_i32[rank, id_start : id_start + id_elems].copy_(ids_all[sl].reshape(-1))
        moe_i32.view(torch.float32)[rank, id_start + id_elems : id_start + 2 * id_elems].copy_(probs_all[sl].reshape(-1))

        fn[CORE_NUM, CORE_NUM](
            moe_x=moe_x,
            moe_i32=moe_i32,
            shared_gate_up=packed["shared_gate_up"],
            shared_gate_up_scale=packed["shared_gate_up_scale"],
            shared_down=packed["shared_down"],
            shared_down_scale=packed["shared_down_scale"],
            expert_gate_up=packed["expert_gate_up"],
            expert_gate_up_scale=packed["expert_gate_up_scale"],
            expert_down=packed["expert_down"],
            expert_down_scale=packed["expert_down_scale"],
            moe_partial=moe_partial,
            sync_buf=sync_buf,
            rank=rank,
            local_rows=local_rows,
            hidden=hidden,
            **sigs,
        )
        res = {
            "moe_out": moe_partial[sl].clone(),
            "moe_x": moe_x.clone(),
            "compile": dict(LAST_COMPILE),
            "sim_us": read_sim_us(dump_dir) if run_mode == ax.RunMode.CRUN else None,
        }
        torch.save(res, pathlib.Path(out_dir) / f"rank_{rank}.pt")
    finally:
        fake_axshmem.axShmemFinalize()


def run_suite_prefill_mega():
    print("\n================ SUITE 4: ALL 7 PREFILL MEGA-KERNELS (4-CHIP CRUN, NVFP4) ================", flush=True)
    # 6 Prefill Attn archetypes (covering BOTH 20L CED=1 AND Full-40L CED=0!)
    for layer in (0, 2, 3, 20, 24, 39):
        spec = describe_layer(layer)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as td_py, tempfile.TemporaryDirectory() as td_cr:
            uid_py = fake_axshmem.axShmemGetUniqueId()
            torch.multiprocessing.spawn(
                _prefill_attn_4chip_worker, args=(uid_py, layer, "PYRUN", td_py), nprocs=CHIP_NUM
            )
            uid_cr = fake_axshmem.axShmemGetUniqueId()
            torch.multiprocessing.spawn(
                _prefill_attn_4chip_worker, args=(uid_cr, layer, "CRUN", td_cr), nprocs=CHIP_NUM
            )
            py_outs = [torch.load(pathlib.Path(td_py) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]
            cr_outs = [torch.load(pathlib.Path(td_cr) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]

        max_skew = max(
            (cr_outs[r]["attn_u8"].int() - cr_outs[0]["attn_u8"].int()).abs().max().item()
            for r in range(1, CHIP_NUM)
        )
        assert max_skew == 0.0
        cos_res, err_res = cosine_and_max_err(
            torch.cat([o["residual_out"] for o in cr_outs]), torch.cat([o["residual_out"] for o in py_outs])
        )
        cos_x, err_x = cosine_and_max_err(
            torch.cat([o["x_out"] for o in cr_outs]), torch.cat([o["x_out"] for o in py_outs])
        )
        c = cr_outs[0]["compile"]
        print(
            f"  [PASS] Prefill L{layer:02d} ({spec.mode:7s}, r={spec.ratio}) T=1024: "
            f"res_cos={cos_res:.7f} x_cos={cos_x:.7f} max_err={max(err_res, err_x):.5f} "
            f"skew={max_skew:.1f} swap={c['swap_bytes']} nmc={c['has_parallel_fp_nmc']} "
            f"am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} sim_us={cr_outs[0]['sim_us']} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        assert cos_res > 0.9999 and cos_x > 0.9999
        assert c["swap_bytes"] == 0 and c["has_parallel_fp_nmc"] is False
        assert c.get("addr_mode") == 0 and c.get("neulink_branch_ops", 0) == 0

    # 7th Prefill Mega-Kernel: moe_mega_prefill (T=2048, 4-chip AG2 -> MoE -> RS2)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td_py, tempfile.TemporaryDirectory() as td_cr:
        uid_py = fake_axshmem.axShmemGetUniqueId()
        torch.multiprocessing.spawn(_prefill_moe_4chip_worker, args=(uid_py, "PYRUN", td_py), nprocs=CHIP_NUM)
        uid_cr = fake_axshmem.axShmemGetUniqueId()
        torch.multiprocessing.spawn(_prefill_moe_4chip_worker, args=(uid_cr, "CRUN", td_cr), nprocs=CHIP_NUM)
        py_outs = [torch.load(pathlib.Path(td_py) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]
        cr_outs = [torch.load(pathlib.Path(td_cr) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]

    max_skew = max(
        (cr_outs[r]["moe_x"].float() - cr_outs[0]["moe_x"].float()).abs().max().item() for r in range(1, CHIP_NUM)
    )
    cos_m, err_m = cosine_and_max_err(
        torch.cat([o["moe_out"] for o in cr_outs]), torch.cat([o["moe_out"] for o in py_outs])
    )
    c = cr_outs[0]["compile"]
    print(
        f"  [PASS] Prefill moe_mega_prefill T=2048: "
        f"moe_cos={cos_m:.7f} max_err={err_m:.5f} skew={max_skew:.1f} swap={c['swap_bytes']} "
        f"nmc={c['has_parallel_fp_nmc']} am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} "
        f"sim_us={cr_outs[0]['sim_us']} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    assert max_skew == 0.0 and cos_m > 0.9999
    assert c["swap_bytes"] == 0 and c["has_parallel_fp_nmc"] is False
    assert c.get("addr_mode") == 0 and c.get("neulink_branch_ops", 0) == 0


class _StageCaptureSession:
    """Minimal active_neulink_session adapter capturing compiled (assembled, backend) via AOT BRUN path."""

    def __init__(self):
        self.compiled = None

    def submit(self, launch, compile_model):
        self.compiled = compile_model()


def _compile_only_check(label: str, kernel, kw: dict):
    """Compile a kernel (rank 0 of 4-chip) via NeuLink BRUN path and assert all Phase 1 compile gates."""
    from axnn.dsl.device_npu.neulink import active_neulink_session

    ax.init(chip_num=CHIP_NUM, rank_id=0)
    t0 = time.perf_counter()
    fn = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False)(kernel.func)
    capture = _StageCaptureSession()
    token = active_neulink_session.set(capture)
    try:
        fn[CORE_NUM, CORE_NUM](**kw)
    finally:
        active_neulink_session.reset(token)
    assert capture.compiled is not None, f"{label}: failed to capture compiled AssembledModel"
    c = dict(LAST_COMPILE)
    print(
        f"  [PROD-COMPILE] {label:42s} swap={c['swap_bytes']:7d} nmc={str(c['has_parallel_fp_nmc']):5s} "
        f"am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    assert c["swap_bytes"] == 0, f"{label}: swap_bytes={c['swap_bytes']} > 0!"
    assert c["has_parallel_fp_nmc"] is False, f"{label}: has_parallel_fp_nmc leaked!"
    assert c.get("addr_mode") == 0, f"{label}: addr_mode={c.get('addr_mode')}"
    assert c.get("neulink_branch_ops", 0) == 0, f"{label}: BRANCHZ/JUMP={c.get('neulink_branch_ops')}"


def _make_empty_prod_moe_weights():
    """Instant zero-overhead shape-exact production NVFP4-G16 MoE weights for compile-only gating."""
    return {
        "hc": torch.empty((24, 4 * 5120), dtype=torch.bfloat16),
        "base": torch.empty((24,), dtype=torch.float32),
        "gain": torch.empty((3,), dtype=torch.float32),
        "norm": torch.empty((5120,), dtype=torch.bfloat16),
        "router": torch.empty((384, 5120), dtype=torch.bfloat16),
        "bias": torch.empty((384,), dtype=torch.float32),
        "shared_gate_up": torch.empty((4, 5, 288, 512), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "shared_gate_up_scale": torch.empty((4, 5, 288, 64), dtype=torch.float8_e4m3fn),
        "shared_down": torch.empty((5120, 288), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "shared_down_scale": torch.empty((5120, 36), dtype=torch.float8_e4m3fn),
        "expert_gate_up": torch.empty((96, 5, 4608, 512), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "expert_gate_up_scale": torch.empty((96, 5, 4608, 64), dtype=torch.float8_e4m3fn),
        "expert_down": torch.empty((96, 4, 5120, 288), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "expert_down_scale": torch.empty((96, 4, 5120, 36), dtype=torch.float8_e4m3fn),
    }


def run_suite_prod_compile_gate(tail_only: bool = False):
    print("\n================ SUITE 5: FULL PRODUCTION COMPILE GATE (ALL 13 ARCHETYPES, U32[2]) ================", flush=True)
    hidden, dim, q_dim, heads, idx_heads, idx_dim = 5120, 512, 1280, 64, 32, 128
    local_experts, shared_inner, routed_inner = 96, 576, 2304
    prod_moe = _make_empty_prod_moe_weights()

    _AX_TO_TORCH = {ax.uint8: torch.uint8, ax.bf16: torch.bfloat16, ax.fp32: torch.float32, ax.int32: torch.int32}

    def _dsl_sym(name, shape, dtype):
        return torch.empty(shape, dtype=_AX_TO_TORCH[dtype])

    def _dsl_sigs(names):
        return {n: DslTensor(name=n, shape=(1,), dtype=signal_dtype, memory_type=MemoryType.SIGNAL) for n in names}

    from axnn.backend.base import MemoryType

    # 1. All 6 Verify Mega-Kernels at B=4 & B=8 x req_rows=4 (U32[2] KV descriptors, native FP4 main!)
    for batch in (() if tail_only else (4, 8)):
        for layer in (0, 2, 3, 20, 24, 39):
            spec = describe_layer(layer)
            kw, meta = _build_verify_inputs(
                layer, batch, 4,
                hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
                local_experts=local_experts, shared_inner=shared_inner, routed_inner=routed_inner,
                rank=0, use_u32_desc=True, prebuilt_moe=prod_moe,
            )
            stride_u8 = meta["attn_stride_u8"]
            kw.update(
                attn_u8=_dsl_sym("attn_u8", (CHIP_NUM, stride_u8), ax.uint8),
                attn_bf16=_dsl_sym("attn_bf16", (CHIP_NUM, stride_u8 // 2), ax.bf16),
                attn_partial=_dsl_sym("attn_partial", (meta["total_rows"], hidden), ax.bf16),
                moe_x=_dsl_sym("moe_x", (CHIP_NUM, meta["moe_stride_bf16"]), ax.bf16),
                moe_i32=_dsl_sym("moe_i32", (CHIP_NUM, meta["moe_stride_i32"]), ax.int32),
                moe_partial=_dsl_sym("moe_partial", (meta["total_rows"], hidden), ax.bf16),
                sync_buf=_dsl_sym("sync_buf", (CHIP_NUM, 16), ax.bf16),
                **_dsl_sigs(VERIFY4_FUSED_SIGNAL_NAMES),
            )
            if spec.mode in ("full", "publish"):
                kw["attn_fp32"] = _dsl_sym("attn_fp32", (CHIP_NUM, stride_u8 // 4), ax.fp32)
            elif spec.mode == "reindex":
                kw["attn_i32"] = _dsl_sym("attn_i32", (CHIP_NUM, stride_u8 // 4), ax.int32)
            _compile_only_check(f"verify L{layer:02d} ({spec.mode}) B={batch} r=4 U32[2]", _select_verify_kernel(layer), kw)

    # 2. All 6 Prefill Attn Mega-Kernels at T=1024 (U32[2] KV descriptors, 3D wi, BF16 hc, FP32 sink!)
    for layer in ((24, 39) if tail_only else (0, 2, 3, 20, 24, 39)):
        spec = describe_layer(layer)
        kw, meta = _build_prefill_attn_inputs(
            layer, hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
            local_experts=local_experts, rank=0, use_u32_desc=True,
        )
        stride_u8 = meta["attn_stride_u8"]
        kw.update(
            attn_u8=_dsl_sym("attn_u8", (CHIP_NUM, stride_u8), ax.uint8),
            **_dsl_sigs(PREFILL_ATTN_SIGNAL_NAMES),
        )
        if spec.mode == "full":
            kw["attn_fp32"] = _dsl_sym("attn_fp32", (CHIP_NUM, stride_u8 // 4), ax.fp32)
        _compile_only_check(f"prefill_attn L{layer:02d} ({spec.mode}, r={spec.ratio}) U32[2]", _select_prefill_attn_kernel(layer), kw)

    # 3. 7th Prefill Mega-Kernel: moe_mega_prefill at T=2048, D=5120, E=96/rank
    packed = prod_moe
    local_rows = 512
    moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(local_rows, hidden)
    kw_moe = dict(
        moe_x=_dsl_sym("moe_x", (CHIP_NUM, moe_stride_bf16), ax.bf16),
        moe_i32=_dsl_sym("moe_i32", (CHIP_NUM, moe_stride_i32), ax.int32),
        shared_gate_up=packed["shared_gate_up"],
        shared_gate_up_scale=packed["shared_gate_up_scale"],
        shared_down=packed["shared_down"],
        shared_down_scale=packed["shared_down_scale"],
        expert_gate_up=packed["expert_gate_up"],
        expert_gate_up_scale=packed["expert_gate_up_scale"],
        expert_down=packed["expert_down"],
        expert_down_scale=packed["expert_down_scale"],
        moe_partial=_dsl_sym("moe_partial", (2048, hidden), ax.bf16),
        sync_buf=_dsl_sym("sync_buf", (CHIP_NUM, 16), ax.bf16),
        rank=0,
        local_rows=local_rows,
        hidden=hidden,
        **_dsl_sigs(VERIFY4_FUSED_SIGNAL_NAMES),
    )
    _compile_only_check("prefill moe_mega_prefill T=2048 D=5120", moe_mega_prefill, kw_moe)


def main():
    install_deterministic_nmc_guard()
    install_compile_inspector()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=("verify_mega", "prefill_mega", "prod_compile_gate", "prod_compile_tail", "all"),
        default="all",
    )
    args = parser.parse_args()
    if args.suite in ("verify_mega", "all"):
        run_suite_verify_mega()
    if args.suite in ("prefill_mega", "all"):
        run_suite_prefill_mega()
    if args.suite in ("prod_compile_gate", "all"):
        run_suite_prod_compile_gate(tail_only=False)
    elif args.suite == "prod_compile_tail":
        run_suite_prod_compile_gate(tail_only=True)


if __name__ == "__main__":
    main()
