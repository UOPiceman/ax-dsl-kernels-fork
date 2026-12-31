"""4-Chip CRUN (fake_axshmem) Numerical Parity Suite for ALL 6 Verify & ALL 7 Prefill NVFP4 Mega-Kernels.

Compares 4-chip fused CRUN (fake_axshmem) execution against exact decomposed single-chip PYRUN
(and pure PyTorch NVFP4-G16 reference for moe_mega_prefill), verifying:
  - Cosine similarity > 0.9999 across residual_out, moe_out / x_out, and m_next_pre.
  - Zero cross-rank skew (max_rank_skew == 0.0) on shared AG1/AG2 buffers.
  - Zero DDR OCM spill (swap_bytes == 0).
  - Deterministic FP NMC guard (has_parallel_fp_nmc is False).
  - Straight-line NeuLink (addr_mode == 0, neulink_branch_ops == 0).
"""

from __future__ import annotations

import argparse
import inspect
import pathlib
import tempfile
import time

import torch

import axnn.dsl as ax
from axnn.dsl import fake_axshmem
from ax_kernels.deepseek_v4_1_flash_c4.cache import cache_layout, verify_tp_cache_layout
from ax_kernels.deepseek_v4_1_flash_c4.exchange import (
    CHIP_NUM,
    CORE_NUM,
    PREFILL_ATTN_SIGNAL_NAMES,
    VERIFY4_FUSED_SIGNAL_NAMES,
    moe_exchange_stride_elems,
)
from ax_kernels.deepseek_v4_1_flash_c4.layer import describe_layer
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
    finish_residual,
    install_deterministic_nmc_guard,
    moe_mega_prefill,
)
from models.deepseek_v4_1_flash.kernels.mega_nvfp4.csa_full_nvfp4 import (
    csa_full_core_tp_verify,
    csa_full_finish_prefill,
    csa_full_prepare_prefill,
    csa_full_prepare_tp_verify,
)
from models.deepseek_v4_1_flash.kernels.mega_nvfp4.csa_publish_nvfp4 import (
    csa_publish_core_tp_verify,
    csa_publish_finish_prefill,
    csa_publish_prepare_prefill,
    csa_publish_prepare_tp_verify,
)
from models.deepseek_v4_1_flash.kernels.mega_nvfp4.csa_reindex_nvfp4 import (
    csa_reindex_core_tp_verify,
    csa_reindex_finish_prefill,
    csa_reindex_prepare_prefill,
    csa_reindex_prepare_tp_verify,
)
from models.deepseek_v4_1_flash.kernels.mega_nvfp4.csa_reuse_nvfp4 import (
    csa_reuse_core_tp_verify,
    csa_reuse_finish_prefill,
    csa_reuse_prepare_prefill,
    csa_reuse_prepare_tp_verify,
)
from models.deepseek_v4_1_flash.kernels.mega_nvfp4.moe_nvfp4 import (
    ffn_prepare_verify,
    moe_experts_verify,
)
from models.deepseek_v4_1_flash.kernels.mega_nvfp4.swa_nvfp4 import (
    swa_core_tp_verify,
    swa_finish_prefill,
    swa_prepare_prefill,
    swa_prepare_tp_verify,
)
from models.deepseek_v4_1_flash.tests.test_mega_nvfp4_4chip_crun import (
    _build_prefill_attn_inputs,
    _build_verify_inputs,
    _select_prefill_attn_kernel,
    _select_verify_kernel,
)
from models.deepseek_v4_1_flash.tests.test_mega_nvfp4_crun import (
    LAST_COMPILE,
    build_moe_weights_nvfp4,
    cosine_and_max_err,
    expert_reference_nvfp4,
    install_compile_inspector,
    read_sim_us,
)


def _pyrun(kernel):
    return ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)(kernel.func)

def _filter_kw(fn, kw):
    params = inspect.signature(fn.func).parameters
    return {k: v for k, v in kw.items() if k in params}


def _host_packet_field(row_u8: torch.Tensor, layout: dict, name: str, dtype: torch.dtype):
    off, shape, elem_size = layout[name]
    end = off + elem_size * int(torch.tensor(shape).prod().item())
    return row_u8[off:end].view(dtype).reshape(*shape)


def _run_verify_decomposed_pyrun(layer: int, batch: int, req_rows: int) -> dict[str, torch.Tensor]:
    """Exact 4-rank decomposed PYRUN reference (no fake_axshmem; Python AG1/RS1/AG2/RS2)."""
    ax.init(chip_num=1, rank_id=0)
    spec = describe_layer(layer)
    hidden, dim, q_dim, heads, idx_heads, idx_dim = 128, 128, 1280, 16, 4, 128
    local_experts, shared_inner, routed_inner = 4, 128, 256

    rank_kws = []
    meta = None
    for r in range(CHIP_NUM):
        kw, meta = _build_verify_inputs(
            layer, batch, req_rows,
            hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
            local_experts=local_experts, shared_inner=shared_inner, routed_inner=routed_inner,
            rank=r, use_u32_desc=False,
        )
        rank_kws.append(kw)

    m = meta["m"]
    total_rows = meta["total_rows"]
    attn_stride_u8 = meta["attn_stride_u8"]
    moe_stride_bf16 = meta["moe_stride_bf16"]
    moe_stride_i32 = meta["moe_stride_i32"]
    top_k = rank_kws[0].get("top_k", 0)
    blk_cap = rank_kws[0].get("block_cap", 0)
    layout, _ = verify_tp_cache_layout(
        m, dim, q_dim, idx_heads if spec.mode in ("full", "publish", "reindex") else 0,
        idx_dim if spec.mode in ("full", "publish", "reindex") else 0,
        top_k, blk_cap, spec.mode,
    )

    attn_u8 = torch.zeros((CHIP_NUM, attn_stride_u8), dtype=torch.uint8)
    attn_bf16 = attn_u8.view(torch.bfloat16).reshape(CHIP_NUM, attn_stride_u8 // 2)
    attn_fp32 = attn_u8.view(torch.float32).reshape(CHIP_NUM, attn_stride_u8 // 4)
    attn_i32 = attn_u8.view(torch.int32).reshape(CHIP_NUM, attn_stride_u8 // 4)

    # Stage 1: Prepare on all 4 ranks -> exact AG1 in attn_u8
    prep_fn = _pyrun({
        "swa": swa_prepare_tp_verify,
        "full": csa_full_prepare_tp_verify,
        "reuse": csa_reuse_prepare_tp_verify,
        "publish": csa_publish_prepare_tp_verify,
        "reindex": csa_reindex_prepare_tp_verify,
    }[spec.mode])
    for r in range(CHIP_NUM):
        kw = rank_kws[r]
        row = attn_u8[r]
        p_kw = dict(
            residual=kw["residual"],
            incoming_pre=kw.get("incoming_pre"),
            prev_branch=kw.get("prev_branch"),
            prev_post=kw.get("prev_post"),
            prev_comb=kw.get("prev_comb"),
            residual_out=kw.get("prepared_out") if layer != 0 else kw["residual"],
            hc=kw["a_hc"], hc_scale=None, base=kw["a_base"], gain=kw["a_gain"], norm=kw["a_norm"],
            wqa=kw["wqa"], sqa=kw["sqa"], nq=kw["nq"], wkv=kw["wkv"], skv=kw["skv"], nkv=kw["nkv"],
            cos=kw["cos"], sin=kw["sin"],
            q_latent=_host_packet_field(row, layout, "q_latent", torch.bfloat16),
            next_pre=kw["a_next_pre"], post=kw["a_post"], comb=kw["a_comb"],
            sw=_host_packet_field(row, layout, "sw", torch.float8_e4m3fn),
            ss=_host_packet_field(row, layout, "ss", torch.uint8),
            rank=r,
        )
        if spec.mode == "swa":
            p_kw["req_rows"] = req_rows
            if layer == 0:
                p_kw["residual_out"] = None
        elif spec.mode == "full":
            p_kw.update(
                wc=kw["wc"], sc=kw["sc"], wg=kw["wg"], sg=kw["sg"], wi=kw["wi"], si=kw["si"],
                wh=kw["wh"], sh=kw["sh"], positions=kw["positions"], slots=kw["slots"],
                index=kw["index"], index_scale=kw["index_scale"], valid_lengths=kw["valid_lengths"],
                iq_p=_host_packet_field(row, layout, "iq_p", torch.uint8),
                iq_s=_host_packet_field(row, layout, "iq_s", torch.uint8),
                iw_out=_host_packet_field(row, layout, "iw", torch.float32),
                hist_scores=_host_packet_field(row, layout, "hist_scores", torch.float32),
                hist_ids=_host_packet_field(row, layout, "hist_ids", torch.int32),
                raw=_host_packet_field(row, layout, "raw", torch.float32),
                index_start_addr=None, index_scale_start_addr=None,
            )
        elif spec.mode == "publish":
            p_kw.update(
                wc=kw["wc"], sc=kw["sc"], nc=kw["nc"], wk=kw["wk"], sk=kw["sk"], nk=kw["nk"],
                wi=kw["wi"], si=kw["si"], wh=kw["wh"], sh=kw["sh"], positions=kw["positions"],
                ccos=kw["ccos"], csin=kw["csin"], slots=kw["slots"],
                index=kw["index"], index_scale=kw["index_scale"], valid_lengths=kw["valid_lengths"],
                mp=_host_packet_field(row, layout, "mp", torch.uint8),
                ms=_host_packet_field(row, layout, "ms", torch.float8_e4m3fn),
                kp=_host_packet_field(row, layout, "kp", torch.uint8),
                ks=_host_packet_field(row, layout, "ks", torch.uint8),
                iq_p=_host_packet_field(row, layout, "iq_p", torch.uint8),
                iq_s=_host_packet_field(row, layout, "iq_s", torch.uint8),
                iw_out=_host_packet_field(row, layout, "iw", torch.float32),
                hist_scores=_host_packet_field(row, layout, "hist_scores", torch.float32),
                hist_ids=_host_packet_field(row, layout, "hist_ids", torch.int32),
                hist_blk_scores=_host_packet_field(row, layout, "hist_blk_scores", torch.float32),
                hist_blk_ids=_host_packet_field(row, layout, "hist_blk_ids", torch.int32),
                hist_blk_tail=_host_packet_field(row, layout, "hist_blk_tail", torch.float32),
                index_start_addr=None, index_scale_start_addr=None,
            )
        elif spec.mode == "reindex":
            p_kw.update(
                wi=kw["wi"], si=kw["si"], wh=kw["wh"], sh=kw["sh"], positions=kw["positions"],
                slots=kw["slots"], index=kw["index"], index_scale=kw["index_scale"],
                valid_lengths=kw["valid_lengths"], blocks=kw["blocks"], block_counts=kw["block_counts"],
                selected=kw["selected"],
                selected_slots=kw["selected_slots"],
                packet_selected=_host_packet_field(row, layout, "selected_slots", torch.int32),
                index_start_addr=None, index_scale_start_addr=None, req_rows=req_rows,
            )
        elif spec.mode == "reuse":
            p_kw["req_rows"] = req_rows
        prep_fn[CORE_NUM](**_filter_kw(prep_fn, p_kw))

    # Stage 2: Core TP4 on all 4 ranks -> exact RS1 sum in attn_sum
    core_fn = _pyrun({
        "swa": swa_core_tp_verify,
        "full": csa_full_core_tp_verify,
        "reuse": csa_reuse_core_tp_verify,
        "publish": csa_publish_core_tp_verify,
        "reindex": csa_reindex_core_tp_verify,
    }[spec.mode])
    attn_sum = torch.zeros((total_rows, hidden), dtype=torch.float32)
    for r in range(CHIP_NUM):
        kw = rank_kws[r]
        part = torch.empty((total_rows, hidden), dtype=torch.bfloat16)
        c_kw = dict(
            wqb=kw["wqb"], sqb=kw["sqb"], woa=kw["woa"], soa=kw["soa"], wob=kw["wob"], sob=kw["sob"],
            sink=kw["sink"], positions=kw["positions"], cos=kw["cos"], sin=kw["sin"],
            swa=kw["swa"], swa_scale=kw["swa_scale"],
            swa_page_indices=kw["swa_page_indices"], swa_topk_lengths=kw["swa_topk_lengths"],
            swa_out_cache_loc=kw["swa_out_cache_loc"],
            cache_u8=attn_u8, cache_fp8=attn_u8.view(torch.float8_e4m3fn), cache_bf16=attn_bf16,
            attn_partial=part, rank=r, swa_start_addr=None, swa_scale_start_addr=None,
        )
        if spec.mode in ("swa", "reuse", "reindex"):
            c_kw["req_rows"] = req_rows
        if spec.mode != "swa":
            c_kw.update(
                slots=kw["slots"], main=kw["main"], main_scale=kw["main_scale"],
                valid_lengths=kw["valid_lengths"], extra_topk_lengths=kw["extra_topk_lengths"],
                selected=kw["selected"], selected_slots=kw["selected_slots"],
                main_start_addr=None, main_scale_start_addr=None,
            )
        if spec.mode == "full":
            c_kw.update(
                nc=kw["nc"], wk=kw["wk"], sk=kw["sk"], nk=kw["nk"], ccos=kw["ccos"], csin=kw["csin"],
                index=kw["index"], index_scale=kw["index_scale"], carry=kw["carry"],
                verify_carry=kw["verify_carry"], pair_indices=kw["pair_indices"],
                cache_i32=attn_i32, cache_fp32=attn_fp32,
            )
        elif spec.mode == "publish":
            c_kw.update(
                index=kw["index"], index_scale=kw["index_scale"], blocks=kw["blocks"],
                cache_i32=attn_i32, cache_fp32=attn_fp32,
            )
        elif spec.mode == "reindex":
            c_kw["cache_i32"] = attn_i32
        elif spec.mode == "reuse":
            c_kw["ratio"] = spec.ratio
        core_fn[CORE_NUM](**_filter_kw(core_fn, c_kw))
        attn_sum += part.float()
    attn_rs = attn_sum.bfloat16()

    # Stage 3: FFN prepare -> exact AG2 in moe_x / moe_i32
    ffn_fn = _pyrun(ffn_prepare_verify)
    moe_x = torch.zeros((CHIP_NUM, moe_stride_bf16), dtype=torch.bfloat16)
    moe_i32 = moe_x.view(torch.int32).reshape(CHIP_NUM, moe_stride_i32)
    x_elems = m * hidden
    id_start = x_elems // 2
    id_elems = m * EXPERTS_PER_TOKEN
    for r in range(CHIP_NUM):
        kw = rank_kws[r]
        prep_in = kw["residual"] if layer == 0 else kw["prepared_out"]
        ffn_fn[CORE_NUM](
            residual=prep_in, residual_out=kw["residual_out"],
            attn_out=attn_rs[r * m : (r + 1) * m],
            attn_pre=kw["a_next_pre"], attn_post=kw["a_post"], attn_comb=kw["a_comb"],
            hc=kw["m_hc"], hc_scale=None, base=kw["m_base"], gain=kw["m_gain"], norm=kw["m_norm"],
            router=kw["router"], bias=kw["bias"], valid=kw["valid"],
            x_out=moe_x[r, :x_elems].reshape(m, hidden),
            ids_out=moe_i32[r, id_start : id_start + id_elems].reshape(m, EXPERTS_PER_TOKEN),
            probs_out=moe_i32.view(torch.float32)[r, id_start + id_elems : id_start + 2 * id_elems].reshape(m, EXPERTS_PER_TOKEN),
            next_pre=kw["m_next_pre"], post=kw["m_post"], comb=kw["m_comb"], rank=r,
        )

    # Stage 4: Pure PyTorch NVFP4-G16 MoE expert reference -> exact RS2 sum
    x_cat = torch.cat([moe_x[r, :x_elems].reshape(m, hidden) for r in range(CHIP_NUM)], dim=0)
    ids_cat = torch.cat([moe_i32[r, id_start : id_start + id_elems].reshape(m, EXPERTS_PER_TOKEN) for r in range(CHIP_NUM)], dim=0)
    probs_cat = torch.cat([
        moe_i32.view(torch.float32)[r, id_start + id_elems : id_start + 2 * id_elems].reshape(m, EXPERTS_PER_TOKEN)
        for r in range(CHIP_NUM)
    ], dim=0)
    moe_sum = torch.zeros((total_rows, hidden), dtype=torch.float32)
    for r in range(CHIP_NUM):
        raw_w, _ = build_moe_weights_nvfp4(
            hidden, shared_inner, routed_inner, local_experts, torch.Generator().manual_seed(8500 + layer * 13 + r)
        )
        moe_sum += expert_reference_nvfp4(raw_w, r, x_cat, ids_cat, probs_cat).float()
    moe_rs = moe_sum.bfloat16()

    if layer == 39:
        fin_fn = _pyrun(finish_residual)
        for r in range(CHIP_NUM):
            kw = rank_kws[r]
            fin_fn[CORE_NUM](
                branch=moe_rs[r * m : (r + 1) * m], residual=kw["residual_out"],
                post=kw["m_post"], comb=kw["m_comb"], result=kw["prepared_out"],
            )

    res_cat = torch.cat([kw["prepared_out"] if layer == 39 else kw["residual_out"] for kw in rank_kws], dim=0)
    pre_cat = torch.cat([kw["m_next_pre"] for kw in rank_kws], dim=0)
    return {"residual_out": res_cat, "moe_out": moe_rs, "m_next_pre": pre_cat}


def _verify_crun_worker(rank, uid, layer, batch, req_rows, out_dir):
    install_deterministic_nmc_guard()
    install_compile_inspector()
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
    m, total_rows = meta["m"], meta["total_rows"]
    attn_stride_u8 = meta["attn_stride_u8"]
    moe_stride_bf16, moe_stride_i32 = meta["moe_stride_bf16"], meta["moe_stride_i32"]

    kernel = _select_verify_kernel(layer)
    dump_dir = pathlib.Path(out_dir) / "crun_shared"
    dump_dir.mkdir(parents=True, exist_ok=True)
    fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=dump_dir)(kernel.func)

    attrs = fake_axshmem.axShmemSetAttrUniqueIdArgs(rank, CHIP_NUM, uid)
    fake_axshmem.axShmemInitWithAttr(attrs)
    torch.set_num_threads(1)
    try:
        def _sym(shape, dtype):
            raw = fake_axshmem.axShmemCalloc(int(torch.Size(shape).numel()), torch.empty((), dtype=dtype).element_size())
            t = raw.view(dtype).reshape(shape)
            t.zero_()
            return t

        attn_u8 = _sym((CHIP_NUM, attn_stride_u8), torch.uint8)
        attn_bf16 = _sym((CHIP_NUM, attn_stride_u8 // 2), torch.bfloat16)
        attn_fp32 = _sym((CHIP_NUM, attn_stride_u8 // 4), torch.float32) if spec.mode in ("full", "publish") else None
        attn_i32 = _sym((CHIP_NUM, attn_stride_u8 // 4), torch.int32) if spec.mode == "reindex" else None
        attn_partial = _sym((total_rows, hidden), torch.bfloat16)
        moe_x = _sym((CHIP_NUM, moe_stride_bf16), torch.bfloat16)
        moe_i32 = _sym((CHIP_NUM, moe_stride_i32), torch.int32)
        moe_partial = _sym((total_rows, hidden), torch.bfloat16)
        sync_buf = _sym((CHIP_NUM, 16), torch.bfloat16)
        sigs = {k: fake_axshmem.axShmemSignalAlloc(1) for k in VERIFY4_FUSED_SIGNAL_NAMES}

        kw.update(
            attn_u8=attn_u8, attn_bf16=attn_bf16, attn_partial=attn_partial,
            moe_x=moe_x, moe_i32=moe_i32, moe_partial=moe_partial, sync_buf=sync_buf, **sigs,
        )
        if spec.mode in ("full", "publish"):
            kw["attn_fp32"] = attn_fp32
        elif spec.mode == "reindex":
            kw["attn_i32"] = attn_i32

        fn[CORE_NUM, CORE_NUM](**kw)
        torch.save({
            "residual_out": (kw["prepared_out"] if layer == 39 else kw["residual_out"]).clone(),
            "moe_out": moe_partial[rank * m : (rank + 1) * m].clone(),
            "m_next_pre": kw["m_next_pre"].clone(),
            "attn_u8": attn_u8.clone(),
            "moe_x": moe_x.clone(),
            "compile": dict(LAST_COMPILE),
            "sim_us": read_sim_us(dump_dir),
        }, pathlib.Path(out_dir) / f"rank_{rank}.pt")
    finally:
        fake_axshmem.axShmemFinalize()


def run_verify_parity(tail_only: bool = False):
    print("\n================ SUITE 3: ALL 6 VERIFY MEGA-KERNELS (4-CHIP CRUN vs PYRUN) ================", flush=True)
    # All 6 archetypes at B=4 & B=8 (fast_req_mb=True, native FP4 main on reuse/reindex!) + B=2 general loop
    cases = (
        [(24, 4, 4), (39, 4, 4), (3, 8, 4), (20, 8, 4), (24, 8, 4), (39, 8, 4)]
        if tail_only
        else [
            (0, 2, 4), (2, 2, 4), (3, 2, 4),
            (0, 4, 4), (2, 4, 4), (3, 4, 4), (20, 4, 4), (24, 4, 4), (39, 4, 4),
            (3, 8, 4), (20, 8, 4), (24, 8, 4), (39, 8, 4),
        ]
    )
    for layer, batch, req_rows in cases:
        mode = describe_layer(layer).mode
        t0 = time.perf_counter()
        ref = _run_verify_decomposed_pyrun(layer, batch, req_rows)
        with tempfile.TemporaryDirectory() as td_cr:
            uid_cr = fake_axshmem.axShmemGetUniqueId()
            torch.multiprocessing.spawn(
                _verify_crun_worker, args=(uid_cr, layer, batch, req_rows, td_cr), nprocs=CHIP_NUM
            )
            cr_outs = [torch.load(pathlib.Path(td_cr) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]

        max_skew = max(
            max(
                (cr_outs[r]["attn_u8"].int() - cr_outs[0]["attn_u8"].int()).abs().max().item(),
                (cr_outs[r]["moe_x"].float() - cr_outs[0]["moe_x"].float()).abs().max().item(),
            )
            for r in range(1, CHIP_NUM)
        )
        cr_res = torch.cat([o["residual_out"] for o in cr_outs], dim=0)
        cr_moe = torch.cat([o["moe_out"] for o in cr_outs], dim=0)
        cos_res, err_res = cosine_and_max_err(cr_res, ref["residual_out"])
        cos_moe, err_moe = cosine_and_max_err(cr_moe, ref["moe_out"])
        c = cr_outs[0]["compile"]
        print(
            f"  [PASS] Verify L{layer:02d} ({mode:7s}) B={batch} r={req_rows} T={batch*req_rows:2d}: "
            f"res_cos={cos_res:.7f} moe_cos={cos_moe:.7f} max_err={max(err_res, err_moe):.5f} "
            f"skew={max_skew:.1f} swap={c['swap_bytes']} nmc={c['has_parallel_fp_nmc']} "
            f"am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} sim_us={cr_outs[0]['sim_us']} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        assert max_skew == 0.0
        assert cos_res > 0.9999 and cos_moe > 0.9999
        assert c["swap_bytes"] == 0 and c["has_parallel_fp_nmc"] is False
        assert c.get("addr_mode") == 0 and c.get("neulink_branch_ops", 0) == 0


def _run_prefill_attn_decomposed_pyrun(layer: int) -> dict[str, torch.Tensor]:
    """Exact 4-rank decomposed PYRUN reference for Prefill Attn mega-kernels."""
    ax.init(chip_num=1, rank_id=0)
    spec = describe_layer(layer)
    hidden, dim, q_dim, heads, idx_heads, idx_dim, local_experts = 128, 128, 1280, 16, 4, 128, 4
    rank_kws = []
    meta = None
    for r in range(CHIP_NUM):
        kw, meta = _build_prefill_attn_inputs(
            layer, hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
            local_experts=local_experts, rank=r, use_u32_desc=False,
        )
        rank_kws.append(kw)

    m = 256
    stride_u8 = meta["attn_stride_u8"]
    idx_d = idx_dim if spec.mode in ("full", "publish") else 0
    layout, _ = cache_layout(m, dim, idx_d, spec.mode, 0)
    attn_u8 = torch.zeros((CHIP_NUM, stride_u8), dtype=torch.uint8)

    prep_fn = _pyrun({
        "swa": swa_prepare_prefill,
        "full": csa_full_prepare_prefill,
        "reuse": csa_reuse_prepare_prefill,
        "publish": csa_publish_prepare_prefill,
        "reindex": csa_reindex_prepare_prefill,
    }[spec.mode])
    for r in range(CHIP_NUM):
        kw = rank_kws[r]
        row = attn_u8[r]
        p_kw = dict(
            residual=kw["residual"], incoming_pre=kw.get("incoming_pre"),
            prev_branch=kw.get("prev_branch"), prev_post=kw.get("prev_post"), prev_comb=kw.get("prev_comb"),
            residual_out=kw.get("prepared_out") if layer != 0 else None,
            hc=kw["a_hc"], hc_scale=None, base=kw["a_base"], gain=kw["a_gain"], norm=kw["a_norm"],
            wqa=kw["wqa"], sqa=kw["sqa"], nq=kw["nq"], wkv=kw["wkv"], skv=kw["skv"], nkv=kw["nkv"],
            cos=kw["cos"], sin=kw["sin"], latent=kw["latent"],
            next_pre=kw["a_next_pre"], post=kw["a_post"], comb=kw["a_comb"],
            sw=_host_packet_field(row, layout, "sw", torch.float8_e4m3fn),
            ss=_host_packet_field(row, layout, "ss", torch.uint8),
            rank=r,
        )
        if spec.mode in ("full", "publish"):
            p_kw.update(
                wc=kw["wc"], sc=kw["sc"], nc=kw["nc"], wk=kw["wk"], sk=kw["sk"], nk=kw["nk"],
                wi=kw["wi"], si=kw["si"], wh=kw["wh"], sh=kw["sh"],
                ccos=kw["ccos"], csin=kw["csin"], iq=kw["iq"], iw=kw["iw"],
                mp=_host_packet_field(row, layout, "mp", torch.uint8),
                ms=_host_packet_field(row, layout, "ms", torch.float8_e4m3fn),
                kp=_host_packet_field(row, layout, "kp", torch.uint8),
                ks=_host_packet_field(row, layout, "ks", torch.uint8),
            )
            if spec.mode == "full":
                p_kw.update(
                    wg=kw["wg"], sg=kw["sg"], parity=0, tail_row=kw["tail_row"],
                    raw=_host_packet_field(row, layout, "raw", torch.float32) if "raw" in layout else None,
                    last_raw=_host_packet_field(row, layout, "last_raw", torch.float32) if "last_raw" in layout else None,
                )
        elif spec.mode == "reindex":
            p_kw.update(wi=kw["wi"], si=kw["si"], wh=kw["wh"], sh=kw["sh"], iq=kw["iq"], iw=kw["iw"])
        prep_fn[CORE_NUM](**_filter_kw(prep_fn, p_kw))

    fin_fn = _pyrun({
        "swa": swa_finish_prefill,
        "full": csa_full_finish_prefill,
        "reuse": csa_reuse_finish_prefill,
        "publish": csa_publish_finish_prefill,
        "reindex": csa_reindex_finish_prefill,
    }[spec.mode])
    for r in range(CHIP_NUM):
        kw = rank_kws[r]
        f_kw = dict(
            residual=kw["residual"] if layer == 0 else kw["prepared_out"],
            residual_out=kw["residual_out"],
            attn_pre=kw["a_next_pre"], attn_post=kw["a_post"], attn_comb=kw["a_comb"],
            latent=kw["latent"], wqb=kw["wqb"], sqb=kw["sqb"], woa=kw["woa"], soa=kw["soa"],
            wob=kw["wob"], sob=kw["sob"], sink=kw["sink"], positions=kw["positions"],
            cos=kw["cos"], sin=kw["sin"], swa=kw["swa"], swa_scale=kw["swa_scale"],
            swa_write_slots=kw["swa_write_slots"], swa_page_indices=kw["swa_page_indices"],
            swa_topk_lengths=kw["swa_topk_lengths"],
            cache_u8=attn_u8, cache_fp8=attn_u8.view(torch.float8_e4m3fn),
            hc=kw["m_hc"], hc_scale=None, base=kw["m_base"], gain=kw["m_gain"], norm=kw["m_norm"],
            router=kw["router"], bias=kw["bias"], valid=kw["valid"],
            x_out=kw["x_out"], ids_out=kw["ids_out"], probs_out=kw["probs_out"],
            next_pre=kw["m_next_pre"], post=kw["m_post"], comb=kw["m_comb"],
            rank=r, swa_start_addr=None, swa_scale_start_addr=None,
        )
        if spec.mode != "swa":
            f_kw.update(
                slots=kw["slots"], main=kw["main"], main_scale=kw["main_scale"],
                valid_lengths=kw["valid_lengths"], extra_topk_lengths=None,
                selected=kw["selected"], selected_slots=None,
                main_start_addr=None, main_scale_start_addr=None,
            )
        if spec.mode == "reuse":
            f_kw["ratio"] = spec.ratio
        if spec.mode in ("full", "publish", "reindex"):
            f_kw.update(
                iq=kw["iq"], iw=kw["iw"], index=kw["index"], index_scale=kw["index_scale"],
                index_start_addr=None, index_scale_start_addr=None,
            )
        if spec.mode == "full":
            f_kw.update(
                nc=kw["nc"], wk=kw["wk"], sk=kw["sk"], nk=kw["nk"], ccos=kw["ccos"], csin=kw["csin"],
                compressed_write_slots=kw["compressed_write_slots"],
                compressed_write_valid=kw["compressed_write_valid"],
                carry=kw["carry"], cache_fp32=attn_u8.view(torch.float32).reshape(CHIP_NUM, stride_u8 // 4),
                parity=0, tail_peer=kw["tail_peer"],
            )
        elif spec.mode == "publish":
            f_kw.update(
                compressed_write_slots=kw["compressed_write_slots"],
                compressed_write_valid=kw["compressed_write_valid"],
                blocks=kw["blocks"],
            )
        elif spec.mode == "reindex":
            f_kw["blocks"] = kw["blocks"]
        fin_fn[CORE_NUM](**_filter_kw(fin_fn, f_kw))

    return {
        "residual_out": torch.cat([kw["residual_out"] for kw in rank_kws], dim=0),
        "x_out": torch.cat([kw["x_out"] for kw in rank_kws], dim=0),
    }


def _prefill_attn_crun_worker(rank, uid, layer, out_dir):
    install_deterministic_nmc_guard()
    install_compile_inspector()
    ax.init(chip_num=CHIP_NUM, rank_id=rank)
    spec = describe_layer(layer)
    hidden, dim, q_dim, heads, idx_heads, idx_dim, local_experts = 128, 128, 1280, 16, 4, 128, 4
    kw, meta = _build_prefill_attn_inputs(
        layer, hidden=hidden, dim=dim, q_dim=q_dim, heads=heads, idx_heads=idx_heads, idx_dim=idx_dim,
        local_experts=local_experts, rank=rank, use_u32_desc=False,
    )
    stride_u8 = meta["attn_stride_u8"]
    kernel = _select_prefill_attn_kernel(layer)
    dump_dir = pathlib.Path(out_dir) / "crun_shared"
    dump_dir.mkdir(parents=True, exist_ok=True)
    fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=dump_dir)(kernel.func)

    attrs = fake_axshmem.axShmemSetAttrUniqueIdArgs(rank, CHIP_NUM, uid)
    fake_axshmem.axShmemInitWithAttr(attrs)
    torch.set_num_threads(1)
    try:
        raw_u8 = fake_axshmem.axShmemCalloc(CHIP_NUM * stride_u8, 1)
        attn_u8 = raw_u8.view(torch.uint8).reshape(CHIP_NUM, stride_u8)
        attn_u8.zero_()
        sigs = {k: fake_axshmem.axShmemSignalAlloc(1) for k in PREFILL_ATTN_SIGNAL_NAMES}
        kw.update(attn_u8=attn_u8, **sigs)
        if spec.mode == "full":
            raw_f32 = fake_axshmem.axShmemCalloc(CHIP_NUM * (stride_u8 // 4), 4)
            attn_fp32 = raw_f32.view(torch.float32).reshape(CHIP_NUM, stride_u8 // 4)
            attn_fp32.zero_()
            kw["attn_fp32"] = attn_fp32
        fn[CORE_NUM, CORE_NUM](**kw)
        torch.save({
            "residual_out": kw["residual_out"].clone(),
            "x_out": kw["x_out"].clone(),
            "attn_u8": attn_u8.clone(),
            "compile": dict(LAST_COMPILE),
            "sim_us": read_sim_us(dump_dir),
        }, pathlib.Path(out_dir) / f"rank_{rank}.pt")
    finally:
        fake_axshmem.axShmemFinalize()


def _prefill_moe_crun_worker(rank, uid, out_dir):
    install_deterministic_nmc_guard()
    install_compile_inspector()
    ax.init(chip_num=CHIP_NUM, rank_id=rank)
    hidden, shared_inner, routed_inner, local_experts = 1024, 576, 2304, 4
    local_rows = 512
    total_rows = local_rows * CHIP_NUM
    g_w = torch.Generator().manual_seed(9600 + rank)
    _, packed = build_moe_weights_nvfp4(hidden, shared_inner, routed_inner, local_experts, g_w)
    g_x = torch.Generator().manual_seed(9700)
    x_all = torch.randn((total_rows, hidden), generator=g_x).bfloat16()
    ids_all = torch.full((total_rows, EXPERTS_PER_TOKEN), -1, dtype=torch.int32)
    for rk in range(CHIP_NUM):
        ids_all[:300, rk] = rk * local_experts  # 3 dense buckets (128+128+44) on EVERY rank!
        ids_all[2047, 4] = local_experts - 1
    probs_all = torch.full((total_rows, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)

    moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(local_rows, hidden)
    dump_dir = pathlib.Path(out_dir) / "crun_shared"
    dump_dir.mkdir(parents=True, exist_ok=True)
    fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=dump_dir)(moe_mega_prefill.func)

    attrs = fake_axshmem.axShmemSetAttrUniqueIdArgs(rank, CHIP_NUM, uid)
    fake_axshmem.axShmemInitWithAttr(attrs)
    torch.set_num_threads(1)
    try:
        def _sym(shape, dtype):
            raw = fake_axshmem.axShmemCalloc(int(torch.Size(shape).numel()), torch.empty((), dtype=dtype).element_size())
            t = raw.view(dtype).reshape(shape)
            t.zero_()
            return t

        moe_x = _sym((CHIP_NUM, moe_stride_bf16), torch.bfloat16)
        moe_i32 = _sym((CHIP_NUM, moe_stride_i32), torch.int32)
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
            moe_x=moe_x, moe_i32=moe_i32,
            shared_gate_up=packed["shared_gate_up"], shared_gate_up_scale=packed["shared_gate_up_scale"],
            shared_down=packed["shared_down"], shared_down_scale=packed["shared_down_scale"],
            expert_gate_up=packed["expert_gate_up"], expert_gate_up_scale=packed["expert_gate_up_scale"],
            expert_down=packed["expert_down"], expert_down_scale=packed["expert_down_scale"],
            moe_partial=moe_partial, sync_buf=sync_buf, rank=rank,
            local_rows=local_rows, hidden=hidden, **sigs,
        )
        torch.save({
            "moe_out": moe_partial[sl].clone(),
            "moe_x": moe_x.clone(),
            "compile": dict(LAST_COMPILE),
            "sim_us": read_sim_us(dump_dir),
        }, pathlib.Path(out_dir) / f"rank_{rank}.pt")
    finally:
        fake_axshmem.axShmemFinalize()


def run_prefill_parity():
    print("\n================ SUITE 4: ALL 7 PREFILL MEGA-KERNELS (4-CHIP CRUN vs REF) ================", flush=True)
    for layer in (0, 2, 3, 20, 24, 39):
        spec = describe_layer(layer)
        t0 = time.perf_counter()
        ref = _run_prefill_attn_decomposed_pyrun(layer)
        with tempfile.TemporaryDirectory() as td_cr:
            uid_cr = fake_axshmem.axShmemGetUniqueId()
            torch.multiprocessing.spawn(
                _prefill_attn_crun_worker, args=(uid_cr, layer, td_cr), nprocs=CHIP_NUM
            )
            cr_outs = [torch.load(pathlib.Path(td_cr) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]

        max_skew = max(
            (cr_outs[r]["attn_u8"].int() - cr_outs[0]["attn_u8"].int()).abs().max().item()
            for r in range(1, CHIP_NUM)
        )
        cos_res, err_res = cosine_and_max_err(torch.cat([o["residual_out"] for o in cr_outs]), ref["residual_out"])
        cos_x, err_x = cosine_and_max_err(torch.cat([o["x_out"] for o in cr_outs]), ref["x_out"])
        c = cr_outs[0]["compile"]
        print(
            f"  [PASS] Prefill L{layer:02d} ({spec.mode:7s}, r={spec.ratio}) T=1024: "
            f"res_cos={cos_res:.7f} x_cos={cos_x:.7f} max_err={max(err_res, err_x):.5f} "
            f"skew={max_skew:.1f} swap={c['swap_bytes']} nmc={c['has_parallel_fp_nmc']} "
            f"am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} sim_us={cr_outs[0]['sim_us']} "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        assert max_skew == 0.0 and cos_res > 0.9999 and cos_x > 0.9999
        assert c["swap_bytes"] == 0 and c["has_parallel_fp_nmc"] is False
        assert c.get("addr_mode") == 0 and c.get("neulink_branch_ops", 0) == 0

    # 7th Prefill Mega-Kernel: moe_mega_prefill vs PURE PyTorch NVFP4-G16 reference!
    t0 = time.perf_counter()
    hidden, shared_inner, routed_inner, local_experts = 1024, 576, 2304, 4
    total_rows = 2048
    g_x = torch.Generator().manual_seed(9700)
    x_all = torch.randn((total_rows, hidden), generator=g_x).bfloat16()
    ids_all = torch.full((total_rows, EXPERTS_PER_TOKEN), -1, dtype=torch.int32)
    for rk in range(CHIP_NUM):
        ids_all[:300, rk] = rk * local_experts
        ids_all[2047, 4] = local_experts - 1
    probs_all = torch.full((total_rows, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
    ref_sum = torch.zeros((total_rows, hidden), dtype=torch.float32)
    for rk in range(CHIP_NUM):
        raw_w, _ = build_moe_weights_nvfp4(hidden, shared_inner, routed_inner, local_experts, torch.Generator().manual_seed(9600 + rk))
        ref_sum += expert_reference_nvfp4(raw_w, rk, x_all, ids_all, probs_all).float()
    ref_moe = ref_sum.bfloat16()

    with tempfile.TemporaryDirectory() as td_cr:
        uid_cr = fake_axshmem.axShmemGetUniqueId()
        torch.multiprocessing.spawn(_prefill_moe_crun_worker, args=(uid_cr, td_cr), nprocs=CHIP_NUM)
        cr_outs = [torch.load(pathlib.Path(td_cr) / f"rank_{r}.pt", weights_only=False) for r in range(CHIP_NUM)]

    max_skew = max(
        (cr_outs[r]["moe_x"].float() - cr_outs[0]["moe_x"].float()).abs().max().item() for r in range(1, CHIP_NUM)
    )
    cos_m, err_m = cosine_and_max_err(torch.cat([o["moe_out"] for o in cr_outs]), ref_moe)
    c = cr_outs[0]["compile"]
    print(
        f"  [PASS] Prefill moe_mega_prefill T=2048 (4-chip CRUN vs PyTorch NVFP4 ref): "
        f"moe_cos={cos_m:.7f} max_err={err_m:.5f} skew={max_skew:.1f} swap={c['swap_bytes']} "
        f"nmc={c['has_parallel_fp_nmc']} am={c.get('addr_mode')} br={c.get('neulink_branch_ops')} "
        f"sim_us={cr_outs[0]['sim_us']} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    assert max_skew == 0.0 and cos_m > 0.9999
    assert c["swap_bytes"] == 0 and c["has_parallel_fp_nmc"] is False
    assert c.get("addr_mode") == 0 and c.get("neulink_branch_ops", 0) == 0


def main():
    install_deterministic_nmc_guard()
    install_compile_inspector()
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("verify", "verify_tail", "prefill", "all"), default="all")
    args = parser.parse_args()
    if args.suite in ("verify", "all"):
        run_verify_parity(tail_only=False)
    elif args.suite == "verify_tail":
        run_verify_parity(tail_only=True)
    if args.suite in ("prefill", "all"):
        run_prefill_parity()


if __name__ == "__main__":
    main()
