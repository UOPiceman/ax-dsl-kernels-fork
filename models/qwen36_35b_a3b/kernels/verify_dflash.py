"""Qwen3.6-35B-A3B T=8/16 Speculative Verification + 8-layer DFlash Feature Extraction Kernel (AX8860 4-core).

Combines all four AX8860 DFlash Target-side optimizations in one 40-layer fused graph:
  1. Deduplicated small-batch MoE (T=8/16) via patched ax_kernels.moe.m_qwen3.moe_experts.
  2. 30-layer GDN speculative verify via gdn_verify_impl (prologue replay of previous
     accepted rank-1 deltas + per-row du/dk/dg & conv snapshots without corrupting state).
  3. 10-layer Gated GQA causal verify via patched prefill_attention_tile (arbitrary
     history valid_kv_len + cross-page per-token cache_location [T, 2]).
  4. Runtime-configurable 8-layer DFlash context feature extraction (default
     target_layer_ids = [1, 6, 11, 16, 22, 27, 32, 37]) + on-chip fc projection
     (16384 -> 2048) -> ctx_raw [T, 2048] BF16 ready for dflash_draft_layers.
  5. Optional fused m=T NVFP4 LM Head + 4-core ArgMax (1 weight pass for all T rows).

Shares 100% of b0_*..b3_* weight banks with decode_qwen35_blocks (zero extra weight CMM).
"""
from __future__ import annotations

import math

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from kernels.flash_attn_fp8 import prefill_attention_tile
from kernels.gdn_verify import gdn_verify_impl
from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, scatter_rows
from ax_kernels.models.common.lm_head import rmsnorm_gemm
from kernels.dflash_draft import _argmax_rows
from ax_kernels.models.weights import block_layer, block_stages
from kernels.moe_v2_hw_safe import moe_experts

DEFAULT_DFLASH_TARGET_LAYERS = (1, 6, 11, 16, 22, 27, 32, 37)


def make_dflash_tap_slot(num_layers: int = 40, target_layer_ids=DEFAULT_DFLASH_TARGET_LAYERS) -> torch.Tensor:
    """Build [num_layers] INT32 table mapping tapped layers -> 0..K-1 and others -> K (sentinel)."""
    k = len(target_layer_ids)
    table = torch.full((num_layers,), k, dtype=torch.int32)
    for slot, lid in enumerate(target_layer_ids):
        assert 0 <= lid < num_layers
        table[lid] = slot
    return table


def _project_dflash_fc(dflash_taps, fc_w, fc_scale, fc_scale2, ctx_raw, core, cores, banks=None):
    """Project [8, T, H] tapped target features through fc_w [H, 8*H] -> ctx_raw [T, H] BF16.

    Each core computes its H/4 output shard across all 8 tapped layers in private OCM,
    accumulating FP32 partials and storing BF16 ctx_raw[:, owned].
    """
    num_taps = dflash_taps.shape[0] - 1  # last slot is sentinel
    rows, hidden = dflash_taps.shape[1], dflash_taps.shape[2]
    width = hidden // cores
    owned = slice(core * width, (core + 1) * width)
    is_fp4 = fc_scale is not None
    ic_factor = 2 if is_fp4 and fc_w.shape[-1] * 2 == num_taps * hidden else 1
    acc = ax.dsl.zeros((rows, width), ax.fp32)
    s2 = load_tile(fc_scale2, banks=banks) if fc_scale2 is not None else None

    for ti in range(num_taps):
        tap_i = load_tile(dflash_taps[ti : ti + 1].reshape(rows, hidden), banks=banks)
        ic_slice = slice(ti * (hidden // ic_factor), (ti + 1) * (hidden // ic_factor))
        w_tile = load_tile(fc_w[owned, ic_slice], banks=banks)
        if is_fp4:
            grp = hidden // 16
            sc_slice = slice(ti * grp, (ti + 1) * grp)
            sc_tile = load_tile(fc_scale[owned, sc_slice], banks=banks)
            part = ax.dsl.matmul(tap_i, w_tile, w_scale=sc_tile, w_scale2=s2, transposed=True, output_dtype=ax.fp32)
        else:
            part = ax.dsl.matmul(tap_i, w_tile, transposed=True, output_dtype=ax.fp32)
        acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)

    ax.dsl.store(ax.dsl.cast(acc, dtype=ctx_raw.dtype), r=ctx_raw[:, owned])
    axd.pub(ctx_raw)
    axd.sub(ctx_raw)


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_blocks(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    nprev,
    ntok=None,
    pu,
    pk,
    pg,
    du,
    dk,
    dg,
    cqsnap,
    cksnap,
    cvsnap,
    dflash_tap_slot,
    dflash_taps,
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    b1_attn_state_in=None,
    b1_attn_q_conv_state_in=None,
    b1_attn_k_conv_state_in=None,
    b1_attn_v_conv_state_in=None,
    b2_attn_state_in=None,
    b2_attn_q_conv_state_in=None,
    b2_attn_k_conv_state_in=None,
    b2_attn_v_conv_state_in=None,
    kv_pool=None,
    kv_pool_page_count=None,
    kv_pool_layer_start_addr=None,
    b3_kv0=None,
    b3_kv1=None,
    b3_kv2=None,
    b3_kv3=None,
    b3_kv4=None,
    b3_kv5=None,
    b3_kv6=None,
    b3_kv7=None,
    b3_kv8=None,
    b3_kv9=None,
    # Phase 0..2 GDN + MoE weights & Phase 3 GQA + MoE weights (identical bank names to decode.py).
    b0_attn_input_norm_w,
    b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2,
    b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2,
    b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route,
    b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate,
    b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w,
    b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2,
    b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2,
    b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route,
    b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate,
    b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w,
    b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2,
    b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2,
    b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route,
    b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate,
    b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn,
    b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_cos=None, b3_attn_sin=None, b3_attn_cos_sin_cache=None,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route,
    b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate,
    b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    # DFlash fc projection weights (optional: if provided, outputs ctx_raw [T, H] directly).
    dflash_fc_w=None,
    dflash_fc_scale=None,
    dflash_fc_scale2=None,
    # LM Head weights (optional).
    lm_norm_weight=None,
    lm_head_weight=None,
    lm_head_scale=None,
    lm_head_scale2=None,
    # Outputs & scratch.
    output,
    ctx_raw=None,
    verify_logits=None,
    verify_ids=None,
    head_x=None,
    # Configuration.
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    activation_dtype = x.dtype
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (4, 8, 16) and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    b3_kvs = [v for v in (b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9) if v is not None]
    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    banks = dict(weights)
    if kv_pool is not None:
        banks["kv_pool"] = kv_pool
    input_banks = {value.name: value for value in banks.values()}
    stages = block_stages(layout, banks)
    blocks = stages[0][2]["input_norm_w"].shape[0]
    kv_page_count = ax.dsl.load(kv_pool_page_count) if kv_pool_page_count is not None else None
    kv_layer_bases = ax.dsl.load(kv_pool_layer_start_addr) if kv_pool_layer_start_addr is not None else None

    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    stop = ax.dsl.full((1,), ax.int32, blocks)
    loop_state = ax.dsl.zeros((1,), ax.int32)

    # Ping-pong x (DDR) -> attention -> output (DDR) -> moe -> x (DDR), matching
    # store_row_parallel_o_proj_residual_nmc and moe_experts DDR contracts.
    def block_body(block, st, kv_override=None):
        for phase, stage in enumerate(stages):
            (kv, attn, mlp), layer_banks = block_layer(
                stage, block, input_banks, kv_page_count=kv_page_count, kv_layer_start_addr=kv_layer_bases
            )
            if phase < 3:
                # Exact affine bank mapping matching weights.block_layer:
                # ord_il = block * 3 + phase; each entry is (bank, (block_index, 3 * rows, phase * rows))
                gdn_layer_banks = dict(layer_banks)
                for btensor in (du, dk, dg, pu, pk, pg, cqsnap, cksnap, cvsnap):
                    b_rows = btensor.shape_size // btensor.shape[0] // btensor.shape[-1]
                    gdn_layer_banks[btensor.name] = (btensor, (block, 3 * b_rows, phase * b_rows))
                gdn_verify_impl(
                    x.reshape(1, rows, hidden_size),
                    residual_in=None,
                    state_in=attn["state_in"],
                    q_conv_state_in=attn["q_conv_state_in"],
                    k_conv_state_in=attn["k_conv_state_in"],
                    v_conv_state_in=attn["v_conv_state_in"],
                    pu_in=pu[0:1].reshape(*pu.shape[1:]),
                    pk_in=pk[0:1].reshape(*pk.shape[1:]),
                    pg_in=pg[0:1].reshape(*pg.shape[1:]),
                    nprev=nprev,
                    input_norm_w=attn["input_norm_w"],
                    w_q=attn["w_q"], w_q_scale=attn["w_q_scale"], w_q_scale2=attn["w_q_scale2"], w_q_conv=attn["w_q_conv"],
                    w_k=attn["w_k"], w_k_scale=attn["w_k_scale"], w_k_scale2=attn["w_k_scale2"], w_k_conv=attn["w_k_conv"],
                    w_v=attn["w_v"], w_v_scale=attn["w_v_scale"], w_v_scale2=attn["w_v_scale2"], w_v_conv=attn["w_v_conv"],
                    w_z=attn["w_z"], w_z_scale=attn["w_z_scale"], w_z_scale2=attn["w_z_scale2"],
                    w_a=attn["w_a"], w_a_scale=attn["w_a_scale"], w_a_scale2=attn["w_a_scale2"],
                    w_b=attn["w_b"], w_b_scale=attn["w_b_scale"], w_b_scale2=attn["w_b_scale2"],
                    w_pre=None,
                    a_log=attn["a_log"],
                    dt_bias=attn["dt_bias"],
                    o_norm_w=attn["o_norm_w"],
                    w_o=attn["w_o"], w_o_scale=attn["w_o_scale"], w_o_scale2=attn["w_o_scale2"],
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                    state_out=attn["state_in"],
                    du_out=du[0:1].reshape(*du.shape[1:]),
                    dk_out=dk[0:1].reshape(*dk.shape[1:]),
                    dg_out=dg[0:1].reshape(*dg.shape[1:]),
                    cqsnap_out=cqsnap[0:1].reshape(*cqsnap.shape[1:]),
                    cksnap_out=cksnap[0:1].reshape(*cksnap.shape[1:]),
                    cvsnap_out=cvsnap[0:1].reshape(*cvsnap.shape[1:]),
                    banks=gdn_layer_banks,
                )
            else:
                kv_use = kv_override if kv_override is not None else kv
                prefill_attention_tile(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    valid_tokens=ntok,
                    residual=None,
                    post_residual_addition=None,
                    paged_kv_cache=kv_use,
                    indptr=indptr,
                    indices=indices,
                    cache_location=cache_location,
                    kv_write_page_cursor=None,
                    x_norm_w=attn["w_norm_attn"],
                    w_q=attn["w_q"], w_scale_q=attn["w_scale_q"], w_scale2_q=attn["w_scale2_q"], w_zeropoint_q=attn["w_zeropoint_q"],
                    q_norm_w=attn["w_norm_q"],
                    w_k=attn["w_k"], w_scale_k=attn["w_scale_k"], w_scale2_k=attn["w_scale2_k"], w_zeropoint_k=attn["w_zeropoint_k"],
                    k_norm_w=attn["w_norm_k"],
                    w_v=attn["w_v"], w_scale_v=attn["w_scale_v"], w_scale2_v=attn["w_scale2_v"], w_zeropoint_v=attn["w_zeropoint_v"],
                    w_o=attn["w_o"], w_scale_o=attn["w_scale_o"], w_scale2_o=attn["w_scale2_o"], w_zeropoint_o=attn["w_zeropoint_o"],
                    cos=attn.get("cos"),
                    sin=attn.get("sin"),
                    cos_sin_cache=attn.get("cos_sin_cache"),
                    output=output.reshape(1, rows, hidden_size),
                    kv_page_out=None,
                    mrope_section=mrope_section,
                    mrope_interleaved=True,
                    has_mrope=len(position_ids.shape) == 2,
                    partial_rotary_factor=0.25,
                    attn_output_gate=True,
                    apply_qk_norm=True,
                    core_id=core,
                    core_count=cores,
                    banks=layer_banks,
                    is_causal=True,
                    valid_kv_len=valid_kv_len,
                    store_kv=True,
                )
            axd.pub(output)
            axd.sub(output)

            # Deduplicated small-batch MoE (T=8/16) with shared expert + residual -> x (DDR).
            mlp_fused = dict(mlp)
            mlp_fused.setdefault("w_up", mlp["w_gate"])
            mlp_fused.setdefault("w_scale_up", mlp["w_scale_gate"])
            mlp_fused.setdefault("w_scale2_up", mlp["w_scale2_gate"])
            moe_experts(
                output,
                output_ax=x,
                top_k=8,
                num_experts=mlp["w_route"].shape[0],
                norm_topk_prob=True,
                fused_gate_up=True,
                add_residual=True,
                banks=layer_banks,
                **mlp_fused,
            )
            axd.pub(x)
            axd.sub(x)

            # Tap hidden state if layer il = block*4 + phase is in target_layer_ids (else sentinel slot 8).
            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(ax.dsl.mul(block, four), ax.dsl.full((1,), ax.int32, phase))
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            ax.dsl.select_scatter(
                hidden_shard.reshape(1, rows, width),
                slot,
                dim=0,
                r=dflash_taps[:, :, owned],
            )
        return (st,)

    if b3_kvs:
        assert len(b3_kvs) == blocks
        for b_idx in range(blocks):
            block_body(ax.dsl.full((1,), ax.int32, b_idx), loop_state, kv_override=b3_kvs[b_idx])
    else:
        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, block_body, loop_state, unroll_factor=1)
    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    axd.pub(dflash_taps)
    axd.sub(dflash_taps)

    if dflash_fc_w is not None and ctx_raw is not None:
        _project_dflash_fc(dflash_taps, dflash_fc_w, dflash_fc_scale, dflash_fc_scale2, ctx_raw, core, cores)

    if lm_head_weight is not None:
        tile_m = min(rows, 8)
        rmsnorm_gemm(
            output,
            norm_weight=lm_norm_weight,
            b_t=lm_head_weight,
            b_scale=lm_head_scale,
            b_scale2=lm_head_scale2,
            bias=None,
            output=verify_logits,
            normalized_ddr=head_x,
            eps=1e-6,
            tile_size=(tile_m, 256, tile_m),
        )
        axd.pub(verify_logits)
        axd.sub(verify_logits)
        if verify_ids is not None:
            _argmax_rows(verify_logits, verify_ids)
    return output


@ax.builder(run_mode=RUN_MODE)
def gdn_apply_deltas(
    state_in,
    *,
    pu,
    pk,
    pg,
    nprev,
    state_out,
):
    """Apply nprev accepted rank-1 GDN updates (pu, pk, pg) across all 30 GDN layers on 4 cores.

    state_in/state_out: [30, 1, 32, 128, 128] FP32
    pu: [30, T, 32, 128] FP32, pk: [30, T, 32, 128] BF16, pg: [30, T, 32] FP32
    """
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4
    nlayers, _, nheads, kd, vd = state_in.shape
    rows = pu.shape[1]
    assert nheads % cores == 0
    heads_per_core = nheads // cores
    h0 = core * heads_per_core
    h_slice = slice(h0, h0 + heads_per_core)

    nprev_ocm = ax.dsl.load(nprev)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    l_stop = ax.dsl.full((1,), ax.int32, nlayers)
    dummy = ax.dsl.zeros((1,), ax.int32)

    def layer_body(li, st):
        s_flat = state_in.reshape(nlayers, nheads * kd, vd)
        so_flat = state_out.reshape(nlayers, nheads * kd, vd)
        # Load this core's [heads_per_core, kd, vd] state slice for layer li via row gather
        head_row_base = ax.dsl.add(
            ax.dsl.mul(li, ax.dsl.full((1,), ax.int32, nheads * kd)),
            ax.dsl.from_numpy(np.arange(h0 * kd, (h0 + heads_per_core) * kd, dtype=np.int32)),
        )
        s_cur = ax.dsl.index_select(s_flat.reshape(nlayers * nheads * kd, vd), head_row_base, dim=0).reshape(
            heads_per_core, kd, vd
        )
        pu_row_base = ax.dsl.mul(li, ax.dsl.full((1,), ax.int32, rows * nheads))
        def step_body(t, s_val):
            t_base = ax.dsl.add(pu_row_base, ax.dsl.mul(t, ax.dsl.full((1,), ax.int32, nheads)))
            h_idx = ax.dsl.add(t_base, ax.dsl.from_numpy(np.arange(h0, h0 + heads_per_core, dtype=np.int32)))
            u_t = ax.dsl.index_select(pu.reshape(nlayers * rows * nheads, vd), h_idx, dim=0).reshape(heads_per_core, 1, vd)
            k_t = ax.dsl.cast(
                ax.dsl.index_select(pk.reshape(nlayers * rows * nheads, kd), h_idx, dim=0), dtype=ax.fp32
            ).reshape(heads_per_core, kd, 1)
            g_t = ax.dsl.exp(
                ax.dsl.index_select(pg.reshape(nlayers * rows * nheads), h_idx, dim=0), output_dtype=ax.fp32
            ).reshape(heads_per_core, 1, 1)
            s_decayed = ax.dsl.mul(s_val, g_t, output_dtype=ax.fp32)
            delta = ax.dsl.mul(k_t, u_t, output_dtype=ax.fp32)
            s_next = ax.dsl.add(s_decayed, delta, output_dtype=ax.fp32)
            return (s_next,)

        (s_final,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, nprev_ocm, one, step_body, s_cur, unroll_factor=1)
        ax.dsl.select_scatter(s_final.reshape(heads_per_core * kd, vd), head_row_base, dim=0, r=so_flat.reshape(nlayers * nheads * kd, vd))
        return (st,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, l_stop, one, layer_body, dummy, unroll_factor=1)
    axd.pub(state_out)
    axd.sub(state_out)
    return state_out
