"""40-layer fused ragged mixed Prefill + Decode Qwen3.6-35B-A3B kernel (256 rows, FP8 split-KV, MAX_SLOTS=16).

Isolated in ax-dsl-kernels/models/qwen36_35b_a3b/kernels/:
- Directly imports upstream ax_kernels.attention.gdn_mixed and ax_kernels.utils.mixed_kernel_helper
  without modifying ax-kernels.
- Adapts flash_attn_mixed to our FP8 E4M3 token-major split-KV (b3_kv0..9) + direct cache_location [256, 2].
- Runs 256-row MoE via kernels.moe_v2_hw_safe.moe_experts and captures 8-layer DFlash taps [9, 256, 2048].
- Shares 100% of b0_*..b3_* weight banks, SLOT_ST[0..3], and b3_kv0..9 with sgl35_decode (zero extra CMM).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.attention.gdn_mixed import gdn_mixed
from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import load_tile, store_tile
from ax_kernels.models.weights import block_layer, block_stages
from ax_kernels.utils.mixed_kernel_helper import (
    ATTENTION_TILES,
    bucket_lut,
    live_row_mask,
    select_scatter_add,
    tile_row_ids,
)

from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _KV_PROJECTION_TOKEN_TILE,
    _shared_kv_query_head_range,
    gather_rope_cos_sin,
    paged_attention,
    paged_flash_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm as attn_rmsnorm,
    rope_impl,
    store_paged_kv,
)
from kernels.moe_v2_hw_safe import moe_experts


def _attention_branch_fp8(
    tile_rows,
    chunk,
    q_heads_per_core,
    kv_heads_per_core,
    head_dim,
    kv_head_start,
    kv_cache,
    has_gate,
    dtype,
):
    """Per-bucket ragged attention branch over FP8 split-KV (1-row decode or tiled prefill)."""
    def branch(seg_start, seg_len, abs_start, history, page_first, q_all, k_all, v_all, gate_all, page_table, attention_out):
        attention_width = q_heads_per_core * head_dim
        row_limit = ax.dsl.full((1,), ax.int32, chunk - 1)
        row_ids = tile_row_ids(seg_start, tile_rows, row_limit)
        q_tile = ax.dsl.index_select(q_all, row_ids, dim=0)
        k_tile = ax.dsl.index_select(k_all, row_ids, dim=0)
        v_tile = ax.dsl.index_select(v_all, row_ids, dim=0)
        if tile_rows == 1:
            tile_out = ax.dsl.zeros((1, q_heads_per_core, head_dim), dtype)
            paged_attention(
                q_tile.reshape(q_heads_per_core, head_dim),
                kv_cache,
                page_table,
                page_first,
                history,
                k_tile.reshape(kv_heads_per_core, 1, head_dim),
                v_tile.reshape(kv_heads_per_core, 1, head_dim),
                tile_out,
                _KV_PAGE_SIZE,
                kv_head_start,
                ax.fp32,
                valid_kv_len=abs_start,
            )
            tile_out = tile_out.reshape(1, attention_width)
        else:
            tile_out = paged_flash_attention(
                q_tile,
                k_tile,
                v_tile,
                kv_cache,
                page_table,
                page_first,
                history,
                kv_head_start,
                is_causal=True,
                valid_kv_len=abs_start,
            )
        if has_gate:
            gate = ax.dsl.index_select(gate_all, row_ids, dim=0)
            tile_out = ax.dsl.mul(tile_out, gate, output_dtype=dtype)
        if tile_rows == 1:
            masked_out = tile_out.reshape(1, attention_width)
        else:
            live = live_row_mask(seg_len, tile_rows, dtype, keepdim=False)
            masked_out = ax.dsl.mul(tile_out.reshape(tile_rows, attention_width), live, output_dtype=dtype)
        select_scatter_add(masked_out, row_ids, dim=0, r=attention_out)
        return (attention_out,)

    return branch


def flash_attn_mixed_fp8(
    x,
    *,
    residual_out,
    position_ids,
    qo_indptr,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    request_count,
    paged_kv_cache,
    attn,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    apply_qk_norm=True,
):
    """256-row ragged mixed-step FP8 split-KV GQA layer: shared QKV/O + per-request bucketed attention."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch, chunk, hidden_dim = x.shape
    assert batch == 1 and chunk in (128, 256)

    head_dim = attn["w_norm_q"].shape[0]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    w_q, w_k, w_v = attn["w_q"], attn["w_k"], attn["w_v"]
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim
    has_mrope = len(position_ids.shape) == 2

    shared_kv_projection = kv_head_count < core_count
    if shared_kv_projection:
        kv_heads_per_core = 1
        kv_head_start = core_id // (core_count // kv_head_count)
        pair_rank = core_id % (core_count // kv_head_count)
        q_head_start, q_heads_per_core = _shared_kv_query_head_range(core_id, q_head_count, kv_head_count, core_count)
    else:
        q_heads_per_core = q_head_count // core_count
        q_head_start = core_id * q_heads_per_core
        kv_heads_per_core = kv_head_count // core_count
        kv_head_start = core_id * kv_heads_per_core
        pair_rank = 0

    query_rows_per_core = chunk // core_count
    query_row_slice = (
        slice(None),
        slice(core_id * query_rows_per_core, (core_id + 1) * query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    # Stage 1: Single chunk-wide RMSNorm + NVFP4 Q/Gate/K/V + QK-Norm + M-RoPE.
    shared_output, shared_x_scaled, shared_x_rms = prepare_shared_projection_input(
        x, attn["w_norm_attn"], query_row_slice, None, None, None, residual_out, banks=banks
    )
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        (q_head_start + q_heads_per_core) * q_gate_row_factor * head_dim,
    )
    kv_dim_slice = slice(kv_head_start * head_dim, (kv_head_start + kv_heads_per_core) * head_dim)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks)
    k_norm_w = load_tile(attn["w_norm_k"], banks=banks)
    pos_ocm = load_tile(position_ids, banks=banks)
    qo_ocm = load_tile(qo_indptr, banks=banks)
    indptr_ocm = load_tile(indptr, banks=banks)
    indices_ocm = load_tile(indices, banks=banks)
    vlen_ocm = load_tile(valid_kv_len, banks=banks)
    req_stop = load_tile(request_count, banks=banks)
    total_tokens = ax.dsl.index_select(qo_ocm, req_stop, dim=0)

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, chunk,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )
    projected_q_gate = project_component(
        shared_x_scaled, shared_x_rms, w_q, attn.get("w_scale_q"), attn.get("w_scale2_q"),
        q_gate_dim_slice.start, q_gate_dim_slice.stop - q_gate_dim_slice.start,
        chunk, "q_gate" if attn_output_gate else "q", banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(chunk, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate_all = ax.dsl.sigmoid(projected_q_gate[..., head_dim:], output_dtype=x.dtype).reshape(
            chunk, q_heads_per_core * head_dim
        )
    else:
        projected_q = projected_q_gate.reshape(chunk, q_heads_per_core, head_dim)
        gate_all = ax.dsl.zeros((1,), x.dtype)

    if shared_kv_projection:
        shared_k = [ax.dsl.create_tensor((chunk, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"mx_sk_{h}") for h in range(kv_head_count)]
        shared_v = [ax.dsl.create_tensor((chunk, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"mx_sv_{h}") for h in range(kv_head_count)]
        if pair_rank == 0:
            project_component(
                shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
                kv_dim_slice.start, head_dim, min(_KV_PROJECTION_TOKEN_TILE, chunk), "k",
                banks=banks, r=shared_k[kv_head_start],
            )
            project_component(
                shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
                kv_dim_slice.start, head_dim, min(_KV_PROJECTION_TOKEN_TILE, chunk), "v",
                banks=banks, r=shared_v[kv_head_start],
            )
        for t in (*shared_k, *shared_v):
            axd.pub(t)
        for t in (*shared_k, *shared_v):
            axd.sub(t)
        projected_k = shared_k[kv_head_start].reshape(chunk, kv_heads_per_core, head_dim)
        v_all = shared_v[kv_head_start].reshape(chunk, kv_heads_per_core, head_dim)
    else:
        projected_k = project_component(
            shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, chunk), "k",
            banks=banks,
        ).reshape(chunk, kv_heads_per_core, head_dim)
        v_all = project_component(
            shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, chunk), "v",
            banks=banks,
        ).reshape(chunk, kv_heads_per_core, head_dim)

    normalized_k = attn_rmsnorm(projected_k, k_norm_w) if apply_qk_norm else projected_k
    normalized_q = attn_rmsnorm(projected_q, q_norm_w) if apply_qk_norm else ax.dsl.mul(projected_q, q_norm_w, output_dtype=projected_q.dtype)
    k_all = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="mx_k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k_all, rotary_dim=rotary_dim, banks=banks)
    q_all = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="mx_q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q_all, rotary_dim=rotary_dim, banks=banks)

    # Stage 2: Per-request bucketed attention against each request's history pages + intra-request causal attention.
    attention_all = ax.dsl.zeros((chunk, q_heads_per_core * head_dim), x.dtype)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    tiles = tuple(t for t in ATTENTION_TILES if t <= chunk)
    lut = bucket_lut(tiles, chunk, empty=False)
    branches = {
        i: _attention_branch_fp8(
            tile, chunk, q_heads_per_core, kv_heads_per_core, head_dim,
            kv_head_start, paged_kv_cache, attn_output_gate, x.dtype,
        )
        for i, tile in enumerate(tiles)
    }
    def req_body(req_idx, attn_buf, l_one, l_lut, l_qo, l_ip, l_vlen, l_q, l_k, l_v, l_g, l_idx):
        seg_start = ax.dsl.index_select(l_qo, req_idx, dim=0)
        seg_end = ax.dsl.index_select(l_qo, ax.dsl.add(req_idx, l_one, output_dtype=ax.int32), dim=0)
        seg_len = ax.dsl.sub(seg_end, seg_start, output_dtype=ax.int32)
        page_first = ax.dsl.index_select(l_ip, req_idx, dim=0)
        page_end = ax.dsl.index_select(l_ip, ax.dsl.add(req_idx, l_one, output_dtype=ax.int32), dim=0)
        history = ax.dsl.sub(page_end, page_first, output_dtype=ax.int32)
        abs_start = ax.dsl.index_select(l_vlen, req_idx, dim=0)
        cond = ax.dsl.index_select(l_lut, seg_len, dim=0)
        (attn_buf,) = ax.dsl.switch(
            cond, branches,
            seg_start, seg_len, abs_start, history, page_first,
            l_q, l_k, l_v, l_g, l_idx, attn_buf,
        )
        return (attn_buf, l_one, l_lut, l_qo, l_ip, l_vlen, l_q, l_k, l_v, l_g, l_idx)
    live_page = total_tokens

    (attention_all, *_) = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero, req_stop, one, req_body,
        attention_all, one, lut, qo_ocm, indptr_ocm, vlen_ocm, q_all, k_all, v_all, gate_all, indices_ocm,
        unroll_factor=1,
    )

    if not shared_kv_projection or pair_rank == 0:
        store_paged_kv(k_all, paged_kv_cache, cache_location, 0, kv_head_start, valid_tokens=live_page)
        store_paged_kv(v_all, paged_kv_cache, cache_location, 1, kv_head_start, valid_tokens=live_page)

    # Stage 3: Single chunk-wide NVFP4 w_o + residual.
    project_attention_output(
        attention_all,
        attn["w_o"], attn.get("w_scale_o"), attn.get("w_scale2_o"),
        shared_output, residual_out.dtype, core_id, core_count,
        q_head_start * head_dim, hidden_dim_per_core, banks=banks,
    )
    axd.pub(shared_output)
    axd.sub(shared_output)
    store_tile(x=shared_output[query_row_slice], r=residual_out[query_row_slice], banks=banks)
    return residual_out


@ax.builder(run_mode=RUN_MODE)
def mixed_step_qwen36_t256_blocks(
    x,
    *,
    position_ids,
    qo_indptr,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    dflash_tap_slot,
    dflash_taps,
    # Slot-major GDN state pool [MAX_SLOTS * 30, 1, ...]
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    # Single-block mode (block_index [1] + paged_kv_cache) or 10-block split KV mode
    block_index=None,
    paged_kv_cache=None,
    b3_kv0=None, b3_kv1=None, b3_kv2=None, b3_kv3=None, b3_kv4=None,
    b3_kv5=None, b3_kv6=None, b3_kv7=None, b3_kv8=None, b3_kv9=None,
    # Phase 0..3 weight banks (100% identical to sgl35_decode)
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
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate,
    b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b1_attn_input_norm_w=None,
    b1_attn_w_q=None, b1_attn_w_q_scale=None, b1_attn_w_q_scale2=None, b1_attn_w_q_conv=None,
    b1_attn_w_k=None, b1_attn_w_k_scale=None, b1_attn_w_k_scale2=None, b1_attn_w_k_conv=None,
    b1_attn_w_v=None, b1_attn_w_v_scale=None, b1_attn_w_v_scale2=None, b1_attn_w_v_conv=None,
    b1_attn_w_z=None, b1_attn_w_z_scale=None, b1_attn_w_z_scale2=None,
    b1_attn_w_a=None, b1_attn_w_a_scale=None, b1_attn_w_a_scale2=None,
    b1_attn_w_b=None, b1_attn_w_b_scale=None, b1_attn_w_b_scale2=None,
    b1_attn_a_log=None, b1_attn_dt_bias=None, b1_attn_o_norm_w=None,
    b1_attn_w_o=None, b1_attn_w_o_scale=None, b1_attn_w_o_scale2=None,
    b1_moe_input_norm_w=None, b1_moe_w_route=None, b1_moe_w_scale_route=None, b1_moe_w_scale2_route=None,
    b1_moe_shared_expert_gate=None,
    b1_moe_w_gate=None, b1_moe_w_scale_gate=None, b1_moe_w_scale2_gate=None,
    b1_moe_w_down=None, b1_moe_w_scale_down=None, b1_moe_w_scale2_down=None,
    b1_moe_w_shared_expert_mlp_gate=None, b1_moe_w_scale_shared_expert_mlp_gate=None, b1_moe_w_scale2_shared_expert_mlp_gate=None,
    b1_moe_w_shared_expert_mlp_up=None, b1_moe_w_scale_shared_expert_mlp_up=None, b1_moe_w_scale2_shared_expert_mlp_up=None,
    b1_moe_w_shared_expert_mlp_down=None, b1_moe_w_scale_shared_expert_mlp_down=None, b1_moe_w_scale2_shared_expert_mlp_down=None,
    b2_attn_input_norm_w=None,
    b2_attn_w_q=None, b2_attn_w_q_scale=None, b2_attn_w_q_scale2=None, b2_attn_w_q_conv=None,
    b2_attn_w_k=None, b2_attn_w_k_scale=None, b2_attn_w_k_scale2=None, b2_attn_w_k_conv=None,
    b2_attn_w_v=None, b2_attn_w_v_scale=None, b2_attn_w_v_scale2=None, b2_attn_w_v_conv=None,
    b2_attn_w_z=None, b2_attn_w_z_scale=None, b2_attn_w_z_scale2=None,
    b2_attn_w_a=None, b2_attn_w_a_scale=None, b2_attn_w_a_scale2=None,
    b2_attn_w_b=None, b2_attn_w_b_scale=None, b2_attn_w_b_scale2=None,
    b2_attn_a_log=None, b2_attn_dt_bias=None, b2_attn_o_norm_w=None,
    b2_attn_w_o=None, b2_attn_w_o_scale=None, b2_attn_w_o_scale2=None,
    b2_moe_input_norm_w=None, b2_moe_w_route=None, b2_moe_w_scale_route=None, b2_moe_w_scale2_route=None,
    b2_moe_shared_expert_gate=None,
    b2_moe_w_gate=None, b2_moe_w_scale_gate=None, b2_moe_w_scale2_gate=None,
    b2_moe_w_down=None, b2_moe_w_scale_down=None, b2_moe_w_scale2_down=None,
    b2_moe_w_shared_expert_mlp_gate=None, b2_moe_w_scale_shared_expert_mlp_gate=None, b2_moe_w_scale2_shared_expert_mlp_gate=None,
    b2_moe_w_shared_expert_mlp_up=None, b2_moe_w_scale_shared_expert_mlp_up=None, b2_moe_w_scale2_shared_expert_mlp_up=None,
    b2_moe_w_shared_expert_mlp_down=None, b2_moe_w_scale_shared_expert_mlp_down=None, b2_moe_w_scale2_shared_expert_mlp_down=None,
    b3_attn_w_norm_attn=None,
    b3_attn_w_q=None, b3_attn_w_scale_q=None, b3_attn_w_scale2_q=None, b3_attn_w_zeropoint_q=None, b3_attn_w_norm_q=None,
    b3_attn_w_k=None, b3_attn_w_scale_k=None, b3_attn_w_scale2_k=None, b3_attn_w_zeropoint_k=None, b3_attn_w_norm_k=None,
    b3_attn_w_v=None, b3_attn_w_scale_v=None, b3_attn_w_scale2_v=None, b3_attn_w_zeropoint_v=None,
    b3_attn_w_o=None, b3_attn_w_scale_o=None, b3_attn_w_scale2_o=None, b3_attn_w_zeropoint_o=None,
    b3_attn_cos=None, b3_attn_sin=None, b3_attn_cos_sin_cache=None,
    b3_moe_input_norm_w=None, b3_moe_w_route=None, b3_moe_w_scale_route=None, b3_moe_w_scale2_route=None,
    b3_moe_shared_expert_gate=None,
    b3_moe_w_gate=None, b3_moe_w_scale_gate=None, b3_moe_w_scale2_gate=None,
    b3_moe_w_down=None, b3_moe_w_scale_down=None, b3_moe_w_scale2_down=None,
    b3_moe_w_shared_expert_mlp_gate=None, b3_moe_w_scale_shared_expert_mlp_gate=None, b3_moe_w_scale2_shared_expert_mlp_gate=None,
    b3_moe_w_shared_expert_mlp_up=None, b3_moe_w_scale_shared_expert_mlp_up=None, b3_moe_w_scale2_shared_expert_mlp_up=None,
    b3_moe_w_shared_expert_mlp_down=None, b3_moe_w_scale_shared_expert_mlp_down=None, b3_moe_w_scale2_shared_expert_mlp_down=None,
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (128, 256) and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    b3_kvs = [v for v in (b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9) if v is not None]
    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    input_banks = {value.name: value for value in weights.values()}
    raw_stages = block_stages(layout, weights)
    blocks = raw_stages[0][2]["input_norm_w"].shape[0]

    # Upstream gdn_mixed updates state_out in place when state_out aliases state_in.
    stages = []
    for phase, (kv, attn, mlp) in enumerate(raw_stages):
        if phase < 3:
            attn_m = dict(attn)
            for base in ("state", "q_conv_state", "k_conv_state", "v_conv_state"):
                attn_m.setdefault(base + "_out", attn_m[base + "_in"])
            stages.append((kv, attn_m, mlp))
        else:
            stages.append((kv, attn, mlp))

    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    four = ax.dsl.full((1,), ax.int32, 4)
    zero = ax.dsl.zeros((1,), ax.int32)

    if block_index is not None and paged_kv_cache is not None:
        run_blocks = [(ax.dsl.load(block_index), paged_kv_cache)]
    else:
        assert len(b3_kvs) == blocks
        run_blocks = [(ax.dsl.full((1,), ax.int32, b_idx), b3_kvs[b_idx]) for b_idx in range(blocks)]

    total_tokens = ax.dsl.index_select(ax.dsl.load(qo_indptr), ax.dsl.load(request_count), dim=0)
    for block, kv_cur in run_blocks:
        for phase in range(4):
            stage = stages[phase]
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_mixed(
                    x.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                    qo_indptr=qo_indptr, request_count=request_count, mamba_slots=mamba_slots,
                    query_offset=zero, stage=stage, block_index=block, input_banks=input_banks, slot_blocks=blocks,
                )
            else:
                flash_attn_mixed_fp8(
                    x.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                    position_ids=position_ids, qo_indptr=qo_indptr, indptr=indptr, indices=indices,
                    valid_kv_len=valid_kv_len, cache_location=cache_location, request_count=request_count,
                    paged_kv_cache=kv_cur, attn=attn, banks=layer_banks, mrope_section=mrope_section,
                )
            axd.pub(output)
            axd.sub(output)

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
                valid_tokens=total_tokens,
                banks=layer_banks,
                **mlp_fused,
            )
            axd.pub(x)
            axd.sub(x)

            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(ax.dsl.mul(block, four), ax.dsl.full((1,), ax.int32, phase))
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            ax.dsl.select_scatter(
                hidden_shard.reshape(1, rows, width),
                slot, dim=0, r=dflash_taps[:, :, owned],
            )

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output
