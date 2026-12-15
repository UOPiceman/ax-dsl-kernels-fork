"""40-layer fused multi-concurrency Qwen3.6-35B-A3B batch-decode kernel for llama.cpp.

Isolated in ax-dsl-kernels/models/qwen36_35b_a3b/kernels/:
- Reuses upstream ax_kernels.models.weights (block_stages, block_layer with slot_index),
  ax_kernels.models.bank_access, and ax_kernels.utils.mixed_kernel_helper without modifying ax-kernels.
- Combines slot-major multi-request GDN (1 NVFP4 weight read across B requests + symmetric
  per-request Conv1D/DeltaNet recurrence), FP8 split-KV multi-request GQA (1 NVFP4 QKV/O read
  across B requests + symmetric per-request paged_attention), and HW-safe MoE v2 (moe_v2_hw_safe).
"""

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from ax_kernels.models.weights import block_layer, block_stages
from ax_kernels.utils.mixed_kernel_helper import select_scatter_add

from kernels.gdn_verify import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    gdn_gate,
    gdn_recurrent_step,
    is_nvfp4_weight,
    l2norm_lastdim,
    load_pre_attention_residual,
    load_shared_gate_parameters,
    prepare_projection_folded_rmsnorm,
    project_normed_input,
    project_normed_inputs_unscaled,
    project_normed_pair,
    rmsnorm as gdn_rmsnorm,
    slice_fc_scale,
    stateful_causal_depthwise_conv1d_silu,
    store_row_parallel_o_proj_residual_nmc,
)
from kernels.flash_attn_fp8 import (
    _KV_PAGE_SIZE,
    _KV_PROJECTION_TOKEN_TILE,
    _shared_kv_query_head_range,
    gather_rope_cos_sin,
    paged_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm as attn_rmsnorm,
    rope_impl,
    store_paged_kv,
)
from kernels.moe_v2_hw_safe import moe_experts


GDN_SLOT_FIELDS = (
    "state_in",
    "q_conv_state_in",
    "k_conv_state_in",
    "v_conv_state_in",
)


def gdn_batch_decode_impl(
    x,
    *,
    residual_in=None,
    request_count,
    mamba_slots,
    stage,
    block_index,
    input_banks,
    slot_blocks,
    output,
    residual_out,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
):
    """Multi-request 1-token-per-request GDN layer with shared NVFP4 projections.

    Stage 1: Single NVFP4 weight read projects Q, K, V, Z, A, B for all B rows in OCM.
    Stage 2: Symmetric ax.dsl.range(0, request_count) updates each request's slot-major
             GDN Conv1D history and recurrent state [HVc, 128, 128] in place.
    Stage 3: Single NVFP4 weight read runs Gated RMSNorm + w_o + residual across all B rows.
    """
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    batch, seq_len, hidden = x.shape
    assert batch == 1 and seq_len in (4, 8, 16), f"Expected [1, 4/8/16, H], got {x.shape}"

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim
    assert key_heads % core_num == 0 and value_heads % core_num == 0

    key_heads_per_core = key_heads // core_num
    value_heads_per_core = value_heads // core_num
    value_heads_per_key = value_heads // key_heads
    key_head_start = core_id * key_heads_per_core
    value_head_start = core_id * value_heads_per_core
    local_key_width = key_heads_per_core * key_dim
    local_value_width = value_heads_per_core * value_dim
    slice_key = slice(key_head_start * key_dim, (key_head_start + key_heads_per_core) * key_dim)
    slice_value = slice(value_head_start * value_dim, (value_head_start + value_heads_per_core) * value_dim)
    slice_value_head = slice(value_head_start, value_head_start + value_heads_per_core)

    # Stage 1: Batch-wide once NVFP4 projections across all B rows.
    pre_attn = load_pre_attention_residual(x, residual_in, core_id, core_num, "gdn_bd_pre_attn", banks=layer_banks)
    x_scaled, x_rstd = prepare_projection_folded_rmsnorm(
        pre_attn, attn["input_norm_w"], input_norm_eps, banks=layer_banks
    )

    w_q, w_q_scale, w_q_scale2 = attn["w_q"], attn.get("w_q_scale"), attn.get("w_q_scale2")
    w_k, w_k_scale, w_k_scale2 = attn["w_k"], attn.get("w_k_scale"), attn.get("w_k_scale2")
    w_v, w_v_scale, w_v_scale2 = attn["w_v"], attn.get("w_v_scale"), attn.get("w_v_scale2")
    w_z, w_z_scale, w_z_scale2 = attn["w_z"], attn.get("w_z_scale"), attn.get("w_z_scale2")
    w_a, w_a_scale, w_a_scale2 = attn["w_a"], attn.get("w_a_scale"), attn.get("w_a_scale2")
    w_b, w_b_scale, w_b_scale2 = attn["w_b"], attn.get("w_b_scale"), attn.get("w_b_scale2")

    q_projected, k_projected = project_normed_pair(
        x_scaled, x_rstd,
        w_q[slice_key, :], slice_fc_scale(w_q_scale, slice_key), w_q_scale2,
        w_k[slice_key, :], slice_fc_scale(w_k_scale, slice_key), w_k_scale2,
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
        banks=layer_banks,
    )
    v_projected, z = project_normed_pair(
        x_scaled, x_rstd,
        w_v[slice_value, :], slice_fc_scale(w_v_scale, slice_value), w_v_scale2,
        w_z[slice_value, :], slice_fc_scale(w_z_scale, slice_value), w_z_scale2,
        ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
        mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
        mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
        nvfp4_ic_tile_width=1536,
        nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
        banks=layer_banks,
    )
    z = z.reshape(batch, seq_len, value_heads_per_core, value_dim)
    a = project_normed_input(
        x_scaled, x_rstd,
        w_a[slice_value_head, :], slice_fc_scale(w_a_scale, slice_value_head), w_a_scale2,
        GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
    )
    b = project_normed_input(
        x_scaled, x_rstd,
        w_b[slice_value_head, :], slice_fc_scale(w_b_scale, slice_value_head), w_b_scale2,
        GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
    )

    # Reshape projections to row-major [B, C] for per-request index_select.
    q_rows = q_projected.reshape(seq_len, local_key_width)
    k_rows = k_projected.reshape(seq_len, local_key_width)
    v_rows = v_projected.reshape(seq_len, local_value_width)
    a_rows = a.reshape(seq_len, value_heads_per_core)
    b_rows = b.reshape(seq_len, value_heads_per_core)

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(
        attn["a_log"], attn["dt_bias"], core_id, banks=layer_banks
    )
    a_log_local = a_log_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    dt_bias_local = dt_bias_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=key_dim**-0.5)

    slot_banks = frozenset((stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name for name in GDN_SLOT_FIELDS if name in stage[1])
    mamba_slots_ocm = load_tile(mamba_slots) if mamba_slots.memory_type == ax.MemoryType.DDR else mamba_slots
    req_stop = load_tile(request_count) if request_count.memory_type == ax.MemoryType.DDR else request_count
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    one = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)

    # Zero-initialized OCM output buffer [B, VHc, VD]; inactive rows stay 0.
    y_all = ax.dsl.zeros((seq_len, value_heads_per_core, value_dim), dtype=x.dtype)

    def req_body(req_idx, y_buf, blk_idx, slots_t, q_r, k_r, v_r, a_r, b_r):
        slot = gather_rows(slots_t, req_idx, dim=0)
        (_, req_attn, _), req_banks = block_layer(
            stage,
            blk_idx,
            input_banks,
            slot_index=slot,
            slot_banks=slot_banks,
            slot_blocks=slot_blocks,
        )
        qr = ax.dsl.index_select(q_r, req_idx, dim=0).reshape(1, 1, local_key_width)
        kr = ax.dsl.index_select(k_r, req_idx, dim=0).reshape(1, 1, local_key_width)
        vr = ax.dsl.index_select(v_r, req_idx, dim=0).reshape(1, 1, local_value_width)
        ar = ax.dsl.index_select(a_r, req_idx, dim=0).reshape(value_heads_per_core, 1, 1)
        br = ax.dsl.index_select(b_r, req_idx, dim=0).reshape(value_heads_per_core, 1, 1)

        qc, _ = stateful_causal_depthwise_conv1d_silu(
            qr,
            req_attn["w_q_conv"][slice_key, :],
            req_attn["q_conv_state_in"][:, :, slice_key],
            req_attn["q_conv_state_in"][:, :, slice_key],
            conv_size,
            "gdn_bd_q",
            banks=req_banks,
        )
        kc, _ = stateful_causal_depthwise_conv1d_silu(
            kr,
            req_attn["w_k_conv"][slice_key, :],
            req_attn["k_conv_state_in"][:, :, slice_key],
            req_attn["k_conv_state_in"][:, :, slice_key],
            conv_size,
            "gdn_bd_k",
            banks=req_banks,
        )
        vc, _ = stateful_causal_depthwise_conv1d_silu(
            vr,
            req_attn["w_v_conv"][slice_value, :],
            req_attn["v_conv_state_in"][:, :, slice_value],
            req_attn["v_conv_state_in"][:, :, slice_value],
            conv_size,
            "gdn_bd_v",
            banks=req_banks,
        )

        q_tok = ax.dsl.mul(
            l2norm_lastdim(qc.reshape(1, 1, key_heads_per_core, key_dim)),
            q_scale,
            output_dtype=x.dtype,
        )
        k_tok = l2norm_lastdim(kc.reshape(1, 1, key_heads_per_core, key_dim))
        q_tok = ax.dsl.expand(
            q_tok.reshape(key_heads_per_core, 1, key_dim),
            shape=(key_heads_per_core, value_heads_per_key, key_dim),
        ).reshape(value_heads_per_core, 1, key_dim)
        k_tok = ax.dsl.expand(
            k_tok.reshape(key_heads_per_core, 1, key_dim),
            shape=(key_heads_per_core, value_heads_per_key, key_dim),
        ).reshape(value_heads_per_core, 1, key_dim)

        g_tok, beta_tok = gdn_gate(ar, br, a_log_local, dt_bias_local)
        st = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
            value_heads_per_core, key_dim, value_dim
        )
        yr, next_st = gdn_recurrent_step(
            q_tok,
            k_tok,
            vc.reshape(value_heads_per_core, 1, value_dim),
            g_tok,
            beta_tok,
            st,
            x.dtype,
        )
        store_tile(
            next_st.reshape(1, value_heads_per_core, key_dim, value_dim),
            r=req_attn["state_in"][:, slice_value_head, :, :],
            banks=req_banks,
        )
        select_scatter_add(yr.reshape(1, value_heads_per_core, value_dim), req_idx, dim=0, r=y_buf)
        return (y_buf, blk_idx, slots_t, q_r, k_r, v_r, a_r, b_r)

    (y_all, *_) = ax.dsl.range(
        ax.dsl.zeros((1,), dtype=ax.int32),
        zero,
        req_stop,
        one,
        req_body,
        y_all,
        block_index,
        mamba_slots_ocm,
        q_rows,
        k_rows,
        v_rows,
        a_rows,
        b_rows,
        unroll_factor=1,
    )

    # Stage 3: Batch-wide once Gated RMSNorm + w_o + residual across all B rows.
    core_outputs = y_all.reshape(batch, seq_len, value_heads_per_core, value_dim)
    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim)
    normed = gdn_rmsnorm(core_outputs, o_norm_scale, eps=o_norm_eps, output_dtype=ax.fp32)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype)
    store_row_parallel_o_proj_residual_nmc(
        normed.reshape(batch * seq_len, local_value_width),
        attn["w_o"],
        attn.get("w_o_scale"),
        attn.get("w_o_scale2"),
        pre_attn,
        output,
        residual_out,
        slice_value,
        core_id,
        core_num,
        name_prefix="gdn_bd",
        ic_tile=512 if is_nvfp4_weight(attn["w_o"]) else None,
        banks=layer_banks,
    )


def flash_attn_batch_decode_impl(
    x,
    *,
    position_ids,
    request_count,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    paged_kv_cache,
    attn,
    output,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
):
    """Multi-request 1-token-per-request FP8 split-KV GQA with shared NVFP4 projections."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch_size, query_len, hidden_dim = x.shape
    assert batch_size == 1 and query_len in (4, 8, 16)
    head_dim = paged_kv_cache.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    w_q = attn["w_q"]
    w_k = attn["w_k"]
    w_v = attn["w_v"]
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

    query_rows_per_core = query_len // core_count
    query_row_slice = (
        slice(None),
        slice(core_id * query_rows_per_core, (core_id + 1) * query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    # Stage 1: Batch-wide once RMSNorm + Q/Gate/K/V NVFP4 projections + QK-Norm + M-RoPE.
    shared_output, shared_x_scaled, shared_x_rms = prepare_shared_projection_input(
        x, attn["w_norm_attn"], query_row_slice, None, None, None, output, banks=banks
    )
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        (q_head_start + q_heads_per_core) * q_gate_row_factor * head_dim,
    )
    kv_dim_slice = slice(kv_head_start * head_dim, (kv_head_start + kv_heads_per_core) * head_dim)

    q_norm_w = load_tile(attn["w_norm_q"], banks=banks)
    k_norm_w = load_tile(attn["w_norm_k"], banks=banks)
    pos_ocm = load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    indptr_ocm = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    indices_ocm = load_tile(indices, banks=banks) if indices.memory_type == ax.MemoryType.DDR else indices
    vlen_ocm = load_tile(valid_kv_len, banks=banks) if valid_kv_len.memory_type == ax.MemoryType.DDR else valid_kv_len
    req_stop = load_tile(request_count) if request_count.memory_type == ax.MemoryType.DDR else request_count

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"),
        attn.get("sin"),
        pos_ocm,
        query_len,
        mrope_section,
        mrope_interleaved,
        has_mrope,
        attn.get("cos_sin_cache"),
        banks=banks,
    )

    projected_q_gate = project_component(
        shared_x_scaled,
        shared_x_rms,
        w_q,
        attn.get("w_scale_q"),
        attn.get("w_scale2_q"),
        q_gate_dim_slice.start,
        q_gate_dim_slice.stop - q_gate_dim_slice.start,
        query_len,
        "q_gate" if attn_output_gate else "q",
        banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    if shared_kv_projection:
        shared_k = [
            ax.dsl.create_tensor((query_len, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"bd_shared_k_{h}")
            for h in range(kv_head_count)
        ]
        shared_v = [
            ax.dsl.create_tensor((query_len, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"bd_shared_v_{h}")
            for h in range(kv_head_count)
        ]
        if pair_rank == 0:
            project_component(
                shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
                kv_dim_slice.start, head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "k",
                banks=banks, r=shared_k[kv_head_start],
            )
            project_component(
                shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
                kv_dim_slice.start, head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "v",
                banks=banks, r=shared_v[kv_head_start],
            )
        for t in (*shared_k, *shared_v):
            axd.pub(t)
        for t in (*shared_k, *shared_v):
            axd.sub(t)
        projected_k = shared_k[kv_head_start]
        v = shared_v[kv_head_start]
    else:
        projected_k = project_component(
            shared_x_scaled, shared_x_rms, w_k, attn.get("w_scale_k"), attn.get("w_scale2_k"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "k",
            banks=banks,
        ).reshape(query_len, kv_heads_per_core, head_dim)
        v = project_component(
            shared_x_scaled, shared_x_rms, w_v, attn.get("w_scale_v"), attn.get("w_scale2_v"),
            kv_dim_slice.start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, query_len), "v",
            banks=banks,
        ).reshape(query_len, kv_heads_per_core, head_dim)

    normalized_k = attn_rmsnorm(projected_k.reshape(query_len, kv_heads_per_core, head_dim), k_norm_w)
    normalized_q = attn_rmsnorm(projected_q, q_norm_w)
    k = ax.dsl.create_tensor(normalized_k.shape, dtype=ax.bf16, name="bd_k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)
    q = ax.dsl.create_tensor(normalized_q.shape, dtype=ax.bf16, name="bd_q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)

    # Stage 2: Symmetric per-request 1-token FP8 Paged Attention (before writing new K/V!).
    attn_all = ax.dsl.zeros((query_len, q_heads_per_core, head_dim), dtype=x.dtype)
    zero = ax.dsl.zeros((1,), dtype=ax.int32)
    one = ax.dsl.full((1,), dtype=ax.int32, fill_value=1)

    def attn_req_body(req_idx, out_buf, q_t, k_t, v_t, indptr_t, indices_t, vlen_t):
        p_start_raw = gather_rows(indptr_t, req_idx, dim=0)
        p_end = gather_rows(indptr_t, ax.dsl.add(req_idx, one, output_dtype=ax.int32), dim=0)
        p_count = ax.dsl.sub(p_end, p_start_raw, output_dtype=ax.int32)
        p_start = ax.dsl.create_tensor((1,), dtype=ax.int32)
        ax.dsl.move(x=p_start_raw, r=p_start)
        vlen_r = gather_rows(vlen_t, req_idx, dim=0)

        qr = ax.dsl.index_select(q_t, req_idx, dim=0).reshape(q_heads_per_core, head_dim)
        kr = ax.dsl.index_select(k_t, req_idx, dim=0).reshape(kv_heads_per_core, head_dim)
        vr = ax.dsl.index_select(v_t, req_idx, dim=0).reshape(kv_heads_per_core, head_dim)
        req_out = ax.dsl.create_tensor((1, q_heads_per_core, head_dim), dtype=x.dtype)
        paged_attention(
            qr,
            paged_kv_cache,
            indices_t,
            p_start,
            p_count,
            kr,
            vr,
            req_out,
            _KV_PAGE_SIZE,
            kv_head_start,
            ax.fp32,
            vlen_r,
            banks=banks,
        )
        select_scatter_add(req_out, req_idx, dim=0, r=out_buf)
        return (out_buf, q_t, k_t, v_t, indptr_t, indices_t, vlen_t)

    (attn_all, *_) = ax.dsl.range(
        ax.dsl.zeros((1,), dtype=ax.int32),
        zero,
        req_stop,
        one,
        attn_req_body,
        attn_all,
        q,
        k,
        v,
        indptr_ocm,
        indices_ocm,
        vlen_ocm,
        unroll_factor=1,
    )

    # Store all request_count new K/V tokens AFTER reading history (zero write-read hazard!).
    if not shared_kv_projection or pair_rank == 0:
        store_paged_kv(k, paged_kv_cache, cache_location, 0, kv_head_start, banks=banks, valid_tokens=request_count)
        store_paged_kv(v, paged_kv_cache, cache_location, 1, kv_head_start, banks=banks, valid_tokens=request_count)

    if gate is not None:
        attn_all = ax.dsl.mul(attn_all, ax.dsl.sigmoid(gate, output_dtype=ax.fp32), output_dtype=x.dtype)

    # Stage 3: Batch-wide once w_o NVFP4 projection + NMC residual add.
    attn_flat = attn_all.reshape(query_len, q_heads_per_core * head_dim)
    project_attention_output(
        attn_flat,
        attn["w_o"],
        attn.get("w_scale_o"),
        attn.get("w_scale2_o"),
        shared_output,
        output.dtype,
        core_id,
        core_count,
        q_head_start * head_dim,
        hidden_dim_per_core,
        banks=banks,
    )
    axd.pub(shared_output)
    axd.sub(shared_output)
    store_tile(shared_output[query_row_slice], r=output[query_row_slice], banks=banks)


@ax.builder(run_mode=RUN_MODE)
def batch_decode_qwen36_blocks(
    # Runtime batch inputs (B in {8, 16}, 1 token per concurrent request).
    x,
    *,
    position_ids,
    request_count,
    mamba_slots,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    # Slot-major GDN state pools: [MAX_SLOTS * 30, 1, ...].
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
    # Split FP8 KV pools (10 full-attention layers, matching official 256K package) or unified kv_pool.
    kv_pool=None,
    b3_kv0=None, b3_kv1=None, b3_kv2=None, b3_kv3=None, b3_kv4=None,
    b3_kv5=None, b3_kv6=None, b3_kv7=None, b3_kv8=None, b3_kv9=None,
    # 184 identical weight banks (shared zero-copy with decode/prefill/verify_dflash!).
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
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate,
    b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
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
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate,
    b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b3_attn_w_norm_attn,
    b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q=None,
    b3_attn_w_norm_q=None,
    b3_attn_w_k=None, b3_attn_w_scale_k=None, b3_attn_w_scale2_k=None, b3_attn_w_zeropoint_k=None,
    b3_attn_w_norm_k=None,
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
    # Ping-pong DDR workspace [B, 2048] BF16.
    output,
    # Static compile-time layout config.
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows in (4, 8, 16) and hidden_size % cores == 0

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

    def block_body(block, kv_override=None):
        for phase, stage in enumerate(stages):
            (kv, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_batch_decode_impl(
                    x.reshape(1, rows, hidden_size),
                    residual_in=None,
                    request_count=request_count,
                    mamba_slots=mamba_slots,
                    stage=stage,
                    block_index=block,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                )
            else:
                kv_use = kv_override if kv_override is not None else kv
                flash_attn_batch_decode_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    request_count=request_count,
                    indptr=indptr,
                    indices=indices,
                    valid_kv_len=valid_kv_len,
                    cache_location=cache_location,
                    paged_kv_cache=kv_use,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    banks=layer_banks,
                    mrope_section=mrope_section,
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
                valid_tokens=request_count,
                banks=layer_banks,
                **mlp_fused,
            )
            axd.pub(x)
            axd.sub(x)

    if len(b3_kvs) > 0:
        assert len(b3_kvs) == blocks, f"Expected {blocks} split b3_kv tensors, got {len(b3_kvs)}"
        for bi in range(blocks):
            block_body(ax.dsl.full((1,), ax.int32, bi), kv_override=b3_kvs[bi])
    else:
        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        st0 = ax.dsl.zeros((1,), ax.int32)
        def _loop(blk, st):
            block_body(blk)
            return (st,)
        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, _loop, st0, unroll_factor=1)

    return x
