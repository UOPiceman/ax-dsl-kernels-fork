"""40-layer fused 2-slot x 8-token Qwen3.6-35B-A3B multi-concurrency DFlash verify kernel.

Isolated in ax-dsl-kernels/models/qwen36_35b_a3b/kernels/:
- Reuses upstream ax_kernels.models.weights (block_stages, block_layer with slot_index) and
  ax_kernels.models.bank_access without modifying ax-kernels.
- Shares 100% of b0_*..b3_* weight banks, SLOT_ST[0..3], b3_kv0..9, and per-slot delta/snap/tap
  layouts with sgl35_decode / verify_dflash_t8 (zero CPU buffer copies, zero extra weight CMM).
- Reads NVFP4 GDN/GQA projections and EP-4 deduplicated MoE weights ONCE across both slots (16 rows),
  while updating each slot's GDN state (fused nprev prologue), conv snapshots, FP8 paged KV, and
  DFlash taps independently.
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, store_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.gdn_verify import (
    GDN_MXFP4_DECODE_IC_TILE_WIDTH,
    GDN_MXFP8_DECODE_IC_TILE_WIDTH,
    GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
    GDN_NVFP4_PROJECTION_TILE_WIDTH,
    gdn_gate,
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
    small_matmul_fp32,
    store_row_parallel_o_proj_residual_nmc,
    verify_causal_depthwise_conv1d_silu,
)
from kernels.flash_attn_fp8 import (
    _KV_PROJECTION_TOKEN_TILE,
    _shared_kv_query_head_range,
    gather_rope_cos_sin,
    paged_flash_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm as attn_rmsnorm,
    rope_impl,
    store_paged_kv,
)
from kernels.moe_v2_hw_safe import moe_experts


def gdn_verify_multi_impl(
    x,
    *,
    mamba_slots,
    nprev,
    pu_list,
    pk_list,
    pg_list,
    du_list,
    dk_list,
    dg_list,
    cqsnap_list,
    cksnap_list,
    cvsnap_list,
    stage,
    block_index,
    phase,
    input_banks,
    slot_blocks,
    output,
    residual_out,
    conv_size=4,
    input_norm_eps=1e-6,
    o_norm_eps=1e-6,
):
    """Multi-slot GDN verify: shared Stage-1/3 NVFP4 projections across S*T rows + per-slot WY verify."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    batch, total_len, hidden = x.shape
    num_slots = len(pu_list)
    slot_tokens = total_len // num_slots
    assert batch == 1 and total_len == num_slots * slot_tokens

    (_, attn, _), layer_banks = block_layer(stage, block_index, input_banks)
    state_in = attn["state_in"]
    w_q_conv = attn["w_q_conv"]
    value_heads = state_in.shape[1]
    key_dim = state_in.shape[2]
    value_dim = state_in.shape[3]
    key_heads = w_q_conv.shape[0] // key_dim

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

    # Stage 1: Single NVFP4 weight read across all S*T rows.
    pre_attn = load_pre_attention_residual(x, None, core_id, core_num, "gdn_vm_pre_attn", banks=layer_banks)
    x_scaled, x_rstd = prepare_projection_folded_rmsnorm(
        pre_attn, attn["input_norm_w"], input_norm_eps, banks=layer_banks
    )

    if attn.get("w_q_scale") is None:
        local_pre_width = 2 * local_key_width + 2 * local_value_width + 2 * value_heads_per_core
        pre_slice = slice(core_id * local_pre_width, (core_id + 1) * local_pre_width)
        q_proj, k_proj, v_proj, z, a_all, b_all = project_normed_inputs_unscaled(
            x_scaled,
            x_rstd,
            attn["w_pre"][pre_slice, :],
            (local_key_width, local_key_width, local_value_width, local_value_width,
             value_heads_per_core, value_heads_per_core),
            banks=layer_banks,
        )
        z = z.reshape(1, total_len, value_heads_per_core, value_dim)
    else:
        q_proj, k_proj = project_normed_pair(
            x_scaled, x_rstd,
            attn["w_q"][slice_key, :], slice_fc_scale(attn["w_q_scale"], slice_key), attn["w_q_scale2"],
            attn["w_k"][slice_key, :], slice_fc_scale(attn["w_k_scale"], slice_key), attn["w_k_scale2"],
            ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
            mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
            mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
            nvfp4_ic_tile_width=1536,
            nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
            banks=layer_banks,
        )
        v_proj, z = project_normed_pair(
            x_scaled, x_rstd,
            attn["w_v"][slice_value, :], slice_fc_scale(attn["w_v_scale"], slice_value), attn["w_v_scale2"],
            attn["w_z"][slice_value, :], slice_fc_scale(attn["w_z_scale"], slice_value), attn["w_z_scale2"],
            ic_tile_width=GDN_MXFP4_DECODE_IC_TILE_WIDTH,
            mxfp4_oc_tile_width=GDN_NVFP4_BASELINE_PROJECTION_TILE_WIDTH,
            mxfp8_ic_tile_width=GDN_MXFP8_DECODE_IC_TILE_WIDTH,
            nvfp4_ic_tile_width=1536,
            nvfp4_oc_tile_width=GDN_NVFP4_PROJECTION_TILE_WIDTH,
            banks=layer_banks,
        )
        z = z.reshape(1, total_len, value_heads_per_core, value_dim)
        a_all = project_normed_input(
            x_scaled, x_rstd,
            attn["w_a"][slice_value_head, :], slice_fc_scale(attn["w_a_scale"], slice_value_head), attn["w_a_scale2"],
            GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
        )
        b_all = project_normed_input(
            x_scaled, x_rstd,
            attn["w_b"][slice_value_head, :], slice_fc_scale(attn["w_b_scale"], slice_value_head), attn["w_b_scale2"],
            GDN_NVFP4_PROJECTION_TILE_WIDTH, banks=layer_banks,
        )

    a_log_shared, dt_bias_shared = load_shared_gate_parameters(attn["a_log"], attn["dt_bias"], core_id, banks=layer_banks)
    a_log_h = a_log_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    dt_bias_h = dt_bias_shared[slice_value_head].reshape(value_heads_per_core, 1, 1)
    q_scale = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=key_dim**-0.5)
    slots_ocm = load_tile(mamba_slots)
    nprev_ocm = load_tile(nprev)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)

    strict_lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=-1)
    lower_np = np.tril(np.ones((slot_tokens, slot_tokens), dtype=np.float32), k=0)
    upper_neg_strict_np = np.where(strict_lower_np > 0, 0.0, -1e9).astype(np.float32)
    upper_neg_lower_np = np.where(lower_np > 0, 0.0, -1e9).astype(np.float32)

    slot_banks = frozenset(
        (stage[1][name][0] if isinstance(stage[1][name], tuple) else stage[1][name]).name
        for name in ("state_in", "q_conv_state_in", "k_conv_state_in", "v_conv_state_in")
        if name in stage[1]
    )

    # Stage 2: Per-slot Conv1D snapshot + fused nprev prologue + WY-chunked T=8 recurrence.
    slot_outputs = []
    for s in range(num_slots):
        rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
        s_idx = ax.dsl.full((1,), ax.int32, s)
        slot_idx = ax.dsl.index_select(slots_ocm, s_idx, dim=0)
        nprev_s = ax.dsl.index_select(nprev_ocm, s_idx, dim=0)
        (_, req_attn, _), req_banks = block_layer(
            stage, block_index, input_banks,
            slot_index=slot_idx, slot_banks=slot_banks, slot_blocks=slot_blocks,
        )
        pu_b, pk_b, pg_b = pu_list[s], pk_list[s], pg_list[s]
        du_b, dk_b, dg_b = du_list[s], dk_list[s], dg_list[s]
        cq_b, ck_b, cv_b = cqsnap_list[s], cksnap_list[s], cvsnap_list[s]
        for btensor in (du_b, dk_b, dg_b, pu_b, pk_b, pg_b, cq_b, ck_b, cv_b):
            b_rows = btensor.shape_size // btensor.shape[0] // btensor.shape[-1]
            req_banks[btensor.name] = (btensor, (block_index, 3 * b_rows, phase * b_rows))

        pu_in = pu_b[0:1].reshape(*pu_b.shape[1:])
        pk_in = pk_b[0:1].reshape(*pk_b.shape[1:])
        pg_in = pg_b[0:1].reshape(*pg_b.shape[1:])
        du_out = du_b[0:1].reshape(*du_b.shape[1:])
        dk_out = dk_b[0:1].reshape(*dk_b.shape[1:])
        dg_out = dg_b[0:1].reshape(*dg_b.shape[1:])
        cq_out = cq_b[0:1].reshape(*cq_b.shape[1:])
        ck_out = ck_b[0:1].reshape(*ck_b.shape[1:])
        cv_out = cv_b[0:1].reshape(*cv_b.shape[1:])

        cq_slice = cq_out[:, slice_key] if len(cq_out.shape) == 2 else cq_out[:, :, slice_key]
        ck_slice = ck_out[:, slice_key] if len(ck_out.shape) == 2 else ck_out[:, :, slice_key]
        cv_slice = cv_out[:, slice_value] if len(cv_out.shape) == 2 else cv_out[:, :, slice_value]
        q_s = verify_causal_depthwise_conv1d_silu(
            q_proj[:, rs, :], req_attn["w_q_conv"][slice_key, :],
            req_attn["q_conv_state_in"][:, :, slice_key], cq_slice,
            conv_size, f"gdn_vm_q_{s}", banks=req_banks,
        ).reshape(slot_tokens, key_heads_per_core, key_dim)
        k_s = verify_causal_depthwise_conv1d_silu(
            k_proj[:, rs, :], req_attn["w_k_conv"][slice_key, :],
            req_attn["k_conv_state_in"][:, :, slice_key], ck_slice,
            conv_size, f"gdn_vm_k_{s}", banks=req_banks,
        ).reshape(slot_tokens, key_heads_per_core, key_dim)
        v_s = verify_causal_depthwise_conv1d_silu(
            v_proj[:, rs, :], req_attn["w_v_conv"][slice_value, :],
            req_attn["v_conv_state_in"][:, :, slice_value], cv_slice,
            conv_size, f"gdn_vm_v_{s}", banks=req_banks,
        ).reshape(slot_tokens, value_heads_per_core, value_dim)

        q_norm = ax.dsl.mul(l2norm_lastdim(q_s), q_scale, output_dtype=x.dtype)
        k_norm = l2norm_lastdim(k_s)

        state = load_tile(req_attn["state_in"][:, slice_value_head, :, :], banks=req_banks).reshape(
            value_heads_per_core, key_dim, value_dim
        )

        def prologue_step(pi, st):
            pu_t = gather_rows(pu_in[:, slice_value_head, :].reshape(-1, value_heads_per_core * value_dim), pi, dim=0, banks=req_banks).reshape(value_heads_per_core, 1, value_dim)
            pk_t = gather_rows(pk_in[:, slice_value_head, :].reshape(-1, value_heads_per_core * key_dim), pi, dim=0, banks=req_banks).reshape(value_heads_per_core, key_dim, 1)
            pg_t = gather_rows(pg_in[:, slice_value_head].reshape(-1, value_heads_per_core), pi, dim=0, banks=req_banks).reshape(value_heads_per_core, 1, 1)
            st = ax.dsl.mul(ax.dsl.exp(pg_t, output_dtype=ax.fp32), st, output_dtype=ax.fp32)
            st = ax.dsl.add(st, ax.dsl.mul(pk_t, pu_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
            return (st,)

        (state,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, nprev_s, one, prologue_step, state, unroll_factor=1)
        store_tile(
            state.reshape(1, value_heads_per_core, key_dim, value_dim),
            r=req_attn["state_in"][:, slice_value_head, :, :],
            banks=req_banks,
        )

        a_h = ax.dsl.transpose(a_all[:, rs, :].reshape(slot_tokens, value_heads_per_core), perm=(1, 0)).reshape(value_heads_per_core, slot_tokens, 1)
        b_h = ax.dsl.transpose(b_all[:, rs, :].reshape(slot_tokens, value_heads_per_core), perm=(1, 0)).reshape(value_heads_per_core, slot_tokens, 1)
        g_all, beta_all = gdn_gate(a_h, b_h, a_log_h, dt_bias_h)

        q_exp = ax.dsl.expand(
            q_norm.reshape(slot_tokens, key_heads_per_core, 1, key_dim),
            shape=(slot_tokens, key_heads_per_core, value_heads_per_key, key_dim),
        ).reshape(slot_tokens, value_heads_per_core, key_dim)
        k_exp = ax.dsl.expand(
            k_norm.reshape(slot_tokens, key_heads_per_core, 1, key_dim),
            shape=(slot_tokens, key_heads_per_core, value_heads_per_key, key_dim),
        ).reshape(slot_tokens, value_heads_per_core, key_dim)
        q_h = ax.dsl.transpose(q_exp, perm=(1, 0, 2))
        k_h = ax.dsl.transpose(k_exp, perm=(1, 0, 2))
        v_h = ax.dsl.transpose(v_s, perm=(1, 0, 2))

        g_2d = g_all.reshape(value_heads_per_core, slot_tokens)
        g_cum = ax.dsl.cumsum(g_2d, dim=1, output_dtype=ax.fp32)
        exp_g_cum = ax.dsl.exp(g_cum, output_dtype=ax.fp32).reshape(value_heads_per_core, slot_tokens, 1)

        state_bf16 = ax.dsl.cast(state, dtype=ax.bf16)
        b0_scaled = ax.dsl.mul(ax.dsl.matmul(k_h, state_bf16, output_dtype=ax.fp32), exp_g_cum, output_dtype=ax.fp32)
        q0_scaled = ax.dsl.mul(ax.dsl.matmul(q_h, state_bf16, output_dtype=ax.fp32), exp_g_cum, output_dtype=ax.fp32)

        g_diff = ax.dsl.sub(
            g_cum.reshape(value_heads_per_core, slot_tokens, 1),
            g_cum.reshape(value_heads_per_core, 1, slot_tokens),
            output_dtype=ax.fp32,
        )
        m_decay = ax.dsl.mul(
            ax.dsl.exp(ax.dsl.add(g_diff, ax.dsl.from_numpy(upper_neg_strict_np), output_dtype=ax.fp32), output_dtype=ax.fp32),
            ax.dsl.from_numpy(strict_lower_np),
            output_dtype=ax.fp32,
        )
        c_decay = ax.dsl.mul(
            ax.dsl.exp(ax.dsl.add(g_diff, ax.dsl.from_numpy(upper_neg_lower_np), output_dtype=ax.fp32), output_dtype=ax.fp32),
            ax.dsl.from_numpy(lower_np),
            output_dtype=ax.fp32,
        )
        kk_mat = ax.dsl.matmul(k_h, k_h, transposed=True, output_dtype=ax.fp32)
        qk_mat = ax.dsl.matmul(q_h, k_h, transposed=True, output_dtype=ax.fp32)
        m_mat = ax.dsl.mul(kk_mat, m_decay, output_dtype=ax.fp32)
        c_mat = ax.dsl.mul(qk_mat, c_decay, output_dtype=ax.fp32)

        rhs = ax.dsl.sub(ax.dsl.cast(v_h, dtype=ax.fp32), b0_scaled, output_dtype=ax.fp32)
        u_rows = []
        for t in range(slot_tokens):
            rhs_t = rhs[:, t : t + 1, :]
            if t > 0:
                u_prev = ax.dsl.concat(*u_rows, dim=1) if t > 1 else u_rows[0]
                m_row = m_mat[:, t : t + 1, :t].reshape(value_heads_per_core, t, 1)
                pred_t = ax.dsl.sum(ax.dsl.mul(m_row, u_prev, output_dtype=ax.fp32), dim=1, keepdim=True, output_dtype=ax.fp32)
                rhs_t = ax.dsl.sub(rhs_t, pred_t, output_dtype=ax.fp32)
            u_rows.append(ax.dsl.mul(rhs_t, beta_all[:, t : t + 1, :], output_dtype=ax.fp32))

        u_all = ax.dsl.concat(*u_rows, dim=1)
        o_intra = small_matmul_fp32(c_mat, u_all)
        o_h = ax.dsl.add(q0_scaled, o_intra, output_dtype=x.dtype)
        slot_outputs.append(ax.dsl.transpose(o_h, perm=(1, 0, 2)).reshape(1, slot_tokens, value_heads_per_core, value_dim))

        store_tile(ax.dsl.transpose(u_all, perm=(1, 0, 2)), r=du_out[:, slice_value_head, :], banks=req_banks)
        store_tile(k_exp, r=dk_out[:, slice_value_head, :], banks=req_banks)
        store_tile(ax.dsl.transpose(g_2d, perm=(1, 0)), r=dg_out[:, slice_value_head], banks=req_banks)

    # Stage 3: Single NVFP4 w_o + Gated RMSNorm + residual across all S*T rows.
    core_outputs = ax.dsl.concat(*slot_outputs, dim=1)
    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim)
    normed = gdn_rmsnorm(core_outputs, o_norm_scale, eps=o_norm_eps, output_dtype=ax.fp32)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype)
    store_row_parallel_o_proj_residual_nmc(
        normed.reshape(total_len, local_value_width),
        attn["w_o"],
        attn.get("w_o_scale"),
        attn.get("w_o_scale2"),
        pre_attn,
        output,
        residual_out,
        slice_value,
        core_id,
        core_num,
        name_prefix="gdn_vm",
        ic_tile=512 if is_nvfp4_weight(attn["w_o"]) else None,
        banks=layer_banks,
    )
    return output


def flash_attn_verify_multi_impl(
    x,
    *,
    position_ids,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    paged_kv_cache,
    attn,
    output,
    num_slots,
    banks,
    mrope_section=(11, 11, 10),
    mrope_interleaved=True,
    partial_rotary_factor=0.25,
    attn_output_gate=True,
    apply_qk_norm=True,
):
    """Multi-slot FP8 split-KV causal verify: shared Stage-1/3 projections + per-slot paged flash attention."""
    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    batch, query_len, hidden_dim = x.shape
    slot_tokens = query_len // num_slots
    assert batch == 1 and query_len == num_slots * slot_tokens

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

    query_rows_per_core = query_len // core_count
    query_row_slice = (
        slice(None),
        slice(core_id * query_rows_per_core, (core_id + 1) * query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    # Stage 1: Single NVFP4 Q/Gate/K/V read + QK-Norm + M-RoPE + FP8 KV store across all S*T rows.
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

    rope_cos, rope_sin = gather_rope_cos_sin(
        attn.get("cos"), attn.get("sin"), pos_ocm, query_len,
        mrope_section, mrope_interleaved, has_mrope, attn.get("cos_sin_cache"), banks=banks,
    )
    projected_q_gate = project_component(
        shared_x_scaled, shared_x_rms, w_q, attn.get("w_scale_q"), attn.get("w_scale2_q"),
        q_gate_dim_slice.start, q_gate_dim_slice.stop - q_gate_dim_slice.start,
        query_len, "q_gate" if attn_output_gate else "q", banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    if shared_kv_projection:
        shared_k = [ax.dsl.create_tensor((query_len, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"vm_sk_{h}") for h in range(kv_head_count)]
        shared_v = [ax.dsl.create_tensor((query_len, 1, head_dim), x.dtype, ax.MemoryType.SHARED_OCM, name=f"vm_sv_{h}") for h in range(kv_head_count)]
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
        projected_k = shared_k[kv_head_start].reshape(query_len, kv_heads_per_core, head_dim)
        v = shared_v[kv_head_start].reshape(query_len, kv_heads_per_core, head_dim)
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

    normalized_k = attn_rmsnorm(projected_k, k_norm_w) if apply_qk_norm else projected_k
    normalized_q = attn_rmsnorm(projected_q, q_norm_w) if apply_qk_norm else ax.dsl.mul(projected_q, q_norm_w, output_dtype=projected_q.dtype)
    k = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="vm_k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)
    q = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="vm_q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)

    if not shared_kv_projection or pair_rank == 0:
        store_paged_kv(k, paged_kv_cache, cache_location, 0, kv_head_start, banks=banks)
        store_paged_kv(v, paged_kv_cache, cache_location, 1, kv_head_start, banks=banks)

    # Stage 2: Per-slot paged FlashAttention (isolated history + causal intra-slot attention).
    slot_attns = []
    for s in range(num_slots):
        rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
        s_idx = ax.dsl.full((1,), ax.int32, s)
        s_next = ax.dsl.full((1,), ax.int32, s + 1)
        page_start_s = ax.dsl.index_select(indptr_ocm, s_idx, dim=0)
        page_end_s = ax.dsl.index_select(indptr_ocm, s_next, dim=0)
        history_pages_s = ax.dsl.sub(page_end_s, page_start_s, output_dtype=ax.int32)
        vlen_s = ax.dsl.index_select(vlen_ocm, s_idx, dim=0)
        attn_s = paged_flash_attention(
            q[rs], k[rs], v[rs],
            paged_kv_cache, indices_ocm, page_start_s, history_pages_s,
            kv_head_start, banks=banks, is_causal=True, valid_kv_len=vlen_s,
        )
        slot_attns.append(attn_s)

    # Stage 3: Single NVFP4 w_o + gate + residual across all S*T rows.
    local_attention_heads = ax.dsl.concat(*slot_attns, dim=0)
    if gate is not None:
        gate = ax.dsl.sigmoid(gate, output_dtype=x.dtype).reshape(query_len, q_heads_per_core * head_dim)
        ax.dsl.mul(local_attention_heads, gate, r=local_attention_heads, output_dtype=x.dtype)

    project_attention_output(
        local_attention_heads,
        attn["w_o"], attn.get("w_scale_o"), attn.get("w_scale2_o"),
        shared_output, output.dtype, core_id, core_count,
        q_head_start * head_dim, hidden_dim_per_core, banks=banks,
    )
    axd.pub(shared_output)
    axd.sub(shared_output)
    store_tile(x=shared_output[query_row_slice], r=output[query_row_slice], banks=banks)
    return output



def _verify_qwen36_dflash_multi_body(
    num_slots,
    x,
    *,
    position_ids,
    mamba_slots,
    nprev,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    pu_list, pk_list, pg_list,
    du_list, dk_list, dg_list,
    cqsnap_list, cksnap_list, cvsnap_list,
    dflash_tap_slot,
    dflash_taps_list,
    kv_pool,
    b3_kvs,
    weights,
    output,
    layout,
    mrope_section=(11, 11, 10),
):
    rows, hidden_size = x.shape
    slot_tokens = rows // num_slots
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == num_slots * 8 and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    banks = dict(weights)
    if kv_pool is not None:
        banks["kv_pool"] = kv_pool
    input_banks = {value.name: value for value in banks.values()}
    stages = block_stages(layout, banks)
    blocks = stages[0][2]["input_norm_w"].shape[0]

    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    four = ax.dsl.full((1,), ax.int32, 4)

    def block_body(block, kv_override=None):
        for phase, stage in enumerate(stages):
            (kv, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_verify_multi_impl(
                    x.reshape(1, rows, hidden_size),
                    mamba_slots=mamba_slots,
                    nprev=nprev,
                    pu_list=pu_list, pk_list=pk_list, pg_list=pg_list,
                    du_list=du_list, dk_list=dk_list, dg_list=dg_list,
                    cqsnap_list=cqsnap_list, cksnap_list=cksnap_list, cvsnap_list=cvsnap_list,
                    stage=stage,
                    block_index=block,
                    phase=phase,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                )
            else:
                kv_use = kv_override if kv_override is not None else kv
                flash_attn_verify_multi_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    indptr=indptr,
                    indices=indices,
                    valid_kv_len=valid_kv_len,
                    cache_location=cache_location,
                    paged_kv_cache=kv_use,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    num_slots=num_slots,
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
                banks=layer_banks,
                **mlp_fused,
            )
            axd.pub(x)
            axd.sub(x)

            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(ax.dsl.mul(block, four), ax.dsl.full((1,), ax.int32, phase))
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            for s_idx in range(num_slots):
                r0 = s_idx * slot_tokens
                ax.dsl.select_scatter(
                    hidden_shard[r0 : r0 + slot_tokens, :].reshape(1, slot_tokens, width),
                    slot, dim=0, r=dflash_taps_list[s_idx][:, :, owned],
                )

    if b3_kvs:
        assert len(b3_kvs) == blocks
        for b_idx in range(blocks):
            block_body(ax.dsl.full((1,), ax.int32, b_idx), kv_override=b3_kvs[b_idx])
    else:
        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        st0 = ax.dsl.zeros((1,), ax.int32)
        def _loop(blk, st):
            block_body(blk)
            return (st,)
        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, _loop, st0, unroll_factor=1)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_2x8_blocks(
    x,
    *,
    position_ids,
    mamba_slots,
    nprev,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1,
    dflash_tap_slot,
    dflash_taps0,
    dflash_taps1,
    # Slot-major GDN state pool [MAX_SLOTS * 30, 1, ...]
    b0_attn_state_in,
    b0_attn_q_conv_state_in,
    b0_attn_k_conv_state_in,
    b0_attn_v_conv_state_in,
    # 10 split FP8 KV caches
    b3_kv0=None, b3_kv1=None, b3_kv2=None, b3_kv3=None, b3_kv4=None,
    b3_kv5=None, b3_kv6=None, b3_kv7=None, b3_kv8=None, b3_kv9=None,
    kv_pool=None,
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
    num_slots = 2
    slot_tokens = rows // num_slots
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == 16 and hidden_size % cores == 0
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

    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    four = ax.dsl.full((1,), ax.int32, 4)

    def block_body(block, kv_override=None):
        for phase, stage in enumerate(stages):
            (kv, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_verify_multi_impl(
                    x.reshape(1, rows, hidden_size),
                    mamba_slots=mamba_slots,
                    nprev=nprev,
                    pu_list=(pu0, pu1), pk_list=(pk0, pk1), pg_list=(pg0, pg1),
                    du_list=(du0, du1), dk_list=(dk0, dk1), dg_list=(dg0, dg1),
                    cqsnap_list=(cqsnap0, cqsnap1), cksnap_list=(cksnap0, cksnap1), cvsnap_list=(cvsnap0, cvsnap1),
                    stage=stage,
                    block_index=block,
                    phase=phase,
                    input_banks=input_banks,
                    slot_blocks=blocks,
                    output=output.reshape(1, rows, hidden_size),
                    residual_out=output.reshape(1, rows, hidden_size),
                )
            else:
                kv_use = kv_override if kv_override is not None else kv
                flash_attn_verify_multi_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    indptr=indptr,
                    indices=indices,
                    valid_kv_len=valid_kv_len,
                    cache_location=cache_location,
                    paged_kv_cache=kv_use,
                    attn=attn,
                    output=output.reshape(1, rows, hidden_size),
                    num_slots=num_slots,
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
                banks=layer_banks,
                **mlp_fused,
            )
            axd.pub(x)
            axd.sub(x)

            # Tap hidden states directly into per-slot DFlash buffers (0 copy).
            hidden_shard = ax.dsl.load(x[:, owned])
            il = ax.dsl.add(ax.dsl.mul(block, four), ax.dsl.full((1,), ax.int32, phase))
            slot = ax.dsl.index_select(tap_slots_ocm, il, dim=0)
            ax.dsl.select_scatter(
                hidden_shard[:slot_tokens, :].reshape(1, slot_tokens, width),
                slot, dim=0, r=dflash_taps0[:, :, owned],
            )
            ax.dsl.select_scatter(
                hidden_shard[slot_tokens:, :].reshape(1, slot_tokens, width),
                slot, dim=0, r=dflash_taps1[:, :, owned],
            )

    if b3_kvs:
        assert len(b3_kvs) == blocks
        for b_idx in range(blocks):
            block_body(ax.dsl.full((1,), ax.int32, b_idx), kv_override=b3_kvs[b_idx])
    else:
        zero = ax.dsl.zeros((1,), ax.int32)
        one = ax.dsl.full((1,), ax.int32, 1)
        stop = ax.dsl.full((1,), ax.int32, blocks)
        st0 = ax.dsl.zeros((1,), ax.int32)
        def _loop(blk, st):
            block_body(blk)
            return (st,)
        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, _loop, st0, unroll_factor=1)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_4x8_blocks(
    x,
    *,
    position_ids,
    mamba_slots,
    nprev,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1,
    pu2, pk2, pg2, du2, dk2, dg2, cqsnap2, cksnap2, cvsnap2,
    pu3, pk3, pg3, du3, dk3, dg3, cqsnap3, cksnap3, cvsnap3,
    dflash_tap_slot,
    dflash_taps0, dflash_taps1, dflash_taps2, dflash_taps3,
    kv_pool=None,
    b3_kv0=None, b3_kv1=None, b3_kv2=None, b3_kv3=None, b3_kv4=None,
    b3_kv5=None, b3_kv6=None, b3_kv7=None, b3_kv8=None, b3_kv9=None,
    b0_attn_state_in=None, b0_attn_q_conv_state_in=None, b0_attn_k_conv_state_in=None, b0_attn_v_conv_state_in=None,
    b0_attn_input_norm_w=None,
    b0_attn_w_q=None, b0_attn_w_q_scale=None, b0_attn_w_q_scale2=None, b0_attn_w_q_conv=None,
    b0_attn_w_k=None, b0_attn_w_k_scale=None, b0_attn_w_k_scale2=None, b0_attn_w_k_conv=None,
    b0_attn_w_v=None, b0_attn_w_v_scale=None, b0_attn_w_v_scale2=None, b0_attn_w_v_conv=None,
    b0_attn_w_z=None, b0_attn_w_z_scale=None, b0_attn_w_z_scale2=None,
    b0_attn_w_a=None, b0_attn_w_a_scale=None, b0_attn_w_a_scale2=None,
    b0_attn_w_b=None, b0_attn_w_b_scale=None, b0_attn_w_b_scale2=None,
    b0_attn_a_log=None, b0_attn_dt_bias=None, b0_attn_o_norm_w=None,
    b0_attn_w_o=None, b0_attn_w_o_scale=None, b0_attn_w_o_scale2=None,
    b0_moe_input_norm_w=None, b0_moe_w_route=None, b0_moe_w_scale_route=None, b0_moe_w_scale2_route=None,
    b0_moe_shared_expert_gate=None,
    b0_moe_w_gate=None, b0_moe_w_scale_gate=None, b0_moe_w_scale2_gate=None,
    b0_moe_w_down=None, b0_moe_w_scale_down=None, b0_moe_w_scale2_down=None,
    b0_moe_w_shared_expert_mlp_gate=None, b0_moe_w_scale_shared_expert_mlp_gate=None, b0_moe_w_scale2_shared_expert_mlp_gate=None,
    b0_moe_w_shared_expert_mlp_up=None, b0_moe_w_scale_shared_expert_mlp_up=None, b0_moe_w_scale2_shared_expert_mlp_up=None,
    b0_moe_w_shared_expert_mlp_down=None, b0_moe_w_scale_shared_expert_mlp_down=None, b0_moe_w_scale2_shared_expert_mlp_down=None,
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
    b3_kvs = [v for v in (b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9) if v is not None]
    weights = {
        name: value
        for name, value in locals().copy().items()
        if name.startswith(("b0_", "b1_", "b2_", "b3_")) and not name.startswith("b3_kv") and value is not None
    }
    _verify_qwen36_dflash_multi_body(
        4, x,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0, pu1, pu2, pu3), pk_list=(pk0, pk1, pk2, pk3), pg_list=(pg0, pg1, pg2, pg3),
        du_list=(du0, du1, du2, du3), dk_list=(dk0, dk1, dk2, dk3), dg_list=(dg0, dg1, dg2, dg3),
        cqsnap_list=(cqsnap0, cqsnap1, cqsnap2, cqsnap3),
        cksnap_list=(cksnap0, cksnap1, cksnap2, cksnap3),
        cvsnap_list=(cvsnap0, cvsnap1, cvsnap2, cvsnap3),
        dflash_tap_slot=dflash_tap_slot,
        dflash_taps_list=(dflash_taps0, dflash_taps1, dflash_taps2, dflash_taps3),
        kv_pool=kv_pool, b3_kvs=b3_kvs, weights=weights,
        output=output, layout=layout, mrope_section=mrope_section,
    )
    return output
