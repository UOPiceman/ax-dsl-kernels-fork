"""1-Block (4-layer) fused Qwen3.6-35B-A3B DFlash verify kernels (1x8, 2x8, 4x8) + BF16 gdn_apply.

Wave 4C + 4D bandwidth & architecture upgrades:
  1. 1-Block (4-layer) loop via runtime block_index + single paged_kv_cache (~3-6 MB .axmodel,
     ~2-4 min compile, 10x faster load, zero 54 MB hardware command-buffer timeout risk).
  2. In-kernel Conv1D state restore when nprev > 0 (reads cq/ck/cvsnap[nprev-1] directly into OCM
     and updates SLOT_ST[1..3] in-place) -> eliminates CPU slot_restore_conv (0.59 ms/slot!).
  3. BF16 du/pu delta buffers (cuts delta DDR traffic in half: -39/-78/-157 MB/step, 0.2% rel err).
  4. Skips state_in DDR write-back when nprev == 0 (saves 60 MB/slot on first/padded slots).
  5. Zero-hazard ping-pong EP-4 MoE + valid_tokens masking (zero dummy expert reads on padded slots).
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
)
from kernels.verify_dflash_multi import flash_attn_verify_multi_impl
from kernels.moe_v2_hw_safe import moe_experts


def _verify_conv1d_silu_ocm(projected, weight, state_ocm, conv_snap_out, conv_size, name_prefix, banks=None):
    """Causal Conv1d+SiLU taking initial conv state from OCM and saving aligned [T, 3, C] snapshots."""
    batch, seq_len, channels = projected.shape
    state_len = conv_size - 1
    conv_input = ax.dsl.create_tensor((batch, state_len + seq_len, channels), projected.dtype, name=f"{name_prefix}_ci")
    ax.dsl.move(x=state_ocm, r=conv_input[:, :state_len, :])
    ax.dsl.move(x=projected, r=conv_input[:, state_len:, :])
    conv_value = ax.dsl.conv(
        conv_input,
        load_tile(weight, banks=banks),
        stride=[1],
        padding=[0, 0],
        dilation=[1],
        group=channels,
        layout="NLC",
        output_dtype=projected.dtype,
    )
    for t in range(seq_len):
        snap_t = conv_input[:, t + 1 : t + 1 + state_len, :].reshape(state_len, channels)
        store_tile(snap_t, r=conv_snap_out[t : t + 1].reshape(state_len, channels), banks=banks)
    return ax.dsl.silu(conv_value, output_dtype=projected.dtype)


def gdn_verify_1blk_impl(
    x,
    *,
    mamba_slots,
    nprev,
    pu_list, pk_list, pg_list,
    du_list, dk_list, dg_list,
    cqsnap_list, cksnap_list, cvsnap_list,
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

    # Stage 1: Single NVFP4 weight read across all S*8 rows.
    pre_attn = load_pre_attention_residual(x, None, core_id, core_num, "gdn_v1b_pre", banks=layer_banks)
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

    slot_outputs = []
    for s in range(num_slots):
        rs = slice(s * slot_tokens, (s + 1) * slot_tokens)
        s_idx = ax.dsl.full((1,), ax.int32, s)
        slot_idx = ax.dsl.index_select(slots_ocm, s_idx, dim=0)
        nprev_s = ax.dsl.index_select(nprev_ocm, s_idx, dim=0)
        has_prev = ax.dsl.clip(nprev_s, min=0, max=1)
        prev_row = ax.dsl.sub(ax.dsl.maximum(nprev_s, one), one, output_dtype=ax.int32)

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

        cq_slice = cq_out[:, :, slice_key]
        ck_slice = ck_out[:, :, slice_key]
        cv_slice = cv_out[:, :, slice_value]

        # In-kernel Conv1D state restore: when nprev_s > 0, replace conv state with previous step snap[nprev_s - 1]
        # right in OCM and persist into SLOT_ST[1..3] (eliminates CPU slot_restore_conv!).
        q_cst = load_tile(req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
        k_cst = load_tile(req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
        v_cst = load_tile(req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)

        def _restore_conv(_, qc, kc, vc):
            rq = load_tile(cq_slice, index=prev_row, banks=req_banks).reshape(1, conv_size - 1, local_key_width)
            rk = load_tile(ck_slice, index=prev_row, banks=req_banks).reshape(1, conv_size - 1, local_key_width)
            rv = load_tile(cv_slice, index=prev_row, banks=req_banks).reshape(1, conv_size - 1, local_value_width)
            store_tile(rq, r=req_attn["q_conv_state_in"][:, :, slice_key], banks=req_banks)
            store_tile(rk, r=req_attn["k_conv_state_in"][:, :, slice_key], banks=req_banks)
            store_tile(rv, r=req_attn["v_conv_state_in"][:, :, slice_value], banks=req_banks)
            return (rq, rk, rv)

        q_cst, k_cst, v_cst = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32), zero, has_prev, one, _restore_conv, q_cst, k_cst, v_cst, unroll_factor=1
        )

        q_s = _verify_conv1d_silu_ocm(
            q_proj[:, rs, :], req_attn["w_q_conv"][slice_key, :], q_cst, cq_slice, conv_size, f"v1b_q_{s}", banks=req_banks
        ).reshape(slot_tokens, key_heads_per_core, key_dim)
        k_s = _verify_conv1d_silu_ocm(
            k_proj[:, rs, :], req_attn["w_k_conv"][slice_key, :], k_cst, ck_slice, conv_size, f"v1b_k_{s}", banks=req_banks
        ).reshape(slot_tokens, key_heads_per_core, key_dim)
        v_s = _verify_conv1d_silu_ocm(
            v_proj[:, rs, :], req_attn["w_v_conv"][slice_value, :], v_cst, cv_slice, conv_size, f"v1b_v_{s}", banks=req_banks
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

        # Only write updated state back to DDR when nprev_s > 0 (saves 60 MB/slot on first & padded slots!).
        def _store_st(_, st_dummy):
            store_tile(
                state.reshape(1, value_heads_per_core, key_dim, value_dim),
                r=req_attn["state_in"][:, slice_value_head, :, :],
                banks=req_banks,
            )
            return (st_dummy,)

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, has_prev, one, _store_st, zero, unroll_factor=1)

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

        u_store = ax.dsl.transpose(u_all, perm=(1, 0, 2))
        if du_out.dtype != ax.fp32:
            u_store = ax.dsl.cast(u_store, dtype=du_out.dtype)
        store_tile(u_store, r=du_out[:, slice_value_head, :], banks=req_banks)
        store_tile(k_exp, r=dk_out[:, slice_value_head, :], banks=req_banks)
        store_tile(ax.dsl.transpose(g_2d, perm=(1, 0)), r=dg_out[:, slice_value_head], banks=req_banks)

    core_outputs = ax.dsl.concat(*slot_outputs, dim=1)
    o_norm_scale = load_tile(attn["o_norm_w"], banks=layer_banks).reshape(1, 1, 1, value_dim)
    normed = gdn_rmsnorm(core_outputs, o_norm_scale, eps=o_norm_eps, output_dtype=ax.fp32)
    normed = ax.dsl.mul(normed, ax.dsl.silu(z, output_dtype=ax.fp32), output_dtype=x.dtype)
    store_row_parallel_o_proj_residual_nmc(
        normed.reshape(total_len, local_value_width),
        attn["w_o"], attn.get("w_o_scale"), attn.get("w_o_scale2"),
        pre_attn, output, residual_out,
        slice_value, core_id, core_num,
        name_prefix="gdn_v1b",
        ic_tile=512 if is_nvfp4_weight(attn["w_o"]) else None,
        banks=layer_banks,
    )
    return output


def _verify_1blk_core(
    num_slots,
    x,
    *,
    block_index=None,
    paged_kv_cache=None,
    b3_kvs=None,
    position_ids,
    mamba_slots,
    nprev,
    valid_tokens,
    indptr,
    indices,
    valid_kv_len,
    cache_location,
    pu_list, pk_list, pg_list,
    du_list, dk_list, dg_list,
    cqsnap_list, cksnap_list, cvsnap_list,
    dflash_tap_slot,
    dflash_taps_list,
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

    input_banks = {value.name: value for value in weights.values()}
    stages = block_stages(layout, weights)
    blocks = stages[0][2]["input_norm_w"].shape[0]
    tap_slots_ocm = ax.dsl.load(dflash_tap_slot)
    four = ax.dsl.full((1,), ax.int32, 4)

    def run_block(block, kv_cache):
        for phase, stage in enumerate(stages):
            (_, attn, mlp), layer_banks = block_layer(stage, block, input_banks)
            if phase < 3:
                gdn_verify_1blk_impl(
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
                flash_attn_verify_multi_impl(
                    x.reshape(1, rows, hidden_size),
                    position_ids=position_ids,
                    indptr=indptr,
                    indices=indices,
                    valid_kv_len=valid_kv_len,
                    cache_location=cache_location,
                    paged_kv_cache=kv_cache,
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
                valid_tokens=valid_tokens,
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

    if b3_kvs is not None:
        for bi in range(blocks):
            run_block(ax.dsl.full((1,), ax.int32, bi), b3_kvs[bi])
    else:
        run_block(ax.dsl.load(block_index), paged_kv_cache)

    ax.dsl.move(x[:, owned], r=output[:, owned])
    axd.pub(output)
    axd.sub(output)
    return output


@ax.builder(run_mode=RUN_MODE)
def gdn_apply_t8_bf16(state_in, pu, pk, pg, nprev, state_out):
    """Apply accepted prefix [0..nprev) of BF16 pu, BF16 pk, FP32 pg across all 30 GDN layers."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    layers, _, vh, kd, vd = state_in.shape
    vhc = vh // core_num
    hslice = slice(core_id * vhc, (core_id + 1) * vhc)
    nprev_ocm = load_tile(nprev)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    layer_stop = ax.dsl.full((1,), ax.int32, layers)

    def layer_body(li, dummy):
        st = load_tile(state_in[:, :, hslice, :, :].reshape(layers, vhc * kd, vd), index=li).reshape(vhc, kd, vd)
        pu_l = pu[0:1, :, hslice, :].reshape(pu.shape[1], vhc * vd)
        pk_l = pk[0:1, :, hslice, :].reshape(pk.shape[1], vhc * kd)
        pg_l = pg[0:1, :, hslice].reshape(pg.shape[1], vhc)
        # Dynamic layer indexing via flat reshape
        pu_flat = pu[:, :, hslice, :].reshape(layers * pu.shape[1], vhc * vd)
        pk_flat = pk[:, :, hslice, :].reshape(layers * pk.shape[1], vhc * kd)
        pg_flat = pg[:, :, hslice].reshape(layers * pg.shape[1], vhc)
        stride = ax.dsl.full((1,), ax.int32, pu.shape[1])
        base = ax.dsl.mul(li, stride, output_dtype=ax.int32)

        def step(pi, cur_st):
            idx = ax.dsl.add(base, pi, output_dtype=ax.int32)
            pu_t = gather_rows(pu_flat, idx, dim=0).reshape(vhc, 1, vd)
            pk_t = gather_rows(pk_flat, idx, dim=0).reshape(vhc, kd, 1)
            pg_t = gather_rows(pg_flat, idx, dim=0).reshape(vhc, 1, 1)
            cur_st = ax.dsl.mul(ax.dsl.exp(pg_t, output_dtype=ax.fp32), cur_st, output_dtype=ax.fp32)
            cur_st = ax.dsl.add(cur_st, ax.dsl.mul(pk_t, pu_t, output_dtype=ax.fp32), output_dtype=ax.fp32)
            return (cur_st,)

        (st,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, nprev_ocm, one, step, st, unroll_factor=1)
        ax.dsl.select_scatter(st.reshape(1, vhc * kd, vd), li, dim=0, r=state_out[:, :, hslice, :, :].reshape(layers, vhc * kd, vd))
        return (dummy,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, layer_stop, one, layer_body, zero, unroll_factor=1)
    return state_out


_COMMON_WEIGHT_ARGS = """
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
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
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o,
    b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route,
    b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate,
    b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
"""


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_1x8_1blk(
    x, *, block_index, paged_kv_cache, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_tap_slot, dflash_taps0,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2, b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2, b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route, b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate, b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w, b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2, b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2, b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route, b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate, b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w, b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2, b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2, b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route, b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate, b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn, b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o, b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route, b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate, b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    output, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and v is not None}
    _verify_1blk_core(
        1, x, block_index=block_index, paged_kv_cache=paged_kv_cache,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev, valid_tokens=None,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0,), pk_list=(pk0,), pg_list=(pg0,), du_list=(du0,), dk_list=(dk0,), dg_list=(dg0,),
        cqsnap_list=(cqsnap0,), cksnap_list=(cksnap0,), cvsnap_list=(cvsnap0,),
        dflash_tap_slot=dflash_tap_slot, dflash_taps_list=(dflash_taps0,),
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_2x8_1blk(
    x, *, block_index, paged_kv_cache, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_taps0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1, dflash_taps1,
    dflash_tap_slot,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2, b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2, b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route, b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate, b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w, b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2, b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2, b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route, b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate, b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w, b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2, b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2, b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route, b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate, b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn, b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o, b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route, b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate, b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    output, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and v is not None}
    _verify_1blk_core(
        2, x, block_index=block_index, paged_kv_cache=paged_kv_cache,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev, valid_tokens=None,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0, pu1), pk_list=(pk0, pk1), pg_list=(pg0, pg1),
        du_list=(du0, du1), dk_list=(dk0, dk1), dg_list=(dg0, dg1),
        cqsnap_list=(cqsnap0, cqsnap1), cksnap_list=(cksnap0, cksnap1), cvsnap_list=(cvsnap0, cvsnap1),
        dflash_tap_slot=dflash_tap_slot, dflash_taps_list=(dflash_taps0, dflash_taps1),
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_4x8_1blk(
    x, *, block_index, paged_kv_cache, position_ids, mamba_slots, nprev, valid_tokens,
    indptr, indices, valid_kv_len, cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_taps0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1, dflash_taps1,
    pu2, pk2, pg2, du2, dk2, dg2, cqsnap2, cksnap2, cvsnap2, dflash_taps2,
    pu3, pk3, pg3, du3, dk3, dg3, cqsnap3, cksnap3, cvsnap3, dflash_taps3,
    dflash_tap_slot,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2, b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2, b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route, b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate, b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w, b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2, b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2, b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route, b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate, b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w, b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2, b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2, b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route, b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate, b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn, b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o, b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route, b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate, b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    output, layout, mrope_section=(11, 11, 10),
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and v is not None}
    _verify_1blk_core(
        4, x, block_index=block_index, paged_kv_cache=paged_kv_cache,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev, valid_tokens=valid_tokens,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0, pu1, pu2, pu3), pk_list=(pk0, pk1, pk2, pk3), pg_list=(pg0, pg1, pg2, pg3),
        du_list=(du0, du1, du2, du3), dk_list=(dk0, dk1, dk2, dk3), dg_list=(dg0, dg1, dg2, dg3),
        cqsnap_list=(cqsnap0, cqsnap1, cqsnap2, cqsnap3), cksnap_list=(cksnap0, cksnap1, cksnap2, cksnap3), cvsnap_list=(cvsnap0, cvsnap1, cvsnap2, cvsnap3),
        dflash_tap_slot=dflash_tap_slot, dflash_taps_list=(dflash_taps0, dflash_taps1, dflash_taps2, dflash_taps3),
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_1x8_bf16(
    x, *, b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_tap_slot, dflash_taps0,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2, b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2, b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route, b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate, b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w, b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2, b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2, b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route, b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate, b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w, b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2, b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2, b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route, b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate, b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn, b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o, b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route, b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate, b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    output, layout, mrope_section=(11, 11, 10),
):
    b3_kvs = [b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9]
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and not k.startswith("b3_kv") and v is not None}
    _verify_1blk_core(
        1, x, b3_kvs=b3_kvs,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev, valid_tokens=None,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0,), pk_list=(pk0,), pg_list=(pg0,), du_list=(du0,), dk_list=(dk0,), dg_list=(dg0,),
        cqsnap_list=(cqsnap0,), cksnap_list=(cksnap0,), cvsnap_list=(cvsnap0,),
        dflash_tap_slot=dflash_tap_slot, dflash_taps_list=(dflash_taps0,),
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output




@ax.builder(run_mode=RUN_MODE)
def verify_qwen36_dflash_2x8_bf16(
    x, *, b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9, position_ids, mamba_slots, nprev,
    indptr, indices, valid_kv_len, cache_location,
    pu0, pk0, pg0, du0, dk0, dg0, cqsnap0, cksnap0, cvsnap0, dflash_taps0,
    pu1, pk1, pg1, du1, dk1, dg1, cqsnap1, cksnap1, cvsnap1, dflash_taps1,
    dflash_tap_slot,
    b0_attn_state_in, b0_attn_q_conv_state_in, b0_attn_k_conv_state_in, b0_attn_v_conv_state_in,
    b0_attn_input_norm_w, b0_attn_w_q, b0_attn_w_q_scale, b0_attn_w_q_scale2, b0_attn_w_q_conv,
    b0_attn_w_k, b0_attn_w_k_scale, b0_attn_w_k_scale2, b0_attn_w_k_conv,
    b0_attn_w_v, b0_attn_w_v_scale, b0_attn_w_v_scale2, b0_attn_w_v_conv,
    b0_attn_w_z, b0_attn_w_z_scale, b0_attn_w_z_scale2, b0_attn_w_a, b0_attn_w_a_scale, b0_attn_w_a_scale2,
    b0_attn_w_b, b0_attn_w_b_scale, b0_attn_w_b_scale2, b0_attn_a_log, b0_attn_dt_bias, b0_attn_o_norm_w,
    b0_attn_w_o, b0_attn_w_o_scale, b0_attn_w_o_scale2,
    b0_moe_input_norm_w, b0_moe_w_route, b0_moe_w_scale_route, b0_moe_w_scale2_route, b0_moe_shared_expert_gate,
    b0_moe_w_shared_expert_mlp_gate, b0_moe_w_scale_shared_expert_mlp_gate, b0_moe_w_scale2_shared_expert_mlp_gate,
    b0_moe_w_shared_expert_mlp_up, b0_moe_w_scale_shared_expert_mlp_up, b0_moe_w_scale2_shared_expert_mlp_up,
    b0_moe_w_shared_expert_mlp_down, b0_moe_w_scale_shared_expert_mlp_down, b0_moe_w_scale2_shared_expert_mlp_down,
    b0_moe_w_gate, b0_moe_w_scale_gate, b0_moe_w_scale2_gate, b0_moe_w_down, b0_moe_w_scale_down, b0_moe_w_scale2_down,
    b1_attn_input_norm_w, b1_attn_w_q, b1_attn_w_q_scale, b1_attn_w_q_scale2, b1_attn_w_q_conv,
    b1_attn_w_k, b1_attn_w_k_scale, b1_attn_w_k_scale2, b1_attn_w_k_conv,
    b1_attn_w_v, b1_attn_w_v_scale, b1_attn_w_v_scale2, b1_attn_w_v_conv,
    b1_attn_w_z, b1_attn_w_z_scale, b1_attn_w_z_scale2, b1_attn_w_a, b1_attn_w_a_scale, b1_attn_w_a_scale2,
    b1_attn_w_b, b1_attn_w_b_scale, b1_attn_w_b_scale2, b1_attn_a_log, b1_attn_dt_bias, b1_attn_o_norm_w,
    b1_attn_w_o, b1_attn_w_o_scale, b1_attn_w_o_scale2,
    b1_moe_input_norm_w, b1_moe_w_route, b1_moe_w_scale_route, b1_moe_w_scale2_route, b1_moe_shared_expert_gate,
    b1_moe_w_shared_expert_mlp_gate, b1_moe_w_scale_shared_expert_mlp_gate, b1_moe_w_scale2_shared_expert_mlp_gate,
    b1_moe_w_shared_expert_mlp_up, b1_moe_w_scale_shared_expert_mlp_up, b1_moe_w_scale2_shared_expert_mlp_up,
    b1_moe_w_shared_expert_mlp_down, b1_moe_w_scale_shared_expert_mlp_down, b1_moe_w_scale2_shared_expert_mlp_down,
    b1_moe_w_gate, b1_moe_w_scale_gate, b1_moe_w_scale2_gate, b1_moe_w_down, b1_moe_w_scale_down, b1_moe_w_scale2_down,
    b2_attn_input_norm_w, b2_attn_w_q, b2_attn_w_q_scale, b2_attn_w_q_scale2, b2_attn_w_q_conv,
    b2_attn_w_k, b2_attn_w_k_scale, b2_attn_w_k_scale2, b2_attn_w_k_conv,
    b2_attn_w_v, b2_attn_w_v_scale, b2_attn_w_v_scale2, b2_attn_w_v_conv,
    b2_attn_w_z, b2_attn_w_z_scale, b2_attn_w_z_scale2, b2_attn_w_a, b2_attn_w_a_scale, b2_attn_w_a_scale2,
    b2_attn_w_b, b2_attn_w_b_scale, b2_attn_w_b_scale2, b2_attn_a_log, b2_attn_dt_bias, b2_attn_o_norm_w,
    b2_attn_w_o, b2_attn_w_o_scale, b2_attn_w_o_scale2,
    b2_moe_input_norm_w, b2_moe_w_route, b2_moe_w_scale_route, b2_moe_w_scale2_route, b2_moe_shared_expert_gate,
    b2_moe_w_shared_expert_mlp_gate, b2_moe_w_scale_shared_expert_mlp_gate, b2_moe_w_scale2_shared_expert_mlp_gate,
    b2_moe_w_shared_expert_mlp_up, b2_moe_w_scale_shared_expert_mlp_up, b2_moe_w_scale2_shared_expert_mlp_up,
    b2_moe_w_shared_expert_mlp_down, b2_moe_w_scale_shared_expert_mlp_down, b2_moe_w_scale2_shared_expert_mlp_down,
    b2_moe_w_gate, b2_moe_w_scale_gate, b2_moe_w_scale2_gate, b2_moe_w_down, b2_moe_w_scale_down, b2_moe_w_scale2_down,
    b3_attn_w_norm_attn, b3_attn_w_q, b3_attn_w_scale_q, b3_attn_w_scale2_q, b3_attn_w_zeropoint_q, b3_attn_w_norm_q,
    b3_attn_w_k, b3_attn_w_scale_k, b3_attn_w_scale2_k, b3_attn_w_zeropoint_k, b3_attn_w_norm_k,
    b3_attn_w_v, b3_attn_w_scale_v, b3_attn_w_scale2_v, b3_attn_w_zeropoint_v,
    b3_attn_w_o, b3_attn_w_scale_o, b3_attn_w_scale2_o, b3_attn_w_zeropoint_o, b3_attn_cos_sin_cache,
    b3_moe_input_norm_w, b3_moe_w_route, b3_moe_w_scale_route, b3_moe_w_scale2_route, b3_moe_shared_expert_gate,
    b3_moe_w_shared_expert_mlp_gate, b3_moe_w_scale_shared_expert_mlp_gate, b3_moe_w_scale2_shared_expert_mlp_gate,
    b3_moe_w_shared_expert_mlp_up, b3_moe_w_scale_shared_expert_mlp_up, b3_moe_w_scale2_shared_expert_mlp_up,
    b3_moe_w_shared_expert_mlp_down, b3_moe_w_scale_shared_expert_mlp_down, b3_moe_w_scale2_shared_expert_mlp_down,
    b3_moe_w_gate, b3_moe_w_scale_gate, b3_moe_w_scale2_gate, b3_moe_w_down, b3_moe_w_scale_down, b3_moe_w_scale2_down,
    output, layout, mrope_section=(11, 11, 10),
):
    b3_kvs = [b3_kv0, b3_kv1, b3_kv2, b3_kv3, b3_kv4, b3_kv5, b3_kv6, b3_kv7, b3_kv8, b3_kv9]
    weights = {k: v for k, v in locals().copy().items() if k.startswith(("b0_", "b1_", "b2_", "b3_")) and not k.startswith("b3_kv") and v is not None}
    _verify_1blk_core(
        2, x, b3_kvs=b3_kvs,
        position_ids=position_ids, mamba_slots=mamba_slots, nprev=nprev, valid_tokens=None,
        indptr=indptr, indices=indices, valid_kv_len=valid_kv_len, cache_location=cache_location,
        pu_list=(pu0, pu1), pk_list=(pk0, pk1), pg_list=(pg0, pg1),
        du_list=(du0, du1), dk_list=(dk0, dk1), dg_list=(dg0, dg1),
        cqsnap_list=(cqsnap0, cqsnap1), cksnap_list=(cksnap0, cksnap1), cvsnap_list=(cvsnap0, cvsnap1),
        dflash_tap_slot=dflash_tap_slot, dflash_taps_list=(dflash_taps0, dflash_taps1),
        weights=weights, output=output, layout=layout, mrope_section=mrope_section,
    )
    return output


