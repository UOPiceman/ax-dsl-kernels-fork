"""Fused multi-slot DFlash2 6-layer non-causal draft kernels (2x8 and 4x8) for Qwen3.6-35B-A3B on AX8860.

Shares 100% of DFlash2 weights AND a single unified paged Draft KV pool [L, TOTAL_PAGES, 2, 8, 256, 128]
across S concurrent slots (read ONCE per launch, zero pointer swapping, standard block_layer addressing):
  - Shared context K/V projection, per-slot paged Draft KV append into unified kv_pool
  - Shared Q/K/V/O projections, per-slot non-causal paged FlashAttention over unified kv_pool
  - Shared DFlash2 2-tap grouped dynamic conv (slot-boundary zeroed), Dense SwiGLU MLP
  - Shared final RMSNorm + 248,320 NVFP4 LM Head + online Top-16 across all S*8 rows
"""
from __future__ import annotations

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.bank_access import load_tile
from ax_kernels.models.weights import block_layer, block_stages

from kernels.dflash_draft import _dflash2_project_conv_dyn, _dflash2_rmsnorm
from kernels.flash_attn_fp8 import (
    _KV_PROJECTION_TOKEN_TILE,
    gather_rope_cos_sin,
    paged_flash_attention,
    prepare_shared_projection_input,
    project_attention_output,
    project_component,
    rmsnorm,
    rope_impl,
    store_paged_kv,
)
from kernels.lm_head_online import rmsnorm_gemm
from kernels.mlp_dflash2 import dense_mlp


def _dflash2_apply_conv_local_multi(
    x_local, dyn_t0, dyn_t1, base_t0, base_t1, num_slots, slot_tokens, width, group_size=16
):
    """Apply 2-tap grouped dynamic conv per slot (row 0 of each slot uses zero prev)."""
    rows = num_slots * slot_tokens
    n_groups_local = width // group_size
    c0 = ax.dsl.expand(dyn_t0.reshape(rows, n_groups_local, 1), shape=(rows, n_groups_local, group_size)).reshape(
        rows, width
    )
    c1 = ax.dsl.expand(dyn_t1.reshape(rows, n_groups_local, 1), shape=(rows, n_groups_local, group_size)).reshape(
        rows, width
    )
    w0 = ax.dsl.add(c0, base_t0, output_dtype=ax.fp32)
    w1 = ax.dsl.add(c1, base_t1, output_dtype=ax.fp32)
    out = ax.dsl.mul(w0, x_local, output_dtype=ax.fp32)
    x_prev = ax.dsl.create_tensor((rows, width), x_local.dtype)
    zero_row = ax.dsl.zeros((1, width), x_local.dtype)
    for s in range(num_slots):
        r0 = s * slot_tokens
        ax.dsl.move(zero_row, r=x_prev[r0 : r0 + 1, :])
        ax.dsl.move(x_local[r0 : r0 + slot_tokens - 1, :], r=x_prev[r0 + 1 : r0 + slot_tokens, :])
    return ax.dsl.add(out, ax.dsl.mul(w1, x_prev, output_dtype=ax.fp32), output_dtype=x_local.dtype)


def _project_conv_dyn_bank(x_norm_shared, conv_w, conv_scale, conv_scale2, core, banks):
    row_slice = slice(core * 128, (core + 1) * 128)
    w = load_tile(conv_w[0:1, row_slice, :].reshape(128, conv_w.shape[-1]), banks=banks)
    ws = load_tile(conv_scale[0:1, row_slice, :].reshape(128, conv_scale.shape[-1]), banks=banks)
    ws2 = load_tile(conv_scale2[0:1].reshape(1), banks=banks)
    return ax.dsl.matmul(
        x_norm_shared,
        w,
        w_scale=ws,
        w_scale2=ws2,
        transposed=True,
        output_dtype=ax.bf16,
    )


def _dflash2_draft_multi_impl(
    num_slots,
    noise_embedding,
    *,
    ctx_raw,
    ctx_valid,
    ctx_position_ids,
    ctx_cache_location,
    noise_position_ids,
    indptr,
    indices,
    valid_kv_len,
    kv_pool,
    cos_ctx,
    sin_ctx,
    cos_noise,
    sin_noise,
    hidden_norm_w,
    weights,
    lm_norm_weight,
    lm_head_weight,
    lm_head_scale,
    lm_head_scale2,
    df2_attn_conv_w,
    df2_attn_conv_scale,
    df2_attn_conv_scale2,
    df2_attn_conv_base,
    df2_ffn_conv_w,
    df2_ffn_conv_scale,
    df2_ffn_conv_scale2,
    df2_ffn_conv_base,
    output,
    draft_ids,
    draft_topk_vals,
    draft_topk_ids,
    head_x,
    layout,
):
    rows, hidden_size = noise_embedding.shape
    slot_tokens = rows // num_slots
    activation_dtype = noise_embedding.dtype
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and rows == num_slots * slot_tokens and hidden_size % cores == 0
    assert ctx_raw.shape[0] == rows
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    banks = dict(weights, kv_pool=kv_pool)
    input_banks = {value.name: value for value in banks.values()}
    (stage,) = block_stages(layout, banks)
    layers = stage[2]["w_norm"].shape[0]

    # Folded hidden_norm over ctx_raw once across all S*B rows.
    ctx_rows_per_core = rows // cores
    ctx_row_slice = (slice(None), slice(core * ctx_rows_per_core, (core + 1) * ctx_rows_per_core), slice(None))
    _, shared_ctx_scaled, shared_ctx_rms = prepare_shared_projection_input(
        ctx_raw.reshape(1, rows, hidden_size),
        hidden_norm_w,
        ctx_row_slice,
        residual=None,
        post_residual_addition=None,
        query_indices=None,
        output=None,
        banks=input_banks,
    )

    ctx_valid_ocm = ax.dsl.load(ctx_valid)
    do_store = ax.dsl.clip(ax.dsl.sum(ctx_valid_ocm, dim=0, keepdim=True, output_dtype=ax.int32), min=0, max=1)
    indptr_ocm = ax.dsl.load(indptr)
    indices_ocm = ax.dsl.load(indices)
    vlen_ocm = ax.dsl.load(valid_kv_len)

    hidden = ax.dsl.load(noise_embedding[:, owned])
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, layers)

    def layer_body(li_t, hidden_in):
        (kv, attention, mlp), layer_banks = block_layer(stage, li_t, input_banks)
        for t in (
            df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
            df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
        ):
            rpl = t.shape_size // t.shape[0] // t.shape[-1]
            layer_banks[t.name] = (t, (li_t, rpl, 0))

        head_dim = attention["w_norm_k"].shape[-1]
        q_head_count = attention["w_q"].shape[0] // head_dim
        kv_head_count = attention["w_k"].shape[0] // head_dim
        q_heads_per_core = q_head_count // cores
        kv_heads_per_core = kv_head_count // cores
        q_dim_start = core * q_heads_per_core * head_dim
        kv_head_start = core * kv_heads_per_core
        kv_dim_start = kv_head_start * head_dim

        k_norm_local = load_tile(attention["w_norm_k"], banks=layer_banks)
        q_norm_local = load_tile(attention["w_norm_q"], banks=layer_banks)

        # 1. Context K/V projection & paged append ONLY when do_store > 0.
        def _store_all(_, st):
            ctx_pos_l = ax.dsl.load(ctx_position_ids)
            ctx_loc_l = ax.dsl.load(ctx_cache_location)
            ctx_cos, ctx_sin = gather_rope_cos_sin(
                cos_ctx, sin_ctx, ctx_pos_l, rows, (16, 24, 24), False, False, None, banks=layer_banks
            )
            proj_k_ctx = project_component(
                shared_ctx_scaled, shared_ctx_rms,
                attention["w_k"], attention["w_scale_k"], attention["w_scale2_k"],
                kv_dim_start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows),
                "dfm_kctx", banks=layer_banks,
            ).reshape(rows, kv_heads_per_core, head_dim)
            v_ctx = project_component(
                shared_ctx_scaled, shared_ctx_rms,
                attention["w_v"], attention["w_scale_v"], attention["w_scale2_v"],
                kv_dim_start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows),
                "dfm_vctx", banks=layer_banks,
            ).reshape(rows, kv_heads_per_core, head_dim)
            k_ctx = ax.dsl.create_tensor(proj_k_ctx.shape, dtype=ax.bf16, name="dfm_kctx_rot")
            rope_impl(rmsnorm(proj_k_ctx, k_norm_local), ctx_cos, ctx_sin, r=k_ctx, rotary_dim=head_dim, banks=layer_banks)
            store_paged_kv(k_ctx, kv, ctx_loc_l, 0, kv_head_start, banks=layer_banks)
            store_paged_kv(v_ctx, kv, ctx_loc_l, 1, kv_head_start, banks=layer_banks)
            return (st,)

        ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, do_store, one, _store_all, zero, unroll_factor=1)
        axd.pub(kv)
        axd.sub(kv)

        # 2. DFlash2 attn norm + dynamic conv + shared Q/K/V proj + per-slot non-causal FlashAttention + shared O proj.
        current = ax.dsl.create_tensor((rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="dfm_in")
        activation = ax.dsl.create_tensor((rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="dfm_out")

        attn_norm = _dflash2_rmsnorm(
            hidden_in, attention["w_norm_attn"], core, cores, hidden_size, rows, width, owned, "dfm_an", banks=layer_banks
        )
        attn_dyn = _project_conv_dyn_bank(
            attn_norm, df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, core, layer_banks
        )
        ab = load_tile(df2_attn_conv_base[0:1, :, owned].reshape(4, width), banks=layer_banks)
        conv_in = _dflash2_apply_conv_local_multi(
            attn_norm[:, owned], attn_dyn[:, 0:32], attn_dyn[:, 32:64], ab[0:1, :], ab[1:2, :], num_slots, slot_tokens, width
        )
        ax.dsl.move(conv_in, r=current[:, owned])
        axd.pub(current)
        axd.sub(current)

        shared_x = current.reshape(1, rows, hidden_size)
        ones_rms = ax.dsl.full((1, rows, 1), ax.fp32, 1.0)
        proj_q = project_component(
            shared_x, ones_rms,
            attention["w_q"], attention["w_scale_q"], attention["w_scale2_q"],
            q_dim_start, q_heads_per_core * head_dim, min(32, rows),
            "dfm_q", banks=layer_banks,
        ).reshape(rows, q_heads_per_core, head_dim)
        proj_k = project_component(
            shared_x, ones_rms,
            attention["w_k"], attention["w_scale_k"], attention["w_scale2_k"],
            kv_dim_start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows),
            "dfm_k", banks=layer_banks,
        ).reshape(rows, kv_heads_per_core, head_dim)
        v = project_component(
            shared_x, ones_rms,
            attention["w_v"], attention["w_scale_v"], attention["w_scale2_v"],
            kv_dim_start, kv_heads_per_core * head_dim, min(_KV_PROJECTION_TOKEN_TILE, rows),
            "dfm_v", banks=layer_banks,
        ).reshape(rows, kv_heads_per_core, head_dim)

        noise_pos_l = ax.dsl.load(noise_position_ids)
        noise_cos, noise_sin = gather_rope_cos_sin(
            cos_noise, sin_noise, noise_pos_l, rows, (16, 24, 24), False, False, None, banks=layer_banks
        )
        k = ax.dsl.create_tensor(proj_k.shape, dtype=ax.bf16, name="dfm_krot")
        rope_impl(rmsnorm(proj_k, k_norm_local), noise_cos, noise_sin, r=k, rotary_dim=head_dim, banks=layer_banks)
        q = ax.dsl.create_tensor(proj_q.shape, dtype=ax.bf16, name="dfm_qrot")
        rope_impl(rmsnorm(proj_q, q_norm_local), noise_cos, noise_sin, r=q, rotary_dim=head_dim, banks=layer_banks)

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
                kv, indices_ocm, page_start_s, history_pages_s,
                kv_head_start, banks=layer_banks, is_causal=False, valid_kv_len=vlen_s,
            )
            slot_attns.append(attn_s)

        local_heads = ax.dsl.concat(*slot_attns, dim=0)
        project_attention_output(
            local_heads,
            attention["w_o"], attention["w_scale_o"], attention["w_scale2_o"],
            activation.reshape(1, rows, hidden_size), activation_dtype, core, cores,
            q_dim_start, width, banks=layer_banks,
        )
        axd.pub(activation)
        axd.sub(activation)

        # 3. DFlash2 attn output conv + Dense SwiGLU MLP + FFN output conv.
        attn_conv_out = _dflash2_apply_conv_local_multi(
            activation[:, owned], attn_dyn[:, 64:96], attn_dyn[:, 96:128], ab[2:3, :], ab[3:4, :], num_slots, slot_tokens, width
        )
        ffn_inp = ax.dsl.add(hidden_in, attn_conv_out, output_dtype=activation_dtype)
        ffn_norm = _dflash2_rmsnorm(
            ffn_inp, mlp["w_norm"], core, cores, hidden_size, rows, width, owned, "dfm_fn", banks=layer_banks
        )
        ffn_dyn = _project_conv_dyn_bank(
            ffn_norm, df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, core, layer_banks
        )
        fb = load_tile(df2_ffn_conv_base[0:1, :, owned].reshape(4, width), banks=layer_banks)
        ffn_conv_in = _dflash2_apply_conv_local_multi(
            ffn_norm[:, owned], ffn_dyn[:, 0:32], ffn_dyn[:, 32:64], fb[0:1, :], fb[1:2, :], num_slots, slot_tokens, width
        )
        ax.dsl.move(ffn_conv_in, r=current[:, owned])
        axd.pub(current)
        axd.sub(current)

        mlp_no_norm = dict(mlp, w_norm=None)
        dense_mlp(
            current.reshape(1, rows, hidden_size),
            residual=None,
            output=activation.reshape(1, rows, hidden_size),
            residual_buffer=None,
            tile_size=[min(32, rows)],
            banks=layer_banks,
            **mlp_no_norm,
        )
        axd.pub(activation)
        axd.sub(activation)

        ffn_conv_out = _dflash2_apply_conv_local_multi(
            activation[:, owned], ffn_dyn[:, 64:96], ffn_dyn[:, 96:128], fb[2:3, :], fb[3:4, :], num_slots, slot_tokens, width
        )
        hidden_out = ax.dsl.add(ffn_inp, ffn_conv_out, output_dtype=activation_dtype)
        return (hidden_out,)

    (result,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, layer_body, hidden, unroll_factor=1)
    ax.dsl.store(result, r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    rmsnorm_gemm(
        output,
        norm_weight=lm_norm_weight,
        b_t=lm_head_weight,
        b_scale=lm_head_scale,
        b_scale2=lm_head_scale2,
        bias=None,
        output=None,
        normalized_ddr=head_x,
        eps=1e-6,
        tile_size=(rows, 256, rows),
        argmax_ids=draft_ids,
        topk_vals=draft_topk_vals,
        topk_ids=draft_topk_ids,
        store_output=False,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_2x8_layers(
    noise_embedding,
    *,
    ctx_raw, ctx_valid, ctx_position_ids, ctx_cache_location,
    noise_position_ids, indptr, indices, valid_kv_len, kv_pool,
    cos_ctx, sin_ctx, cos_noise, sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q, b0_attn_w_scale_q, b0_attn_w_scale2_q, b0_attn_w_zeropoint_q, b0_attn_w_norm_q,
    b0_attn_w_k, b0_attn_w_scale_k, b0_attn_w_scale2_k, b0_attn_w_zeropoint_k, b0_attn_w_norm_k,
    b0_attn_w_v, b0_attn_w_scale_v, b0_attn_w_scale2_v, b0_attn_w_zeropoint_v,
    b0_attn_w_o, b0_attn_w_scale_o, b0_attn_w_scale2_o, b0_attn_w_zeropoint_o,
    b0_mlp_w_norm, b0_mlp_input_permutation=None,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1=None,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2=None,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3=None,
    lm_norm_weight, lm_head_weight, lm_head_scale, lm_head_scale2,
    df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
    df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
    output, draft_ids, draft_topk_vals, draft_topk_ids, head_x,
    layout,
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith("b0_") and v is not None}
    _dflash2_draft_multi_impl(
        2, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_position_ids=ctx_position_ids, ctx_cache_location=ctx_cache_location,
        noise_position_ids=noise_position_ids, indptr=indptr, indices=indices, valid_kv_len=valid_kv_len,
        kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w, weights=weights,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight, lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        output=output, draft_ids=draft_ids, draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids, head_x=head_x,
        layout=layout,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_4x8_layers(
    noise_embedding,
    *,
    ctx_raw, ctx_valid, ctx_position_ids, ctx_cache_location,
    noise_position_ids, indptr, indices, valid_kv_len, kv_pool,
    cos_ctx, sin_ctx, cos_noise, sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q, b0_attn_w_scale_q, b0_attn_w_scale2_q, b0_attn_w_zeropoint_q, b0_attn_w_norm_q,
    b0_attn_w_k, b0_attn_w_scale_k, b0_attn_w_scale2_k, b0_attn_w_zeropoint_k, b0_attn_w_norm_k,
    b0_attn_w_v, b0_attn_w_scale_v, b0_attn_w_scale2_v, b0_attn_w_zeropoint_v,
    b0_attn_w_o, b0_attn_w_scale_o, b0_attn_w_scale2_o, b0_attn_w_zeropoint_o,
    b0_mlp_w_norm, b0_mlp_input_permutation=None,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1=None,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2=None,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3=None,
    lm_norm_weight, lm_head_weight, lm_head_scale, lm_head_scale2,
    df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
    df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
    output, draft_ids, draft_topk_vals, draft_topk_ids, head_x,
    layout,
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith("b0_") and v is not None}
    _dflash2_draft_multi_impl(
        4, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_position_ids=ctx_position_ids, ctx_cache_location=ctx_cache_location,
        noise_position_ids=noise_position_ids, indptr=indptr, indices=indices, valid_kv_len=valid_kv_len,
        kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w, weights=weights,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight, lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        output=output, draft_ids=draft_ids, draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids, head_x=head_x,
        layout=layout,
    )
    return output


@ax.builder(run_mode=RUN_MODE)
def dflash2_draft_8x8_layers(
    noise_embedding,
    *,
    ctx_raw, ctx_valid, ctx_position_ids, ctx_cache_location,
    noise_position_ids, indptr, indices, valid_kv_len, kv_pool,
    cos_ctx, sin_ctx, cos_noise, sin_noise,
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q, b0_attn_w_scale_q, b0_attn_w_scale2_q, b0_attn_w_zeropoint_q, b0_attn_w_norm_q,
    b0_attn_w_k, b0_attn_w_scale_k, b0_attn_w_scale2_k, b0_attn_w_zeropoint_k, b0_attn_w_norm_k,
    b0_attn_w_v, b0_attn_w_scale_v, b0_attn_w_scale2_v, b0_attn_w_zeropoint_v,
    b0_attn_w_o, b0_attn_w_scale_o, b0_attn_w_scale2_o, b0_attn_w_zeropoint_o,
    b0_mlp_w_norm, b0_mlp_input_permutation=None,
    b0_mlp_w1, b0_mlp_w_scale1, b0_mlp_w_scale2_1, b0_mlp_w_zp_scale1=None,
    b0_mlp_w2, b0_mlp_w_scale2, b0_mlp_w_scale2_2, b0_mlp_w_zp_scale2=None,
    b0_mlp_w3, b0_mlp_w_scale3, b0_mlp_w_scale2_3, b0_mlp_w_zp_scale3=None,
    lm_norm_weight, lm_head_weight, lm_head_scale, lm_head_scale2,
    df2_attn_conv_w, df2_attn_conv_scale, df2_attn_conv_scale2, df2_attn_conv_base,
    df2_ffn_conv_w, df2_ffn_conv_scale, df2_ffn_conv_scale2, df2_ffn_conv_base,
    output, draft_ids, draft_topk_vals, draft_topk_ids, head_x,
    layout,
):
    weights = {k: v for k, v in locals().copy().items() if k.startswith("b0_") and v is not None}
    _dflash2_draft_multi_impl(
        8, noise_embedding,
        ctx_raw=ctx_raw, ctx_valid=ctx_valid, ctx_position_ids=ctx_position_ids, ctx_cache_location=ctx_cache_location,
        noise_position_ids=noise_position_ids, indptr=indptr, indices=indices, valid_kv_len=valid_kv_len,
        kv_pool=kv_pool,
        cos_ctx=cos_ctx, sin_ctx=sin_ctx, cos_noise=cos_noise, sin_noise=sin_noise,
        hidden_norm_w=hidden_norm_w, weights=weights,
        lm_norm_weight=lm_norm_weight, lm_head_weight=lm_head_weight, lm_head_scale=lm_head_scale, lm_head_scale2=lm_head_scale2,
        df2_attn_conv_w=df2_attn_conv_w, df2_attn_conv_scale=df2_attn_conv_scale,
        df2_attn_conv_scale2=df2_attn_conv_scale2, df2_attn_conv_base=df2_attn_conv_base,
        df2_ffn_conv_w=df2_ffn_conv_w, df2_ffn_conv_scale=df2_ffn_conv_scale,
        df2_ffn_conv_scale2=df2_ffn_conv_scale2, df2_ffn_conv_base=df2_ffn_conv_base,
        output=output, draft_ids=draft_ids, draft_topk_vals=draft_topk_vals, draft_topk_ids=draft_topk_ids, head_x=head_x,
        layout=layout,
    )
    return output
