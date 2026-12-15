"""DFlash 6-layer non-causal block-diffusion draft kernels for Qwen3.6-35B-A3B on AX8860 (4 cores).

Architecture (z-lab/Qwen3.6-35B-A3B-DFlash):
  - num_hidden_layers = 6 (all Dense SwiGLU, H=2048, I=6144)
  - num_attention_heads = 32, num_key_value_heads = 8, head_dim = 128, QK-Norm, RoPE
  - hidden_norm applied once to fc-projected target context features [C, H]
  - Each layer:
      1. Projects target_hidden (already hidden_norm'd, NOT layer input_layernorm'd)
         with k_proj (+ k_norm + RoPE) and v_proj, scattering valid_ctx rows into
         the layer's paged Draft KV pool.
      2. Projects noise_embedding (after input_layernorm) to q/k_noise/v_noise,
         runs NON-CAUSAL paged FlashAttention over all valid Draft KV history
         plus ephemeral OCM (k_noise, v_noise) without writing noise KV to cache.
      3. Runs Dense NVFP4 SwiGLU MLP (H=2048, I=6144).
  - Final RMSNorm + NVFP4 LM Head (full 248,320 or 65,536 shortlist) + 4-core ArgMax.

Provides two AX8860 4-core entry kernels:
  - dflash_draft_layers: 6-layer fused block draft (B=8 or B=16) + incremental
    context KV append (0..B rows) + optional fused LM Head & ArgMax.
  - dflash_ctx_prefill_layers: 6-layer context KV prefill (C=16..256 rows) to
    populate Draft KV cache after Target prompt prefill.
"""
from __future__ import annotations
from ax_kernels.models.bank_access import load_tile

import math

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from kernels.flash_attn_fp8 import (
    dflash_store_context_kv,
    prefill_attention_tile,
    prepare_shared_projection_input,
)
from ax_kernels.config import CORE_NUM, GRID, RUN_MODE
from kernels.lm_head_online import rmsnorm_gemm
from kernels.mlp_dflash2 import dense_mlp
from ax_kernels.models.weights import block_arguments, block_layer, block_stages

ARGMAX_VOCAB_ALIGN = 65536


def _argmax_rows(logits, output_ids):
    """4-core vocabulary ArgMax over [M, V] FP32 logits -> [M] INT32 token IDs."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, vocab = logits.shape
    max_id = vocab - 1
    chunk_count = max(4, math.ceil(vocab / ARGMAX_VOCAB_ALIGN))
    chunk_width = math.ceil(vocab / chunk_count)
    chunk_count = math.ceil(vocab / chunk_width)
    row_tile = min(rows, 4)

    for r0 in range(0, rows, row_tile):
        r1 = min(rows, r0 + row_tile)
        rm = r1 - r0
        r_slice = slice(r0, r1)
        shared_vals = ax.dsl.create_tensor(
            (rm, chunk_count), logits.dtype, ax.MemoryType.SHARED_OCM, name=f"df_argmax_vals_{r0}"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rm, chunk_count), ax.int32, ax.MemoryType.SHARED_OCM, name=f"df_argmax_idxs_{r0}"
        )
        for chunk_id in range(core_id, chunk_count, core_num):
            v0 = chunk_id * chunk_width
            v1 = min(vocab, v0 + chunk_width)
            tile = ax.dsl.load(logits[r_slice, v0:v1])
            dest_idx = shared_idxs[:, chunk_id : chunk_id + 1]
            idx = ax.dsl.argmax(tile, dim=1, keepdim=1)
            ax.dsl.gather(tile, idx, dim=1, r=shared_vals[:, chunk_id : chunk_id + 1])
            if v0 != 0:
                ax.dsl.add(idx, ax.dsl.full(shape=(1,), dtype=ax.int32, fill_value=v0), r=dest_idx)
            else:
                ax.dsl.move(idx, r=dest_idx)
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core_id == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
            result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rm)
            result = ax.dsl.clip(result, min=0, max=max_id)
            ax.dsl.store(r=output_ids[r_slice], x=result)
    axd.pub(output_ids)
    axd.sub(output_ids)


def _dflash2_rmsnorm(x_local, w_norm_ddr, core, cores, hidden_size, rows, width, owned, name_prefix, banks=None):
    """4-core RMSNorm over owned hidden shard [rows, width] -> SHARED_OCM [rows, hidden_size] BF16."""
    w_local = load_tile(w_norm_ddr[owned], banks=banks)
    sq_shared = ax.dsl.create_tensor((cores, rows, 1), ax.fp32, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_sq")
    ax.dsl.sum(
        ax.dsl.mul(x_local, x_local, output_dtype=ax.fp32),
        dim=-1,
        keepdim=True,
        output_dtype=ax.fp32,
        r=sq_shared[core : core + 1].reshape(rows, 1),
    )
    axd.pub(sq_shared)
    axd.sub(sq_shared)
    sq = sq_shared[0:1].reshape(rows, 1)
    for owner in range(1, cores):
        sq = ax.dsl.add(sq, sq_shared[owner : owner + 1].reshape(rows, 1))
    rms = ax.dsl.sqrt(
        ax.dsl.add(
            ax.dsl.div(sq, ax.dsl.full((1,), ax.fp32, float(hidden_size)), output_dtype=ax.fp32),
            ax.dsl.full((1,), ax.fp32, 1e-6),
            output_dtype=ax.fp32,
        ),
        output_dtype=ax.fp32,
    )
    norm_shared = ax.dsl.create_tensor((rows, hidden_size), ax.bf16, ax.MemoryType.SHARED_OCM, name=f"{name_prefix}_norm")
    ax.dsl.mul(ax.dsl.div(x_local, rms, output_dtype=ax.fp32), w_local, r=norm_shared[:, owned], output_dtype=ax.bf16)
    axd.pub(norm_shared)
    axd.sub(norm_shared)
    return norm_shared


def _dflash2_apply_conv_local(x_local, dyn_t0, dyn_t1, base_t0, base_t1, rows, width, group_size=16):
    """Apply 2-tap grouped dynamic conv on core's owned [rows, width] shard (zero cross-core sync!).
    dyn_t0/dyn_t1: [rows, n_groups_local] BF16, base_t0/base_t1: [1, width] BF16.
    """
    n_groups_local = width // group_size
    c0 = ax.dsl.expand(dyn_t0.reshape(rows, n_groups_local, 1), shape=(rows, n_groups_local, group_size)).reshape(rows, width)
    c1 = ax.dsl.expand(dyn_t1.reshape(rows, n_groups_local, 1), shape=(rows, n_groups_local, group_size)).reshape(rows, width)
    w0 = ax.dsl.add(c0, base_t0, output_dtype=ax.fp32)
    w1 = ax.dsl.add(c1, base_t1, output_dtype=ax.fp32)
    out = ax.dsl.mul(w0, x_local, output_dtype=ax.fp32)
    x_prev = ax.dsl.create_tensor((rows, width), x_local.dtype)
    ax.dsl.move(ax.dsl.zeros((1, width), x_local.dtype), r=x_prev[0:1, :])
    ax.dsl.move(x_local[0 : rows - 1, :], r=x_prev[1:rows, :])
    return ax.dsl.add(out, ax.dsl.mul(w1, x_prev, output_dtype=ax.fp32), output_dtype=x_local.dtype)


def _dflash2_project_conv_dyn(x_norm_shared, conv_w, conv_scale, conv_scale2, core):
    """Project core's 128 dynamic conv coefficients [rows, 128] = (side=2, tap=2, 32 groups)."""
    row_slice = slice(core * 128, (core + 1) * 128)
    w = ax.dsl.load(conv_w[row_slice, :])
    ws = ax.dsl.load(conv_scale[row_slice, :]) if conv_scale is not None else None
    ws2 = ax.dsl.load(conv_scale2) if conv_scale2 is not None else None
    return ax.dsl.matmul(
        x_norm_shared,
        w,
        w_scale=ws,
        w_scale2=ws2,
        transposed=True,
        output_dtype=ax.bf16,
    )

@ax.builder(run_mode=RUN_MODE)
def dflash_draft_layers(
    # Inputs and runtime metadata.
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
    kv_pool_page_count=None,
    kv_pool_layer_start_addr=None,
    cos_ctx,
    sin_ctx,
    cos_noise,
    sin_noise,
    # Weights.
    hidden_norm_w,
    b0_attn_w_norm_attn,
    b0_attn_w_q,
    b0_attn_w_scale_q,
    b0_attn_w_scale2_q,
    b0_attn_w_zeropoint_q,
    b0_attn_w_norm_q,
    b0_attn_w_k,
    b0_attn_w_scale_k,
    b0_attn_w_scale2_k,
    b0_attn_w_zeropoint_k,
    b0_attn_w_norm_k,
    b0_attn_w_v,
    b0_attn_w_scale_v,
    b0_attn_w_scale2_v,
    b0_attn_w_zeropoint_v,
    b0_attn_w_o,
    b0_attn_w_scale_o,
    b0_attn_w_scale2_o,
    b0_attn_w_zeropoint_o,
    b0_mlp_w_norm,
    b0_mlp_input_permutation=None,
    b0_mlp_w1,
    b0_mlp_w_scale1,
    b0_mlp_w_scale2_1,
    b0_mlp_w_zp_scale1=None,
    b0_mlp_w2,
    b0_mlp_w_scale2,
    b0_mlp_w_scale2_2,
    b0_mlp_w_zp_scale2=None,
    b0_mlp_w3,
    b0_mlp_w_scale3,
    b0_mlp_w_scale2_3,
    b0_mlp_w_zp_scale3=None,
    lm_norm_weight=None,
    lm_head_weight=None,
    lm_head_scale=None,
    lm_head_scale2=None,
    # Optional DFlash2 2-tap grouped dynamic conv weights (unrolled static layer index).
    df2_attn_conv_w=None,
    df2_attn_conv_scale=None,
    df2_attn_conv_scale2=None,
    df2_attn_conv_base=None,
    df2_ffn_conv_w=None,
    df2_ffn_conv_scale=None,
    df2_ffn_conv_scale2=None,
    df2_ffn_conv_base=None,
    # Outputs and workspace.
    output,
    draft_logits=None,
    draft_ids=None,
    draft_topk_vals=None,
    draft_topk_ids=None,
    head_x=None,
    # Configuration.
    layout,
    swa_layers=0,
    sliding_window_pages=16,
):
    """6-layer fused DFlash block-diffusion draft forward (B=8 or B=16).

    Appends ctx_valid (0..B) newly committed Target context rows into Draft KV,
    runs 6 layers of non-causal block attention + Dense SwiGLU MLP, and
    optionally runs final RMSNorm + NVFP4 LM Head + 4-core ArgMax.
    """
    rows, hidden_size = noise_embedding.shape
    ctx_rows = ctx_raw.shape[0]
    activation_dtype = noise_embedding.dtype
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4
    assert rows % cores == 0 and ctx_rows % cores == 0 and hidden_size % cores == 0
    width = hidden_size // cores
    owned = slice(core * width, (core + 1) * width)

    weights = {name: value for name, value in locals().copy().items() if name.startswith("b0_") and value is not None}
    banks = dict(weights, kv_pool=kv_pool)
    input_banks = {value.name: value for value in banks.values()}
    (stage,) = block_stages(layout, banks)
    layers = stage[2]["w_norm"].shape[0]
    kv_page_count = ax.dsl.load(kv_pool_page_count) if kv_pool_page_count is not None else None
    kv_layer_bases = None
    if kv_pool_layer_start_addr is not None:
        kv_layer_bases = ax.dsl.load(kv_pool_layer_start_addr)

    # Folded hidden_norm over ctx_raw once; all 6 layers share (shared_ctx_scaled, shared_ctx_rms).
    ctx_rows_per_core = ctx_rows // cores
    ctx_row_slice = (slice(None), slice(core * ctx_rows_per_core, (core + 1) * ctx_rows_per_core), slice(None))
    _, shared_ctx_scaled, shared_ctx_rms = prepare_shared_projection_input(
        ctx_raw.reshape(1, ctx_rows, hidden_size),
        hidden_norm_w,
        ctx_row_slice,
        residual=None,
        post_residual_addition=None,
        query_indices=None,
        output=None,
        banks=input_banks,
    )

    hidden = ax.dsl.load(noise_embedding[:, owned])
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, layers)

    use_dflash2 = df2_attn_conv_w is not None

    def layer_body(layer, hidden, *, swa_pages=None, layer_idx=None):
        (kv, attention, mlp), layer_banks = block_layer(
            stage, layer, input_banks, kv_page_count=kv_page_count, kv_layer_start_addr=kv_layer_bases
        )
        # 1. Append ctx_valid committed Target context features to this layer's Draft KV pool.
        dflash_store_context_kv(
            shared_ctx_scaled,
            shared_ctx_rms,
            position_ids=ctx_position_ids,
            cache_location=ctx_cache_location,
            valid_tokens=ctx_valid,
            paged_kv_cache=kv,
            w_k=attention["w_k"],
            w_scale_k=attention["w_scale_k"],
            w_scale2_k=attention["w_scale2_k"],
            k_norm_w=attention["w_norm_k"],
            w_v=attention["w_v"],
            w_scale_v=attention["w_scale_v"],
            w_scale2_v=attention["w_scale2_v"],
            cos=cos_ctx,
            sin=sin_ctx,
            partial_rotary_factor=1.0,
            apply_qk_norm=True,
            core_id=core,
            core_count=cores,
            banks=layer_banks,
        )

        # 2. Non-causal block diffusion attention (history KV + ephemeral OCM noise KV).
        current = ax.dsl.create_tensor(
            (rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="df_layer_input"
        )
        activation = ax.dsl.create_tensor(
            (rows, hidden_size), activation_dtype, ax.MemoryType.SHARED_OCM, name="df_attn_out"
        )
        if use_dflash2:
            assert layer_idx is not None, "DFlash2 requires unrolled layers (swa_layers > 0)"
            attn_norm = _dflash2_rmsnorm(
                hidden, attention["w_norm_attn"], core, cores, hidden_size, rows, width, owned, f"df2_an_{layer_idx}", banks=layer_banks
            )
            attn_dyn = _dflash2_project_conv_dyn(
                attn_norm,
                df2_attn_conv_w[layer_idx : layer_idx + 1].reshape(512, df2_attn_conv_w.shape[-1]),
                None if df2_attn_conv_scale is None else df2_attn_conv_scale[layer_idx : layer_idx + 1].reshape(512, df2_attn_conv_scale.shape[-1]),
                None if df2_attn_conv_scale2 is None else df2_attn_conv_scale2[layer_idx : layer_idx + 1].reshape(1),
                core,
            )
            ab = ax.dsl.load(df2_attn_conv_base[layer_idx : layer_idx + 1, :, owned].reshape(4, width))
            conv_in = _dflash2_apply_conv_local(
                attn_norm[:, owned], attn_dyn[:, 0:32], attn_dyn[:, 32:64], ab[0:1, :], ab[1:2, :], rows, width
            )
            ax.dsl.move(conv_in, r=current[:, owned])
            axd.pub(current)
            axd.sub(current)
            attn_norm_arg = None
        else:
            ax.dsl.move(hidden, r=current[:, owned])
            axd.pub(current)
            axd.sub(current)
            attn_norm_arg = attention["w_norm_attn"]

        prefill_attention_tile(
            current.reshape(1, rows, hidden_size),
            position_ids=noise_position_ids,
            valid_tokens=None,
            residual=None,
            post_residual_addition=None,
            paged_kv_cache=kv,
            indptr=indptr,
            indices=indices,
            cache_location=None,
            kv_write_page_cursor=None,
            x_norm_w=attn_norm_arg,
            w_q=attention["w_q"],
            w_scale_q=attention["w_scale_q"],
            w_scale2_q=attention["w_scale2_q"],
            w_zeropoint_q=attention["w_zeropoint_q"],
            q_norm_w=attention["w_norm_q"],
            w_k=attention["w_k"],
            w_scale_k=attention["w_scale_k"],
            w_scale2_k=attention["w_scale2_k"],
            w_zeropoint_k=attention["w_zeropoint_k"],
            k_norm_w=attention["w_norm_k"],
            w_v=attention["w_v"],
            w_scale_v=attention["w_scale_v"],
            w_scale2_v=attention["w_scale2_v"],
            w_zeropoint_v=attention["w_zeropoint_v"],
            w_o=attention["w_o"],
            w_scale_o=attention["w_scale_o"],
            w_scale2_o=attention["w_scale2_o"],
            w_zeropoint_o=attention["w_zeropoint_o"],
            cos=cos_noise,
            sin=sin_noise,
            cos_sin_cache=None,
            output=activation.reshape(1, rows, hidden_size),
            kv_page_out=None,
            has_mrope=False,
            partial_rotary_factor=1.0,
            attn_output_gate=False,
            apply_qk_norm=True,
            core_id=core,
            core_count=cores,
            banks=layer_banks,
            is_causal=False,
            valid_kv_len=valid_kv_len,
            store_kv=False,
            sliding_window_pages=swa_pages,
        )
        axd.pub(activation)
        axd.sub(activation)

        # 3. Dense SwiGLU MLP (H=2048, I=6144).
        if use_dflash2:
            attn_conv_out = _dflash2_apply_conv_local(
                activation[:, owned], attn_dyn[:, 64:96], attn_dyn[:, 96:128], ab[2:3, :], ab[3:4, :], rows, width
            )
            ffn_inp = ax.dsl.add(hidden, attn_conv_out, output_dtype=activation_dtype)
            ffn_norm = _dflash2_rmsnorm(
                ffn_inp, mlp["w_norm"], core, cores, hidden_size, rows, width, owned, f"df2_fn_{layer_idx}", banks=layer_banks
            )
            ffn_dyn = _dflash2_project_conv_dyn(
                ffn_norm,
                df2_ffn_conv_w[layer_idx : layer_idx + 1].reshape(512, df2_ffn_conv_w.shape[-1]),
                None if df2_ffn_conv_scale is None else df2_ffn_conv_scale[layer_idx : layer_idx + 1].reshape(512, df2_ffn_conv_scale.shape[-1]),
                None if df2_ffn_conv_scale2 is None else df2_ffn_conv_scale2[layer_idx : layer_idx + 1].reshape(1),
                core,
            )
            fb = ax.dsl.load(df2_ffn_conv_base[layer_idx : layer_idx + 1, :, owned].reshape(4, width))
            ffn_conv_in = _dflash2_apply_conv_local(
                ffn_norm[:, owned], ffn_dyn[:, 0:32], ffn_dyn[:, 32:64], fb[0:1, :], fb[1:2, :], rows, width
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
                tile_size=[rows],
                banks=layer_banks,
                **mlp_no_norm,
            )
            axd.pub(activation)
            axd.sub(activation)
            ffn_conv_out = _dflash2_apply_conv_local(
                activation[:, owned], ffn_dyn[:, 64:96], ffn_dyn[:, 96:128], fb[2:3, :], fb[3:4, :], rows, width
            )
            ax.dsl.add(ffn_inp, ffn_conv_out, r=hidden, output_dtype=activation_dtype)
        else:
            dense_mlp(
                activation.reshape(1, rows, hidden_size),
                residual=None,
                output=activation.reshape(1, rows, hidden_size),
                residual_buffer=hidden,
                tile_size=[rows],
                banks=layer_banks,
                **mlp,
            )
            axd.pub(activation)
            axd.sub(activation)
            ax.dsl.move(activation[:, owned], r=hidden)
        return (hidden,)

    if swa_layers > 0 or use_dflash2:
        result = hidden
        for li in range(layers):
            li_t = ax.dsl.full((1,), ax.int32, li)
            swp = sliding_window_pages if li < swa_layers else None
            (result,) = layer_body(li_t, result, swa_pages=swp, layer_idx=li)
    else:
        (result,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, layer_body, hidden, unroll_factor=1)
    ax.dsl.store(result, r=output[:, owned])
    axd.pub(output)
    axd.sub(output)

    if lm_head_weight is not None:
        tile_m = min(rows, 16)
        rmsnorm_gemm(
            output,
            norm_weight=lm_norm_weight,
            b_t=lm_head_weight,
            b_scale=lm_head_scale,
            b_scale2=lm_head_scale2,
            bias=None,
            output=draft_logits,
            normalized_ddr=head_x,
            eps=1e-6,
            tile_size=(tile_m, 256, tile_m),
            argmax_ids=draft_ids,
            topk_vals=draft_topk_vals,
            topk_ids=draft_topk_ids,
            store_output=(draft_logits is not None),
        )
    return output


@ax.builder(run_mode=RUN_MODE)
def dflash_ctx_prefill_layers(
    # Inputs and runtime metadata.
    ctx_raw,
    *,
    ctx_valid,
    ctx_position_ids,
    ctx_cache_location,
    kv_pool,
    kv_pool_page_count=None,
    kv_pool_layer_start_addr=None,
    cos_ctx,
    sin_ctx,
    # Weights.
    hidden_norm_w,
    b0_attn_w_k,
    b0_attn_w_scale_k,
    b0_attn_w_scale2_k,
    b0_attn_w_norm_k,
    b0_attn_w_v,
    b0_attn_w_scale_v,
    b0_attn_w_scale2_v,
    # Dummy output to satisfy builder signature.
    done_out,
    # Configuration.
    layout,
):
    """Populate 6-layer Draft KV cache from a chunk of Target prompt context features (C=16..256)."""
    ctx_rows, hidden_size = ctx_raw.shape
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and ctx_rows % cores == 0 and hidden_size % cores == 0

    weights = {name: value for name, value in locals().copy().items() if name.startswith("b0_") and value is not None}
    banks = dict(weights, kv_pool=kv_pool)
    input_banks = {value.name: value for value in banks.values()}
    (stage,) = block_stages(layout, banks)
    layers = stage[1]["w_k"].shape[0]
    kv_page_count = ax.dsl.load(kv_pool_page_count) if kv_pool_page_count is not None else None
    kv_layer_bases = ax.dsl.load(kv_pool_layer_start_addr) if kv_pool_layer_start_addr is not None else None

    ctx_rows_per_core = ctx_rows // cores
    ctx_row_slice = (slice(None), slice(core * ctx_rows_per_core, (core + 1) * ctx_rows_per_core), slice(None))
    _, shared_ctx_scaled, shared_ctx_rms = prepare_shared_projection_input(
        ctx_raw.reshape(1, ctx_rows, hidden_size),
        hidden_norm_w,
        ctx_row_slice,
        residual=None,
        post_residual_addition=None,
        query_indices=None,
        output=None,
        banks=input_banks,
    )

    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, layers)
    state = ax.dsl.zeros((1,), ax.int32)

    def layer_body(layer, st):
        (kv, attention, _), layer_banks = block_layer(
            stage, layer, input_banks, kv_page_count=kv_page_count, kv_layer_start_addr=kv_layer_bases
        )
        dflash_store_context_kv(
            shared_ctx_scaled,
            shared_ctx_rms,
            position_ids=ctx_position_ids,
            cache_location=ctx_cache_location,
            valid_tokens=ctx_valid,
            paged_kv_cache=kv,
            w_k=attention["w_k"],
            w_scale_k=attention["w_scale_k"],
            w_scale2_k=attention["w_scale2_k"],
            k_norm_w=attention["w_norm_k"],
            w_v=attention["w_v"],
            w_scale_v=attention["w_scale_v"],
            w_scale2_v=attention["w_scale2_v"],
            cos=cos_ctx,
            sin=sin_ctx,
            partial_rotary_factor=1.0,
            apply_qk_norm=True,
            core_id=core,
            core_count=cores,
            banks=layer_banks,
        )
        return (st,)

    ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, stop, one, layer_body, state, unroll_factor=1)
    if core == 0:
        ax.dsl.store(one, r=done_out)
    axd.pub(done_out)
    axd.sub(done_out)
    return done_out


@ax.builder(run_mode=RUN_MODE)
def dflash_fc_proj(
    dflash_taps,
    *,
    fc_w,
    fc_scale,
    fc_scale2,
    ctx_raw,
):
    """4-core AX8860 NVFP4 DFlash FC projection: [9, T, 2048] BF16 -> [T, 2048] BF16.

    Reads slots 0..7 directly zero-copy from Target verify_dflash `dflash_taps` CMM
    (ignoring sentinel slot 8) and projects with per-tap NVFP4 weights:
      fc_w      : [8, 2048, 2048] NVFP4 (packed [8, 2048, 1024])
      fc_scale  : [8, 2048, 128]  FP8_E4M3
      fc_scale2 : [8]             FP32
    Outputs:
      ctx_raw   : [T, 2048]       BF16
    """
    tap_slots, rows, hidden_size = dflash_taps.shape
    num_taps = fc_w.shape[0]
    out_dim = fc_w.shape[1]
    core, cores = ax.program_id(0), ax.num_programs(0)
    assert cores == 4 and tap_slots >= num_taps and out_dim == hidden_size and out_dim % cores == 0

    out_per_core = out_dim // cores
    tile_n = 128 if rows > 64 else 256
    assert out_per_core % tile_n == 0
    tile_m = min(rows, 32)
    assert rows % tile_m == 0

    core_n0 = core * out_per_core
    for r0 in range(0, rows, tile_m):
        r_slice = slice(r0, r0 + tile_m)
        for n_off in range(0, out_per_core, tile_n):
            n_slice = slice(core_n0 + n_off, core_n0 + n_off + tile_n)
            acc = None
            for tap in range(num_taps):
                x_tile = ax.dsl.load(dflash_taps[tap : tap + 1, r_slice, :].reshape(tile_m, hidden_size))
                w_tile = ax.dsl.load(fc_w[tap : tap + 1, n_slice, :].reshape(tile_n, hidden_size))
                s_tile = ax.dsl.load(fc_scale[tap : tap + 1, n_slice, :].reshape(tile_n, hidden_size // 16))
                s2_tile = ax.dsl.load(fc_scale2[tap : tap + 1])
                part = ax.dsl.matmul(
                    x_tile,
                    w_tile,
                    w_scale=s_tile,
                    w_scale2=s2_tile,
                    transposed=True,
                    output_dtype=ax.fp32,
                )
                if acc is None:
                    acc = part
                elif tap == num_taps - 1:
                    acc = ax.dsl.add(acc, part, output_dtype=ax.bf16)
                else:
                    acc = ax.dsl.add(acc, part, output_dtype=ax.fp32)
            ax.dsl.store(acc, r=ctx_raw[r_slice, n_slice])
    axd.pub(ctx_raw)
    axd.sub(ctx_raw)
    return ctx_raw
