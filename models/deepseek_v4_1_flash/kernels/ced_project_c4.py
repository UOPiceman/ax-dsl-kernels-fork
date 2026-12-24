"""Fixed & c4-native CED (Layer 19 -> Layer 20) KV/Index projection kernel in ax-dsl-kernels.

Ported from npu-codebase/ax_kernels/deepseek_v4_1_flash/source_projection.py without modifying
npu-codebase, fixing the SHARED_OCM -> ax.dsl.load() AssertionError in upstream
dsv41_decoder_kv_project_prefill_chip and aligning directly with c4's 4-core contract:
  - Collapses 4-stream mHC residual with incoming_pre (FP32 -> BF16) + RMSNorm + tail mask.
  - Projects Layer-20 ratio-1 Main KV (compressor.wkv + compressor.norm + tail-64 RoPE) and
    Index K (indexer.wk + indexer.k_norm + tail-64 RoPE) across 4 cores in parallel.
  - Eliminates redundant DDR round-trip by reading SHARED_OCM normalized rows directly.
"""

from __future__ import annotations

import axnn.dsl as ax
from ax_kernels.utils import linear, rmsnorm, token_slice
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import rotate
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, value


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_ced_kv_project_c4(
    encoder_residual,
    encoder_pre_mix,
    raw_valid,
    attention_norm_weight,
    compressed_cos,
    compressed_sin,
    main_weight,
    main_scale,
    main_norm_weight,
    index_weight,
    index_scale,
    index_norm_weight,
    main_out,
    index_out,
    source_valid_out,
    rms_eps=1e-20,
):
    """Project Layer-19 encoder 4-stream residual directly to Layer-20 ratio-1 global KV & Index K."""
    rows, streams, hidden = encoder_residual.shape
    core = ax.program_id(0)
    owned = token_slice(core, 4, rows)
    normalized = ax.dsl.create_tensor((rows, hidden), encoder_residual.dtype, ax.MemoryType.SHARED_OCM)

    if owned.start < owned.stop:
        res_tile = value(encoder_residual[owned])
        pre_tile = value(encoder_pre_mix[owned]).reshape(owned.stop - owned.start, streams, 1)
        val_tile = value(raw_valid[owned]).reshape(owned.stop - owned.start, 1)
        collapsed = ax.dsl.sum(ax.dsl.mul(res_tile, pre_tile, output_dtype=ax.fp32), dim=1, output_dtype=ax.bf16)
        normed = rmsnorm(collapsed, value(attention_norm_weight), eps=rms_eps)
        ax.dsl.mul(normed, val_tile, output_dtype=ax.bf16, r=normalized[owned])
        ax.dsl.store(value(raw_valid[owned]), r=source_valid_out[owned])
    publish(normalized)

    if owned.start < owned.stop:
        # Read directly from SHARED_OCM (fixes upstream DDR-only ax.dsl.load assertion).
        x = normalized[owned]
        val_mask = value(raw_valid[owned]).reshape(owned.stop - owned.start, 1)
        cos = value(compressed_cos[owned])
        sin = value(compressed_sin[owned])

        main_proj = linear(
            x, main_weight, main_scale, "ced_l20_main_kv",
            output_dtype=ax.bf16, ic_tile_size=min(hidden, 1024), oc_tile_size=min(main_weight.shape[0], 512),
        )
        main_normed = rmsnorm(main_proj, value(main_norm_weight), eps=rms_eps)
        rotate(main_normed, cos, sin, r=main_normed)
        ax.dsl.store(ax.dsl.mul(main_normed, val_mask, output_dtype=ax.bf16), r=main_out[owned])

        idx_proj = linear(
            x, index_weight, index_scale, "ced_l20_index_k",
            output_dtype=ax.bf16, ic_tile_size=min(hidden, 1024), oc_tile_size=min(index_weight.shape[0], 128),
        )
        idx_normed = rmsnorm(idx_proj, value(index_norm_weight), eps=rms_eps)
        rotate(idx_normed, cos, sin, r=idx_normed)
        ax.dsl.store(ax.dsl.mul(idx_normed, val_mask, output_dtype=ax.bf16), r=index_out[owned])

    return main_out, index_out, source_valid_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def ced_l20_kv_write_opt(
    residual,
    incoming_pre,
    pair_a_idx,
    pair_b_idx,
    main_write_dest,
    ccos,
    csin,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wc,
    sc,
    nc,
    wk,
    sk,
    nk,
    main,
    main_scale,
    index,
    index_scale,
    next_pre,
    post,
    comb,
    prev_branch,
    prev_post,
    prev_comb,
    residual_out,
):
    """Official CED 20L Layer-20 global KV + Index writer (bit-identical to attention_prefill_opt publish).

    Consumes Layer-19 MoE output (`residual`, `incoming_pre`, `prev_branch`, `prev_post`, `prev_comb`),
    runs Layer-20 `begin_branch` (mHC combine + RMSNorm) and `_append_source_batched(..., ratio=1)`,
    and writes Layer-20 ratio-1 `main`, `main_scale`, `index`, `index_scale` directly into the
    multi-slot KV pool so Layers 20..39 can be skipped on prefix chunks >= 2560 tokens before tail.
    """
    from ax_kernels.deepseek_v4_1_flash_c4.common import begin_branch
    from .attention_batched_opt import _append_source_batched

    rows, _, hidden = residual.shape
    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual,
        incoming_pre,
        hc,
        hc_scale,
        base,
        gain,
        norm,
        layer_input,
        next_pre,
        post,
        comb,
        previous=(prev_branch, prev_post, prev_comb, residual_out),
    )
    publish(layer_input)
    _append_source_batched(
        layer_input,
        pair_a_idx,
        pair_b_idx,
        main_write_dest,
        ccos,
        csin,
        wc,
        sc,
        None,
        None,
        nc,
        wk,
        sk,
        nk,
        main,
        main_scale,
        index,
        index_scale,
        1,
        carry_pool=None,
        verify_carry=None,
        shard_projection=True,
    )
    return next_pre, post, comb, residual_out
