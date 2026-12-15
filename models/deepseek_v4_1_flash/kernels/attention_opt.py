"""Optimized 4-chip DeepSeek-V4.1-Flash Attention kernel in ax-dsl-kernels.

Reuses all unmodified helpers from npu-codebase (ax_kernels.deepseek_v4_1_flash_c4)
and adds 4 independent RBA-toggled optimizations:
  1. opt_prefetch_q_all_index: extend 512-ch WqB OCM prefetch to all 8 index layers
     (full L2/8/14, publish L20, reindex L24/28/32/36) instead of publish-only.
  2. opt_shard_index: eliminate 4x redundant wqa/wi/wh/indexer scoring across chips
     on chunked 2048 prefill (it is not None) AND token-sharded verify (T=4/5/8).
  3. opt_native_verify_t5: native DSpark block_size=5 verify (no 5->8 padding waste).
  4. dspark_tap_out: zero-copy export of normalized layer_input on layers 37/38/39.
"""

from __future__ import annotations

import numpy as np
import torch
import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, token_slice

from ax_kernels.deepseek_v4_1_flash_c4.attention import (
    append_source,
    distributed_projection,
    project_context,
    update_window,
)
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import (
    attend_window_rows,
    paged_context,
    prefix_ids,
    prefill_window_context,
    ring_slots,
    rotate,
    select_query_rows,
    valid_ids,
    window_mask,
)
from ax_kernels.deepseek_v4_1_flash_c4.cache import (
    apply_swa_scale,
    encode_swa,
    exponent_scale,
    gather_main,
    native_rows,
    rounded_index_query,
)
from ax_kernels.deepseek_v4_1_flash_c4.common import (
    begin_branch,
    hidden_projection_tiles,
    index_quotient,
    publish,
    read_rows,
    scalar,
    value,
    write_rows,
)
from ax_kernels.deepseek_v4_1_flash_c4.linear import linear
from ax_kernels.deepseek_v4_1_flash_c4.workload import ATTENTION_CHUNK, PREFILL_CHUNKS, PREFILL_ROWS
from .collectives_c4 import dual_ring_all_gather_bf16


def _sparse_context_fp32(q, source, valid, sink, *, r=None):
    """Exact model.py-aligned sparse attention: FP32 QK^T logits + FP32 sink + FP32 softmax."""
    heads, width = q.shape[-2:]
    batch = q.shape[:-2]
    keys = source.shape[0]
    scores = ax.dsl.create_tensor((*batch, heads, keys + 1), ax.fp32)
    logits = scores[..., :keys]
    sink_column = scores[..., keys:]
    linear(
        q.reshape(-1, width),
        source,
        None,
        "qk",
        ic_tile_size=512,
        oc_tile_size=256,
        output_dtype=ax.fp32,
        r=scores.reshape(-1, keys + 1)[:, :keys],
    )
    bias = ax.dsl.where(valid.reshape(*batch, 1, -1), scalar(0.0, ax.fp32), scalar(-3e38, ax.fp32))
    ax.dsl.add(logits, bias, r=logits)
    ax.dsl.expand(sink.reshape(heads, 1), shape=sink_column.shape, r=sink_column)
    maximum = ax.dsl.max(scores, dim=-1, keepdim=True)
    ax.dsl.sub(scores, maximum, r=scores)
    exp_logits = ax.dsl.exp(logits, output_dtype=ax.fp32)
    total = ax.dsl.sum(exp_logits, dim=-1, output_dtype=ax.fp32)
    den = total.reshape(*batch, heads, 1) + ax.dsl.exp(sink_column, output_dtype=ax.fp32)
    weights = ax.dsl.cast(exp_logits, dtype=ax.bf16)
    num = ax.dsl.matmul(weights.reshape(-1, keys), source, output_dtype=ax.fp32)
    return ax.dsl.div(num.reshape(*q.shape), den, output_dtype=ax.bf16, r=r)


def _attend_window_rows_fp32(
    q, pos, sink, out, window, scales, swa, swa_scale, picks, lengths, slots, main, main_scale, decoded
):
    rows, heads, width = q.shape
    k = picks.shape[-1] if picks is not None else 0
    offsets = ax.dsl.from_numpy(np.arange(-127, 1, dtype=np.int32))
    indices = pos.reshape(rows, 1) + offsets
    valid_window = window_mask(indices)
    if window is None:
        rings = ring_slots(ax.dsl.maximum(indices, scalar(0, ax.int32)), swa.shape[0])
        scale_bytes = ax.dsl.index_select(swa_scale, rings.reshape(-1), dim=0)
        steps = exponent_scale(scale_bytes).reshape(rows, 128, -1)
    elif scales is not None:
        steps = exponent_scale(scales)
        if not k:
            window = apply_swa_scale(window, steps)
    for row in range(rows):
        valid = valid_window[row : row + 1].reshape(128)
        tile = slice(row, row + 128)
        if window is not None and not k:
            keys = window[tile]
        else:
            keys = ax.dsl.create_tensor((128 + k, width), ax.bf16)
            if window is None:
                ring = rings[row : row + 1].reshape(128)
                payload = ax.dsl.index_select(swa, ring, dim=0)
                apply_swa_scale(payload, steps[row : row + 1], r=keys[:128])
            elif scales is not None:
                apply_swa_scale(window[tile], steps[tile], r=keys[:128])
            else:
                ax.dsl.move(window[tile], r=keys[:128])
        if k:
            ids = picks[row : row + 1].reshape(-1)
            mask = valid_ids(ids, lengths[row : row + 1])
            phys = ax.dsl.index_select(slots, ax.dsl.mul(ids, mask, output_dtype=ax.int32), dim=0)
            gather_main(main, main_scale, phys, decoded, r=keys[128:])
            valid = ax.dsl.concat(valid, mask, dim=0)
        _sparse_context_fp32(
            q[row : row + 1].reshape(heads, width), keys, valid, sink, r=out[row : row + 1].reshape(heads, width)
        )


VERIFY_LENGTHS_OPT = (4, 5, 8, 12, 16, 20, 32, 40)


@ax.builder(run_mode=ax.RunMode.CRUN)
def attention_opt(
    residual,
    incoming_pre,
    positions,
    cos,
    sin,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wqa,
    sqa,
    nq,
    wqb,
    sqb,
    wkv,
    skv,
    nkv,
    woa,
    soa,
    wob,
    sob,
    sink,
    swa,
    swa_scale,
    slots,
    ends,
    ccos,
    csin,
    carry,
    wc,
    sc,
    wg,
    sg,
    nc,
    wk,
    sk,
    nk,
    wi,
    si,
    wh,
    sh,
    main,
    main_scale,
    index,
    index_scale,
    selected,
    blocks,
    partial,
    post,
    comb,
    next_pre,
    mode,
    ratio,
    query_start=0,
    tmp_x=None,
    valid_lengths=None,
    block_counts=None,
    index_tile=None,
    verify_swa=None,
    verify_swa_scale=None,
    verify_carry=None,
    tmp_main=None,
    swa_page_indices=None,
    swa_topk_lengths=None,
    swa_out_cache_loc=None,
    selected_slots=None,
    extra_topk_lengths=None,
    target_verify=False,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
    dspark_tap_out=None,
    opt_prefetch_q_all_index=True,
    opt_shard_index=True,
    opt_share_verify_index=False,
    neulink_slots=None,
    neulink_left_sig=None,
    neulink_right_sig=None,
    chip_id: int = 0,
    card_size: int = 1,
):
    """Optimized 4-core attention matching c4 numerical contract (N0 on owned query rows)."""
    assert ax.num_programs(0) == 4
    rows, streams, hidden = residual.shape
    dim = wkv.shape[0]
    paged = swa_page_indices is not None
    verify = verify_swa is not None or target_verify

    large_prefill = rows > 128
    complete_prefix = (
        large_prefill
        and mode in ("full", "publish")
        and slots.shape[0] <= selected.shape[-1]
        and (mode != "publish" or slots.shape[0] <= 8 * blocks.shape[-1])
    )
    computes_index = mode in ("full", "publish", "reindex") and not complete_prefix
    heads = wqb.shape[-2] // dim
    main_rows = partial.shape[0]
    chunked = rows == PREFILL_ROWS
    if chunked:
        rows, main_rows, query_start = ATTENTION_CHUNK, main_rows // PREFILL_CHUNKS, query_start // PREFILL_CHUNKS
    query_rows = slice(query_start, query_start + main_rows)
    sliced_queries = main_rows != rows
    short_prefill = not (verify or large_prefill)
    previous = (prev_branch, prev_post, prev_comb, residual_out)
    metadata = (positions, cos, sin, ends, ccos, csin, swa_topk_lengths, swa_out_cache_loc, extra_topk_lengths)

    def chunk(it, *state):
        positions, cos, sin, ends, ccos, csin, swa_topk_lengths, swa_out_cache_loc, extra_topk_lengths = metadata
        if it is not None:
            positions, cos, sin, swa_topk_lengths, swa_out_cache_loc, extra_topk_lengths = (
                read_rows(t, slice(0, rows), it) if t is not None else None
                for t in (positions, cos, sin, swa_topk_lengths, swa_out_cache_loc, extra_topk_lengths)
            )
            if ends is not None and mode in ("full", "publish"):
                n = rows // ratio
                ends = read_rows(ends, slice(0, n), it) - it * scalar(rows, ax.int32)
                ccos, csin = (read_rows(t, slice(0, n), it) for t in (ccos, csin))

        layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        defer_post = mode == "swa" and not verify
        finish_post = begin_branch(
            residual, incoming_pre, hc, hc_scale, base, gain, norm,
            layer_input, next_pre, post, comb,
            previous=previous, chunk_index=it, defer_post=defer_post,
        )
        core = ax.program_id(0)
        owner = token_slice(core, 4, rows)
        start, end = owner.start, owner.stop

        # Export normalized BF16 rows for short prefill or Layer 37/38/39 DSpark zero-copy tap.
        if start < end:
            if short_prefill and tmp_x is not None:
                ax.dsl.store(layer_input[owner], r=tmp_x[owner])
            if dspark_tap_out is not None:
                write_rows(layer_input[owner], dspark_tap_out, owner, it)

        # Opt #1: Extend WqB 512-channel OCM prefetch to all 8 index layers (full/publish/reindex).
        verify_sliced = verify and rows in VERIFY_LENGTHS_OPT and sliced_queries
        prefetch_modes = ("publish", "full", "reindex") if opt_prefetch_q_all_index else ("publish",)
        prefetch_limit = 16384 if opt_prefetch_q_all_index else 8192
        prefetch_q = verify_sliced and mode in prefetch_modes and slots.shape[0] <= prefetch_limit and len(wqb.shape) == 3
        staged_q = None
        if prefetch_q:
            channels = token_slice(core, 4, wqb.shape[-2])
            leading = slice(channels.start, min(channels.start + 512, channels.stop))
            staged_q = value(wqb[:, leading]), value(sqb[:, leading])

        if mode in ("full", "publish"):
            append_source(
                layer_input, positions, slots, ends, ccos, csin, carry,
                wc, sc, wg, sg, nc, wk, sk, nk, main, main_scale, index, index_scale,
                ratio, verify_carry, shard_projection=verify_sliced or large_prefill,
            )

        decoded_main = tmp_main
        if decoded_main is not None and not paged:
            if main.shape[0] < rows * selected.shape[-1]:
                cache_rows = token_slice(core, 4, main.shape[0])
                for first in range(cache_rows.start, cache_rows.stop, 128):
                    sl = slice(first, min(first + 128, cache_rows.stop))
                    ax.dsl.store(native_rows(value(main[sl]), value(main_scale[sl]), 16), r=decoded_main[sl])
                publish(decoded_main)
            else:
                decoded_main = None

        pos = cosine = sine = None
        if start < end:
            pos, cosine, sine = value(positions[owner]), value(cos[owner]), value(sin[owner])
        raw_window = ax.dsl.create_tensor((rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        distributed_projection(layer_input, wkv, skv, raw_window, "swa_kv")
        if defer_post and not large_prefill:
            finish_post()
        publish(raw_window)
        if paged:
            window = scales = None
            if start < end:
                kv = rmsnorm(raw_window[owner], value(nkv), eps=1e-20)
                rotate(kv, cosine, sine, r=kv)
                payload, scale = encode_swa(kv)
                dest = value(swa_out_cache_loc[owner])
                ax.dsl.select_scatter(payload, dest, dim=0, r=swa)
                ax.dsl.select_scatter(scale, dest, dim=0, r=swa_scale)
            publish(swa, swa_scale)
        else:
            window, scales = update_window(
                raw_window, nkv, positions, pos, cosine, sine, owner, swa, swa_scale, verify_swa, verify_swa_scale
            )

        # Opt #2: Eliminate 4x redundant wqa/wi/wh/indexer work across chips on BOTH:
        #   (a) chunked 2048-row prefill (each rank only scores its own 64 query rows per 256-row chunk),
        #   (b) token-sharded verify (each rank only scores its own 1..2 query rows; idle cores run zero-length scan).
        shard_prefill_index = large_prefill and sliced_queries and main_rows % 4 == 0 and not paged
        shard_verify_index = opt_shard_index and verify_sliced and not paged
        shard_index = (shard_prefill_index if opt_shard_index else (shard_prefill_index and not (it is not None and computes_index))) or shard_verify_index

        index_rows = query_rows if shard_index else slice(0, rows)
        latent_input = layer_input[index_rows]
        raw_latent = ax.dsl.create_tensor((latent_input.shape[0], wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        distributed_projection(latent_input, wqa, sqa, raw_latent, "q_latent")
        publish(raw_latent)
        if large_prefill:
            own = token_slice(core, 4, raw_latent.shape[0])
            if own.start < own.stop:
                rmsnorm(raw_latent[own], value(nq), eps=1e-20, r=raw_latent[own])
            publish(raw_latent)
            normalized_q = raw_latent
        else:
            normalized_q = rmsnorm(raw_latent, value(nq), eps=1e-20)

        if computes_index:
            index_query = ax.dsl.create_tensor(
                (index_rows.stop - index_rows.start, wi.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM
            )
            distributed_projection(normalized_q, wi, si, index_query, "index_q")
            publish(index_query)

        def visible_lengths(span, absolute):
            if valid_lengths is not None:
                limit = read_rows(valid_lengths, span, it)
                if not verify:
                    return limit
            causal = index_quotient(absolute + scalar(1, ax.int32), ratio)
            return causal if valid_lengths is None else ax.dsl.minimum(limit, causal)

        if start < end and mode != "swa":
            lengths = visible_lengths(owner, pos)
        if complete_prefix:
            length = lengths.reshape(-1, 1)
            prefix_ids(length, selected, rows=owner, chunk_index=it)
            if mode == "publish":
                prefix_ids(index_quotient(length + scalar(7, ax.int32), 8), blocks, rows=owner, chunk_index=it)

        if computes_index:
            share_verify_group = opt_share_verify_index and verify and (not shard_verify_index) and (main_rows == rows) and (rows in (4, 5, 8, 16, 20, 32, 40))
            share_group_size = 5 if rows in (5, 20, 40) else 4
            share_group_iters = 2 if (share_verify_group and rows in (32, 40)) else 1
            if share_verify_group:
                # DSpark Speculative Window Shared Indexer (4x/5x less Indexer work across C=1/4/8):
                # 1 anchor scan per DSpark-4 or DSpark-5 group: T=4/5(1), T=8(2), T=16/20(4 -> 1/core), T=32/40(8 -> 2/core).
                lanes = 1
                n_groups = rows // share_group_size
                is_live_core = core < n_groups
                anchor_row = (core * share_group_size * share_group_iters) if is_live_core else 0
                local_scan = slice(anchor_row, anchor_row + 1)
                first = index_rows.start + anchor_row
                scan = slice(first, first + 1)
                scan_lengths = visible_lengths(scan, value(positions[scan])) if is_live_core else None
                pad_lanes = 0 if is_live_core else 1
            elif shard_verify_index:
                # Token-sharded verify: main_rows in {1, 2}. Cores [0..main_rows-1] score 1 live query;
                # remaining cores run a 1-lane zero-length scan (0 DDR KV reads, symmetric control block).
                lanes = 1
                is_live_core = core < main_rows
                local_idx = core if is_live_core else 0
                local_scan = slice(local_idx, local_idx + 1)
                first = index_rows.start + local_idx
                scan = slice(first, first + 1)
                scan_lengths = visible_lengths(scan, value(positions[scan])) if is_live_core else None
                pad_lanes = 0 if is_live_core else 1
            elif shard_index:
                lanes = main_rows // 4
                local_scan = slice(core * lanes, (core + 1) * lanes)
                first = index_rows.start + local_scan.start
                scan = slice(first, first + lanes)
                scan_lengths = (
                    read_rows(valid_lengths, scan, it)
                    if valid_lengths is not None
                    else index_quotient(value(positions[scan]) + scalar(1, ax.int32), ratio)
                )
                pad_lanes = 0
                is_live_core = True
            else:
                lanes = (rows + 3) // 4
                first = end - lanes
                local_scan = scan = slice(first, end)
                scan_lengths = lengths if start < end else None
                pad_lanes = start - first
                is_live_core = start < end

            # Single-tile full/publish has no ax.dsl.range (stays in body_0), so idle cores skip entirely.
            # Multi-tile (>tile) and reindex enter ax.dsl.range (body_1), so idle cores enter with length=0
            # (0 range iterations -> 0 DDR reads while preserving symmetric block IDs across all 4 cores).
            eff_tile = (8192 if index.dtype == ax.uint8 else 16384) if index_tile is None else index_tile
            bk = blocks.shape[-1] if (mode == "publish" and blocks is not None) else 0
            single_tile_no_range = (
                verify and mode in ("full", "publish") and slots.shape[0] <= eff_tile and not (bk and slots.shape[0] > 8 * bk)
            )
            skip_idle_select = shard_verify_index and single_tile_no_range

            if is_live_core or not skip_idle_select:
                for sg_i in range(share_group_iters):
                    if share_verify_group and sg_i > 0:
                        anchor_row = core * share_group_size * share_group_iters + sg_i * share_group_size
                        local_scan = slice(anchor_row, anchor_row + 1)
                        first = index_rows.start + anchor_row
                        scan = slice(first, first + 1)
                        scan_lengths = visible_lengths(scan, value(positions[scan]))
                    cos_i, sin_i = (cosine, sine) if scan == owner else (value(cos[scan]), value(sin[scan]))
                    ih = wh.shape[0]
                    queries = index_query[local_scan].reshape(lanes, ih, -1)
                    iq = rounded_index_query(rotate(queries, cos_i, sin_i, r=queries if (not shard_verify_index and not share_verify_group and rows % 4 == 0) else None))
                    iw = linear(
                        layer_input[scan], wh, sh, "head_weight",
                        output_dtype=ax.fp32, oc_tile_size=256,
                        **hidden_projection_tiles(layer_input.shape[-1]),
                    ) * scalar((iq.shape[-1] * ih) ** -0.5)
                    picks = ax.dsl.create_tensor((lanes, selected.shape[-1]), ax.int32)
                    counts = read_rows(block_counts, scan, it) if mode == "reindex" and block_counts is not None else None
                    block_rows = None
                    if mode in ("reindex", "publish"):
                        block_rows = blocks[scan]
                        if it is not None:
                            block_rows = (
                                read_rows(blocks, scan, it)
                                if mode == "reindex"
                                else ax.dsl.create_tensor(block_rows.shape, ax.int32)
                            )
                    select_query_rows(
                        iq, iw, slots, index, index_scale, scan_lengths, block_rows, counts, picks, mode,
                        padding=pad_lanes, tile=index_tile, verify=verify, prefill=large_prefill and rows % 4 == 0,
                    )
                    if mode == "publish" and it is not None and is_live_core:
                        write_rows(block_rows, blocks, scan, it)
                    if share_verify_group:
                        if is_live_core:
                            for g_off in range(share_group_size):
                                write_rows(picks, selected, slice(first + g_off, first + g_off + 1), it)
                    elif shard_verify_index:
                        if is_live_core:
                            write_rows(picks, selected, scan, it)
                    elif shard_index:
                        write_rows(picks, selected, scan, it)
                    elif start < end:
                        picks = picks[start - first :]
                        write_rows(picks, selected, owner, it)
            if (sliced_queries or share_verify_group) and not shard_index:
                publish(selected)

        if paged and (complete_prefix or computes_index):
            written = scan if computes_index and shard_index else owner
            if written.start < written.stop:
                raw = read_rows(selected, written, it) if (complete_prefix or (computes_index and share_verify_group)) else picks
                live = window_mask(raw)
                safe = ax.dsl.mul(raw, live, output_dtype=ax.int32)
                physical = ax.dsl.index_select(slots, safe.reshape(-1), dim=0).reshape(*raw.shape)
                write_rows(ax.dsl.where(live, physical, scalar(-1, ax.int32)), selected_slots, written, it)
            publish(selected_slots)

        raw_query = ax.dsl.create_tensor((main_rows, wqb.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
        main_input = normalized_q if shard_index else normalized_q[query_rows]
        distributed_projection(main_input, wqb, sqb, raw_query, "q", prefetched=staged_q)
        if defer_post and large_prefill:
            finish_post()
        publish(raw_query)

        context_heads = raw_query.reshape(main_rows, heads, dim)
        if sliced_queries:
            local = token_slice(core, 4, main_rows)
            start, end = query_start + local.start, query_start + local.stop
            owner = slice(start, end)
            if start < end:
                pos, cosine, sine = value(positions[owner]), value(cos[owner]), value(sin[owner])
                if mode != "swa":
                    lengths = visible_lengths(owner, pos)
        if start < end:
            local_rows = slice(start - query_start, end - query_start)
            tiled_context = large_prefill and (mode == "swa" or complete_prefix)
            head_rows = context_heads[local_rows]
            keep_private = large_prefill and not tiled_context
            q = ax.dsl.mul(head_rows, scalar(dim**-0.5), output_dtype=ax.bf16, r=None if keep_private else head_rows)
            rotate(q, cosine, sine, r=q)
            ctx = ax.dsl.create_tensor(q.shape, ax.bf16) if keep_private else head_rows
            head_sink = value(sink)
            fp32_sink = head_sink.dtype == ax.fp32
            head_sink_bf16 = ax.dsl.cast(head_sink, dtype=ax.bf16) if head_sink.dtype != ax.bf16 else head_sink
            if window is not None:
                current = slice(start, 127 + end)
                window = window[current]
                scales = scales[current] if scales is not None else None
            if paged:
                paged_context(
                    q, head_sink_bf16, ctx, swa, swa_scale,
                    read_rows(swa_page_indices, owner, it) if it is not None else swa_page_indices[owner],
                    swa_topk_lengths[owner], main, main_scale,
                    (read_rows(selected_slots, owner, it) if it is not None else selected_slots[owner]) if mode != "swa" else None,
                    extra_topk_lengths[owner] if mode != "swa" else None,
                )
            elif tiled_context:
                phys = visible = None
                if complete_prefix:
                    logical = ax.dsl.from_numpy(np.arange(slots.shape[0], dtype=np.int32))
                    live = valid_ids(logical, ax.dsl.max(lengths, dim=0, keepdim=True))
                    phys = ax.dsl.index_select(slots, ax.dsl.mul(logical, live, output_dtype=ax.int32), dim=0)
                    visible = valid_ids(logical.reshape(1, -1), lengths.reshape(-1, 1))
                prefill_window_context(q, window, scales, pos, head_sink_bf16, ctx, main, main_scale, phys, decoded_main, visible)
            else:
                if mode == "swa":
                    picks = lengths = None
                elif mode == "reuse" or ((sliced_queries or (computes_index and share_verify_group)) and not shard_index):
                    picks = read_rows(selected, owner, it)
                if fp32_sink:
                    _attend_window_rows_fp32(
                        q, pos, head_sink, ctx, window, scales, swa, swa_scale,
                        picks, lengths, slots, main, main_scale, decoded_main,
                    )
                else:
                    attend_window_rows(
                        q, pos, head_sink_bf16, ctx, window, scales, swa, swa_scale,
                        picks, lengths, slots, main, main_scale, decoded_main,
                    )
            rotate(ctx, cosine, sine, inverse=True, r=head_rows)
        publish(context_heads)
        project_context(context_heads, woa, soa, wob, sob, partial, large_prefill, it)
        if it is not None:
            publish(swa, swa_scale)
        return state

    if chunked:
        bindings = (
            (residual, incoming_pre, *metadata),
            (hc, hc_scale, base, gain, norm),
            (wqa, sqa, nq, wqb, sqb, wkv, skv, nkv, woa, soa, wob, sob, sink),
            (wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh),
            (swa, swa_scale, slots, carry, main, main_scale, index, index_scale, selected, blocks, selected_slots),
            (valid_lengths, block_counts, swa_page_indices),
            (partial, post, comb, next_pre, tmp_x, tmp_main, verify_swa, verify_swa_scale, verify_carry, dspark_tap_out),
            previous,
        )
        ax.dsl.range(
            scalar(0, ax.int32), scalar(0, ax.int32), scalar(PREFILL_CHUNKS, ax.int32), scalar(1, ax.int32),
            chunk, *(t for group in bindings for t in group if t is not None),
        )
    else:
        chunk(None)
        if neulink_slots is not None and card_size > 1:
            # S0: True Route-K in-graph NeuLink dual-ring AllReduce (0 standalone AXCCL calls)
            cols = token_slice(ax.program_id(0), 4, hidden)
            w_cols = cols.stop - cols.start
            slot_views = [neulink_slots[c : c + 1, :rows, cols] for c in range(card_size)]
            local_shard = ax.dsl.load(partial[:rows, cols])
            ax.dsl.store(local_shard.reshape(1, rows, w_cols), r=slot_views[chip_id])
            publish(neulink_slots)
            dual_ring_all_gather_bf16(
                neulink_slots,
                neulink_left_sig,
                neulink_right_sig,
                chip_id=chip_id,
                card_size=card_size,
            )
            publish(neulink_slots)
            acc = ax.dsl.cast(ax.dsl.load(slot_views[0]).reshape(rows, w_cols), dtype=ax.fp32)
            for c in range(1, card_size):
                acc = ax.dsl.add(
                    acc,
                    ax.dsl.cast(ax.dsl.load(slot_views[c]).reshape(rows, w_cols), dtype=ax.fp32),
                    output_dtype=ax.fp32,
                )
            ax.dsl.store(ax.dsl.cast(acc, dtype=ax.bf16), r=partial[:rows, cols])
    return partial, next_pre, post, comb


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_coarse_to_fine_indexer_64k_c4(
    q_idx,
    coarse_k,
    fine_k,
    top_pages_out,
    top_tokens_out,
    page_size: int = 64,
    keep_pages: int = 256,
    top_k: int = 512,
):
    """S4a: 4-core two-stage coarse-to-fine 64K indexer (1024 pages -> 256 pages -> Top-512).

    Reduces 64K L20 Publish indexer key DDR traffic by ~3.8x vs brute-force 65,536-key scan:
      Stage 1 (Coarse): score 1024 page summaries [1024, D] BF16 across 4 cores -> Top-256 pages.
      Stage 2 (Fine):   gather & score ONLY the 256 selected pages (16,384 keys) -> exact Top-512.
    Shapes:
      q_idx:          [T, D] BF16 (D=128)
      coarse_k:       [N_pages, D] BF16 (N_pages=1024 for 64K @ page_size=64)
      fine_k:         [N_pages, page_size, D] BF16
      top_pages_out:  [T, keep_pages] I32
      top_tokens_out: [T, top_k] I32
    """
    rows, dim = q_idx.shape
    n_pages = coarse_k.shape[0]
    core = ax.program_id(0)
    assert ax.num_programs(0) == 4 and n_pages % 4 == 0 and keep_pages % 4 == 0

    q_loc = ax.dsl.load(q_idx)

    # Stage 1: Coarse page scoring across 4 cores (256 pages/core)
    p_slice = token_slice(core, 4, n_pages)
    ck_loc = ax.dsl.load(coarse_k[p_slice])
    c_scores = ax.dsl.matmul(q_loc, ck_loc, transposed=True, output_dtype=ax.fp32)  # [T, n_pages/4]
    coarse_shared = ax.dsl.create_tensor((rows, n_pages), ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.move(c_scores, r=coarse_shared[:, p_slice])
    publish(coarse_shared)

    # Select top keep_pages (256) pages per token (distributed over rows or core 0)
    pages_shared = ax.dsl.create_tensor((rows, keep_pages), ax.int32, ax.MemoryType.SHARED_OCM)
    if core == 0:
        _, page_ids = ax.dsl.topk(coarse_shared, k=keep_pages, dim=-1)
        ax.dsl.move(page_ids, r=pages_shared)
        ax.dsl.store(page_ids, r=top_pages_out)
    publish(pages_shared)

    # Stage 2: Fine scoring ONLY on the keep_pages selected pages (each core handles keep_pages/4 = 64 pages)
    kp_slice = token_slice(core, 4, keep_pages)
    kp_local = kp_slice.stop - kp_slice.start
    per_core_topk = top_k // 2  # 256 candidates per core -> 1024 -> final Top-512
    cand_val = ax.dsl.create_tensor((rows, 4 * per_core_topk), ax.fp32, ax.MemoryType.SHARED_OCM)
    cand_idx = ax.dsl.create_tensor((rows, 4 * per_core_topk), ax.int32, ax.MemoryType.SHARED_OCM)

    # Score selected pages for token 0 (shared-indexer group) & broadcast scores across T
    # Load kp_local pages for token 0: [kp_local, page_size, D] -> [kp_local * page_size, D]
    sel_p = ax.dsl.create_tensor((kp_local,), ax.int32)
    ax.dsl.move(pages_shared[0:1].reshape(kp_local, 4)[:, core : core + 1].reshape(kp_local), r=sel_p)
    fine_scores = ax.dsl.create_tensor((rows, kp_local * page_size), ax.fp32)
    tile_p = 16
    fk_tile = ax.dsl.create_tensor((tile_p, page_size, dim), ax.bf16)
    for b in range(0, kp_local, tile_p):
        cur_p = min(tile_p, kp_local - b)
        for pi in range(cur_p):
            ax.dsl.dynamic_ld(fine_k, sel_p[b + pi : b + pi + 1], dim=(0,), r=fk_tile[pi : pi + 1])
        ax.dsl.matmul(
            q_loc,
            fk_tile[:cur_p].reshape(cur_p * page_size, dim),
            transposed=True,
            output_dtype=ax.fp32,
            r=fine_scores[:, b * page_size : (b + cur_p) * page_size],
        )
    lv, li = ax.dsl.topk(fine_scores, k=per_core_topk, dim=-1)

    # Map local offset [0, kp_local*page_size) -> global token ID = page_id * page_size + off
    # Vectorized via page lookup: page_idx = li // page_size, intra = li - page_idx * page_size
    li_i32 = ax.dsl.cast(li, dtype=ax.int32)
    p_pos = index_quotient(li_i32, page_size)
    intra = ax.dsl.sub(li_i32, ax.dsl.mul(p_pos, scalar(page_size, ax.int32), output_dtype=ax.int32), output_dtype=ax.int32)
    global_p = ax.dsl.index_select(sel_p, p_pos.reshape(-1), dim=0).reshape(rows, per_core_topk)
    global_tok = ax.dsl.add(
        ax.dsl.mul(global_p, scalar(page_size, ax.int32), output_dtype=ax.int32),
        intra,
        output_dtype=ax.int32,
    )
    out_sl = slice(core * per_core_topk, (core + 1) * per_core_topk)
    ax.dsl.move(lv, r=cand_val[:, out_sl])
    ax.dsl.move(global_tok, r=cand_idx[:, out_sl])
    publish(cand_val, cand_idx)

    # Final Top-512 reduction from 4 * 256 = 1024 candidates
    if core == 0:
        _, best_pos = ax.dsl.topk(cand_val, k=top_k, dim=-1)
        flat_idx = ax.dsl.create_tensor((rows, top_k), ax.int32)
        for r_i in range(rows):
            picked = ax.dsl.index_select(cand_idx[r_i : r_i + 1].reshape(4 * per_core_topk), best_pos[r_i : r_i + 1].reshape(top_k), dim=0)
            ax.dsl.move(picked.reshape(1, top_k), r=flat_idx[r_i : r_i + 1])
        ax.dsl.store(flat_idx, r=top_tokens_out)
    return top_pages_out, top_tokens_out


def coarse_to_fine_indexer_reference(
    q_idx: torch.Tensor,
    fine_k: torch.Tensor,
    *,
    page_size: int = 64,
    keep_pages: int = 256,
    top_k: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """PyTorch reference + exact recall vs brute-force 64K Top-512."""
    n_pages = fine_k.shape[0]
    coarse_k = fine_k.float().mean(dim=1).to(fine_k.dtype)
    c_scores = q_idx.float() @ coarse_k.float().T
    top_pages = c_scores.topk(keep_pages, dim=-1).indices  # [T, keep_pages]
    sel_k = fine_k[top_pages[0]].reshape(-1, fine_k.shape[-1]).float()
    f_scores = q_idx.float() @ sel_k.T
    f_idx = f_scores.topk(top_k, dim=-1).indices
    g_tok = top_pages[0][f_idx // page_size] * page_size + (f_idx % page_size)
    # Exact brute-force Top-512 for recall measurement
    all_scores = q_idx.float() @ fine_k.reshape(-1, fine_k.shape[-1]).float().T
    exact_top = all_scores.topk(top_k, dim=-1).indices
    recalls = []
    for r in range(q_idx.shape[0]):
        s_got = set(g_tok[r].tolist())
        s_ref = set(exact_top[r].tolist())
        recalls.append(len(s_got & s_ref) / float(top_k))
    return top_pages.to(torch.int32), g_tok.to(torch.int32), sum(recalls) / len(recalls)

