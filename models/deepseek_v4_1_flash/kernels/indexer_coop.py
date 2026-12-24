"""Wave-10 V3-C 4-Core Cooperative SHARED_OCM Prefill Sparse Indexer (MR !10033 architecture).

Replaces per-core 8-block redundant DDR index loads (32x DDR traffic) and serial row-by-row
`_merge_scores` with:
  1. Single `ax.dsl.range` loop over `scan_width` (2048) keys cooperatively loaded ONCE into
     `SHARED_OCM` (`136 KiB`) by all 4 cores (32x less index DDR bandwidth).
  2. Native MXFP4 `OC=256` panel scoring (`index_panel=256`, full CONV EU peak).
  3. Batched 8-row multi-pass `topk(k=128)` merging directly over `[8, 512 + scan_width]`.

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.opset import datatype
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import valid_ids
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar



def _score_and_merge_query_block(
    batch_query,
    batch_weights,
    shared_keys,
    shared_steps,
    pos_bias_blk,
    prev_scores,
    block_start,
    score_out,
    id_out,
    *,
    top_k: int,
    scan_width: int,
    index_heads: int,
    index_panel: int,
    topk_pass: int,
    merge_stride: int,
    merge_row_offsets,
    excluded_scores,
):
    """Score one 8-query block against SHARED_OCM keys and run 4x batched topk-128 merge."""
    m_q = batch_weights.shape[0]
    candidate_width = top_k + scan_width
    zero_f32 = scalar(0.0, ax.fp32)
    one_i32 = scalar(1, ax.int32)
    top_k_i32 = scalar(top_k, ax.int32)

    merge_scores = ax.dsl.create_tensor((m_q, merge_stride), ax.fp32)
    tile_scores = merge_scores[:, top_k:candidate_width]
    ax.dsl.move(prev_scores, r=merge_scores[:, :top_k])

    for key_start in range(0, scan_width, index_panel):
        panel = slice(key_start, min(key_start + index_panel, scan_width))
        panel_w = panel.stop - panel.start
        dot = ax.dsl.matmul(
            batch_query,
            shared_keys[panel],
            w_scale=shared_steps[panel],
            transposed=True,
            output_dtype=ax.fp32,
        )
        rectified = ax.dsl.maximum(dot.reshape(m_q, index_heads, panel_w), zero_f32)
        weighted = ax.dsl.mul(rectified, batch_weights)
        ax.dsl.sum(weighted, dim=-2, output_dtype=ax.fp32, r=tile_scores[:, panel])

    ax.dsl.add(tile_scores, pos_bias_blk, output_dtype=ax.fp32, r=tile_scores)
    candidates = merge_scores[:, :candidate_width]
    score_storage = merge_scores.reshape(-1, 1)
    order = ax.dsl.create_tensor((m_q, top_k), ax.int32)
    for start in range(0, top_k, topk_pass):
        stop = min(start + topk_pass, top_k)
        cols = slice(start, stop)
        ax.dsl.topk(candidates, k=stop - start, r_values=score_out[:, cols], r_indices=order[:, cols])
        if stop < top_k:
            scatter_ids = ax.dsl.add(order[:, cols], merge_row_offsets).reshape(-1)
            ax.dsl.select_scatter(excluded_scores, scatter_ids, dim=0, r=score_storage)

    offset = ax.dsl.sub(order, top_k_i32)
    from_tile = ax.dsl.add(ax.dsl.clip(offset, min=-1, max=0), one_i32, output_dtype=ax.uint8)
    prev_offs = ax.dsl.clip(order, min=0, max=top_k - 1)
    prev_ids = ax.dsl.gather(id_out, prev_offs, dim=1)
    curr_ids = ax.dsl.add(block_start, offset)
    ax.dsl.where(from_tile, curr_ids, prev_ids, r=id_out)


def _run_cooperative_scan_tile(
    block_start, scores, ids, *,
    iq_own, iw_own, index_keys, index_steps, lengths_own, base_offset0, last_live,
    scan_ids, scan_shard, scan_width: int, index_width: int, top_k: int,
    index_query_tile: int, index_panel: int, topk_pass: int,
    merge_stride: int, merge_row_offsets, excluded_scores,
):
    core_rows, index_heads = iq_own.shape[0], iq_own.shape[1]
    one_u8 = scalar(1, ax.uint8)
    neg_inf_bits = scalar(-128, ax.int16)
    shared_keys = ax.dsl.create_tensor((scan_width, index_keys.shape[-1]), index_keys.dtype, ax.MemoryType.SHARED_OCM)
    shared_steps = ax.dsl.create_tensor((scan_width, index_width // 32), ax.mxe8m0, ax.MemoryType.SHARED_OCM)
    logical = ax.dsl.add(scan_ids, block_start)
    phys = ax.dsl.add(ax.dsl.minimum(logical[scan_shard], last_live), base_offset0, output_dtype=ax.int32)
    ax.dsl.index_select(index_keys, phys, dim=0, r=shared_keys[scan_shard])
    ax.dsl.index_select(index_steps, phys, dim=0, r=shared_steps[scan_shard])
    live = ax.dsl.minimum(
        ax.dsl.sub(lengths_own.reshape(core_rows, 1), logical, output_dtype=ax.uint8), one_u8
    )
    invalid = ax.dsl.sub(one_u8, live)
    pos_bias = ax.dsl.cast(
        ax.dsl.mul(invalid.cast(ax.int16), neg_inf_bits, output_dtype=ax.int16).view(ax.bf16),
        dtype=ax.fp32,
    )
    publish(shared_keys, shared_steps)
    next_scores = ax.dsl.create_tensor((core_rows, top_k), ax.fp32)
    next_ids = ax.dsl.create_tensor((core_rows, top_k), ax.int32)
    ax.dsl.move(ids, r=next_ids)
    for q0 in range(0, core_rows, index_query_tile):
        q_sl = slice(q0, q0 + index_query_tile)
        _score_and_merge_query_block(
            iq_own[q_sl].reshape(index_query_tile * index_heads, index_width),
            iw_own[q_sl].reshape(index_query_tile, index_heads, 1),
            shared_keys, shared_steps, pos_bias[q_sl], scores[q_sl], block_start,
            next_scores[q_sl], next_ids[q_sl],
            top_k=top_k, scan_width=scan_width, index_heads=index_heads, index_panel=index_panel,
            topk_pass=topk_pass, merge_stride=merge_stride,
            merge_row_offsets=merge_row_offsets, excluded_scores=excluded_scores,
        )
    return next_scores, next_ids


def cooperative_select_positions_full(
    iq_own,          # BF16[core_rows, ih, idim]
    iw_own,          # FP32[core_rows, ih]
    base_offset0,    # I32[1]
    index,           # U8 or mxfp4_x2 [P, 64]
    index_scale,     # U8 or mxe8m0 [P, 4]
    lengths_own,     # I32[core_rows]
    global_max_len,  # I32[1]
    top_k: int,
    core: int,
    *,
    scan_width: int = 2048,
):
    """Run 4-core cooperative SHARED_OCM full-history sparse indexer -> I32[core_rows, top_k]."""
    core_rows, _, index_width = iq_own.shape
    index_query_tile = 8
    index_panel = 256
    topk_pass = 128
    assert core_rows % index_query_tile == 0 and scan_width % 4 == 0

    scan_shard = slice(core * (scan_width // 4), (core + 1) * (scan_width // 4))
    candidate_width = top_k + scan_width
    merge_stride = (candidate_width + 15) // 16 * 16

    zero_i32 = scalar(0, ax.int32)
    one_i32 = scalar(1, ax.int32)
    neg_one_i32 = scalar(-1, ax.int32)
    scan_width_i32 = scalar(scan_width, ax.int32)
    scan_ids = ax.dsl.from_numpy(np.arange(scan_width, dtype=np.int32))
    merge_row_offsets = ax.dsl.from_numpy(
        (np.arange(index_query_tile, dtype=np.int32) * merge_stride).reshape(index_query_tile, 1)
    )
    excluded_scores = ax.dsl.full((index_query_tile * topk_pass, 1), ax.fp32, fill_value=-np.inf)

    latest = ax.dsl.maximum(global_max_len, one_i32)
    last_live = ax.dsl.sub(latest, one_i32)
    index_keys = index.view(datatype.mxfp4_x2) if index.dtype == ax.uint8 else index
    index_steps = index_scale.view(ax.mxe8m0)

    best_scores = ax.dsl.full((core_rows, top_k), ax.fp32, fill_value=-np.inf)
    best_ids = ax.dsl.full((core_rows, top_k), ax.int32, fill_value=-1)

    def scan_tile(block_start, scores, ids):
        return _run_cooperative_scan_tile(
            block_start, scores, ids,
            iq_own=iq_own, iw_own=iw_own, index_keys=index_keys, index_steps=index_steps,
            lengths_own=lengths_own, base_offset0=base_offset0, last_live=last_live,
            scan_ids=scan_ids, scan_shard=scan_shard, scan_width=scan_width,
            index_width=index_width, top_k=top_k, index_query_tile=index_query_tile,
            index_panel=index_panel, topk_pass=topk_pass, merge_stride=merge_stride,
            merge_row_offsets=merge_row_offsets, excluded_scores=excluded_scores,
        )

    scan_index = ax.dsl.create_tensor((1,), ax.int32)
    _, best_ids = ax.dsl.range(scan_index, zero_i32, latest, scan_width_i32, scan_tile, best_scores, best_ids)
    # Clamp any unfilled lanes (when lengths_own < top_k) strictly to -1.
    live_ok = valid_ids(best_ids, lengths_own.reshape(core_rows, 1))
    return ax.dsl.where(live_ok, best_ids, neg_one_i32)
