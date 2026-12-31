"""4-Core Cooperative SHARED_OCM & Block-Coalesced Sparse Prefill Indexers (SP4).

Unified FP32-score prefill indexers aligned with upstream `csa_publish.py` & `csa_reindex.py`:
  1. `cooperative_select_positions_full` (`L2/8/14 full`): 4-core cooperative `SHARED_OCM`
     scan (`scan_width=2048`), `index_query_tile=8`, `index_panel=256`, 4-pass batched
     `topk(k=128)` merge, and loop-end `sync_all()` WAR guard.
  2. `cooperative_select_positions_publish` (`L20 publish`): 4-core cooperative `SHARED_OCM`
     scan (`scan_width=4096`), `index_query_tile=8`, fused 8-key `block_scores` max-reduction
     with newest-block forced retention (`+inf`), runtime `if_op` short-prefix bypass
     (`latest <= 16384` writes visible blocks directly with zero topk-2048 overhead) and
     half-width `<= 8192`-block ranking for `16K < latest <= 64K` (splits 64->2x32 halves
     when `block_total > 16384` so private OCM stays <= 4 MiB with 0 DDR swap even at 256K).
  3. `cooperative_select_positions_reindex` (`L24/28/32/36 reindex`): `index_query_tile=8`
     batched scoring + `sparse_scan` (`cap > 16*2048`, `scan_tile=2048`, `index_panel=256`,
     8-key block-coalesced 512B/32B gather + 3D MXFP4 matmul over `<= 2048` candidate blocks)
     or cooperative `SHARED_OCM` membership scan (`cap <= 16*2048`) + 4-pass batched
     `topk(k=128)` + ascending sort.

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.opset import datatype
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import valid_ids
from ax_kernels.deepseek_v4_1_flash_c4.common import index_quotient, publish, scalar

INDEX_QUERY_TILE = 8
INDEX_PANEL = 256
TOPK_PASS = 128
MAX_SINGLE_PASS_BLOCKS = 16384


def _make_merge_meta(top_k: int, scan_width: int) -> dict:
    """Create shared stride and constant tensors for 4-pass batched topk(k=128) merge."""
    candidate_width = top_k + scan_width
    merge_stride = (candidate_width + 15) // 16 * 16
    row_offsets = ax.dsl.from_numpy(
        (np.arange(INDEX_QUERY_TILE, dtype=np.int32) * merge_stride).reshape(INDEX_QUERY_TILE, 1)
    )
    excluded = ax.dsl.full((INDEX_QUERY_TILE * TOPK_PASS, 1), ax.fp32, fill_value=-np.inf)
    return {
        "top_k": top_k,
        "scan_width": scan_width,
        "candidate_width": candidate_width,
        "merge_stride": merge_stride,
        "row_offsets": row_offsets,
        "excluded": excluded,
    }


def _score_shared_panel_block(
    batch_query, batch_weights, shared_keys, shared_steps, tile_scores,
    *, index_heads: int, scan_width: int, zero_f32,
):
    """Score m_q queries against SHARED_OCM keys in 256-key MXFP4 panels into FP32 tile_scores."""
    m_q = batch_weights.shape[0]
    for key_start in range(0, scan_width, INDEX_PANEL):
        panel = slice(key_start, min(key_start + INDEX_PANEL, scan_width))
        panel_w = panel.stop - panel.start
        # FP32[m_q*H_idx,P] per-head index logits from native MXFP4 matmul.
        dot = ax.dsl.matmul(
            batch_query, shared_keys[panel], w_scale=shared_steps[panel], transposed=True, output_dtype=ax.fp32
        )
        # FP32[m_q,H_idx,P] ReLU-activated head logits weighted across index heads.
        weighted = ax.dsl.mul(ax.dsl.maximum(dot.reshape(m_q, index_heads, panel_w), zero_f32), batch_weights)
        # FP32[m_q,P] summed FP32 scores across index heads.
        ax.dsl.sum(weighted, dim=-2, output_dtype=ax.fp32, r=tile_scores[:, panel])


def _score_sparse_blk8_panel_block(
    batch_query, batch_weights, keys_blk8, steps_blk8, phys_blk_rows, tile_scores,
    *, index_heads: int, key_dim: int, step_dim: int, scan_width: int, zero_f32,
):
    """Coalesced 8-key block gather (512B keys + 32B scales) and 3D MXFP4 scoring per 256-key panel."""
    m_q = batch_weights.shape[0]
    for key_start in range(0, scan_width, INDEX_PANEL):
        panel = slice(key_start, min(key_start + INDEX_PANEL, scan_width))
        panel_w = panel.stop - panel.start
        blk_panel = slice(key_start // 8, (key_start + panel_w) // 8)
        blk_w = blk_panel.stop - blk_panel.start
        panel_blk_2d = ax.dsl.create_tensor((m_q, blk_w), ax.int32)
        # I32[m_q,P/8] contiguous physical 8-key block indices (8x fewer gathers than per-key).
        ax.dsl.move(phys_blk_rows[:, blk_panel], r=panel_blk_2d)
        panel_blk_flat = panel_blk_2d.reshape(-1)
        # MXFP4[m_q,P,I] gathered sparse candidate keys (512B per 8-key block burst).
        panel_keys = ax.dsl.index_select(keys_blk8, panel_blk_flat, dim=0).reshape(m_q, panel_w, key_dim)
        # E8M0[m_q,P,I/32] gathered sparse candidate scales (exact 32B aligned block burst).
        panel_steps = ax.dsl.index_select(steps_blk8, panel_blk_flat, dim=0).reshape(m_q, panel_w, step_dim)
        # FP32[m_q,H_idx,P] batched 3D native MXFP4 per-head logits.
        dot = ax.dsl.matmul(batch_query, panel_keys, w_scale=panel_steps, transposed=True, output_dtype=ax.fp32)
        weighted = ax.dsl.mul(ax.dsl.maximum(dot.reshape(m_q, index_heads, panel_w), zero_f32), batch_weights)
        ax.dsl.sum(weighted, dim=-2, output_dtype=ax.fp32, r=tile_scores[:, panel])


def _merge_topk_block(merge_scores, score_out, id_out, meta: dict, *, block_start=None, logical_block=None):
    """Run 4-pass batched topk(k=128) on merge_scores and update winning scores/IDs in place."""
    m_q, top_k = score_out.shape[0], meta["top_k"]
    zero_i32, one_i32, top_k_i32 = scalar(0, ax.int32), scalar(1, ax.int32), scalar(top_k, ax.int32)
    candidates = merge_scores[:, : meta["candidate_width"]]
    score_storage = merge_scores.reshape(-1, 1)
    order = ax.dsl.create_tensor((m_q, top_k), ax.int32)
    for start in range(0, top_k, TOPK_PASS):
        stop = min(start + TOPK_PASS, top_k)
        cols = slice(start, stop)
        ax.dsl.topk(candidates, k=stop - start, r_values=score_out[:, cols], r_indices=order[:, cols])
        if stop < top_k:
            scatter_ids = ax.dsl.add(order[:, cols], meta["row_offsets"]).reshape(-1)
            ax.dsl.select_scatter(meta["excluded"], scatter_ids, dim=0, r=score_storage)

    offset = ax.dsl.sub(order, top_k_i32)
    from_tile = ax.dsl.add(ax.dsl.clip(offset, min=-1, max=0), one_i32, output_dtype=ax.uint8)
    prev_ids = ax.dsl.gather(id_out, ax.dsl.clip(order, min=0, max=top_k - 1), dim=1)
    if logical_block is not None:
        curr_ids = ax.dsl.gather(logical_block, ax.dsl.maximum(offset, zero_i32), dim=1)
    else:
        curr_ids = ax.dsl.add(block_start, offset)
    ax.dsl.where(from_tile, curr_ids, prev_ids, r=id_out)


def _sort_block_ascending(scores_blk, ids_blk, out_blk):
    """Mask -inf entries to -1 and sort winning logical IDs ascending (invalid last)."""
    width = out_blk.shape[-1]
    # BF16[B,W] nonzero score-bit difference against FP32 -inf (0xFF800000).
    delta = ax.dsl.sub(scores_blk.view(ax.int32), scalar(-(1 << 23), ax.int32), output_dtype=ax.bf16)
    unit = ax.dsl.clip(delta, min=-1, max=1)
    # U8[B,W] finite-or-+inf validity flags (squaring maps both +/-1 to 1, handling +inf overflow).
    valid_flag = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
    padded_ids = ax.dsl.where(valid_flag, ids_blk, scalar(-1, ax.int32))
    rev_keys = ax.dsl.sub(scalar(0, ax.int32), ids_blk)
    sort_keys = ax.dsl.where(valid_flag, rev_keys, scalar(-(1 << 24), ax.int32))
    _, sort_order = ax.dsl.topk(sort_keys, k=width)
    ax.dsl.gather(padded_ids, sort_order, dim=1, r=out_blk)


def _sort_all_rows_ascending(best_scores, best_ids):
    """Sort all core_rows of winning logical IDs ascending in 8-row chunks."""
    core_rows, top_k = best_ids.shape
    picks = ax.dsl.create_tensor((core_rows, top_k), ax.int32)
    for row in range(0, core_rows, INDEX_QUERY_TILE):
        rows = slice(row, row + INDEX_QUERY_TILE)
        _sort_block_ascending(best_scores[rows], best_ids[rows], picks[rows])
    return picks


def _load_shared_index_tile(
    block_start, *, index_keys, index_steps, base_offset0, last_live, live_rows,
    scan_ids, scan_shard, scan_width: int, index_width: int,
    member=None, scan_blocks=None, block_limit=None,
):
    """Cooperatively load scan_width keys into SHARED_OCM and build causal position_bias."""
    num_rows = live_rows.shape[0]
    one_u8 = scalar(1, ax.uint8)
    shared_keys = ax.dsl.create_tensor((scan_width, index_keys.shape[-1]), index_keys.dtype, ax.MemoryType.SHARED_OCM)
    shared_steps = ax.dsl.create_tensor((scan_width, index_width // 32), ax.mxe8m0, ax.MemoryType.SHARED_OCM)
    logical = ax.dsl.add(scan_ids, block_start)
    phys = ax.dsl.add(ax.dsl.minimum(logical[scan_shard], last_live), base_offset0, output_dtype=ax.int32)
    ax.dsl.index_select(index_keys, phys, dim=0, r=shared_keys[scan_shard])
    ax.dsl.index_select(index_steps, phys, dim=0, r=shared_steps[scan_shard])
    predicate = ax.dsl.minimum(ax.dsl.sub(live_rows.reshape(num_rows, 1), logical, output_dtype=ax.uint8), one_u8)
    if member is not None:
        block_first = index_quotient(block_start, 8)
        group_ids = ax.dsl.minimum(ax.dsl.add(scan_blocks, block_first), block_limit)
        allowed = ax.dsl.index_select(member, group_ids, dim=1).reshape(num_rows, -1, 1)
        predicate = ax.dsl.minimum(predicate.reshape(num_rows, -1, 8), allowed).reshape(num_rows, scan_width)
    invalid = ax.dsl.sub(one_u8, predicate, output_dtype=ax.uint8)
    # BF16[T,S] 0.0 / -inf additive bias (BF16 -inf = 0xFF80 = int16 -128).
    pos_bias = ax.dsl.mul(invalid, scalar(-128, ax.int16), output_dtype=ax.int16).view(ax.bf16)
    publish(shared_keys, shared_steps)
    return shared_keys, shared_steps, pos_bias


def _prepare_block_rank_meta(cap_per_seq: int, scan_width: int) -> dict:
    """Create stride, scratch-column limit (+16), and offset constants for publish block ranking."""
    block_total = cap_per_seq // 8
    # +16 guarantees a dedicated scratch sink column at index block_total (upstream invariant).
    block_score_stride = (block_total + 16) // 16 * 16
    tile_blocks = scan_width // 8
    block_tile_stride = (tile_blocks + 15) // 16 * 16
    return {
        "block_total": block_total,
        "block_score_stride": block_score_stride,
        "tile_blocks": tile_blocks,
        "block_tile_stride": block_tile_stride,
        "scan_blocks": ax.dsl.from_numpy(np.arange(tile_blocks, dtype=np.int32)),
        "block_limit": scalar(block_total, ax.int32),
        "block_score_offsets": ax.dsl.from_numpy(
            (np.arange(INDEX_QUERY_TILE, dtype=np.int32) * block_score_stride).reshape(INDEX_QUERY_TILE, 1)
        ),
        "force_recent": scalar(np.inf, ax.fp32),
        "neg_inf_f32": scalar(-np.inf, ax.fp32),
    }


def _prepare_block_tile_scatter(block_start, visible_blocks, bmeta: dict):
    """Build flattened block_scores scatter offsets and newest-block retention mask for one tile."""
    one_i32, one_u8 = scalar(1, ax.int32), scalar(1, ax.uint8)
    tile_blocks, tile_stride = bmeta["tile_blocks"], bmeta["block_tile_stride"]
    group_ids = ax.dsl.add(bmeta["scan_blocks"], index_quotient(block_start, 8))
    group_slots = ax.dsl.minimum(group_ids, bmeta["block_limit"])
    block_dest = ax.dsl.create_tensor((INDEX_QUERY_TILE, tile_stride), ax.int32)
    ax.dsl.add(bmeta["block_score_offsets"], group_slots, r=block_dest[:, :tile_blocks])
    if tile_blocks < tile_stride:
        scratch = ax.dsl.add(bmeta["block_score_offsets"], bmeta["block_limit"])
        ax.dsl.expand(scratch, shape=block_dest[:, tile_blocks:].shape, r=block_dest[:, tile_blocks:])
    latest_block = ax.dsl.sub(visible_blocks, one_i32)
    recent = ax.dsl.add(ax.dsl.clip(ax.dsl.sub(group_ids, latest_block), min=-1, max=0), one_i32, output_dtype=ax.uint8)
    present = ax.dsl.minimum(ax.dsl.sub(visible_blocks, group_ids, output_dtype=ax.uint8), one_u8)
    return block_dest.reshape(-1), ax.dsl.minimum(recent, present)


def _update_block_maxima(tile_scores, recent_rows, block_dest, block_scores_rows, bmeta: dict):
    """Reduce 8-key groups to block maxima, force-retain newest visible block (+inf), and scatter."""
    tile_blocks, tile_stride = bmeta["tile_blocks"], bmeta["block_tile_stride"]
    block_max = ax.dsl.create_tensor((INDEX_QUERY_TILE, tile_stride), ax.fp32)
    maxima = block_max[:, :tile_blocks]
    ax.dsl.max(tile_scores.reshape(INDEX_QUERY_TILE, -1, 8), dim=-1, r=maxima)
    ax.dsl.where(recent_rows, bmeta["force_recent"], maxima, r=maxima)
    if tile_blocks < tile_stride:
        ax.dsl.expand(bmeta["neg_inf_f32"], shape=block_max[:, tile_blocks:].shape, r=block_max[:, tile_blocks:])
    ax.dsl.select_scatter(block_max.reshape(-1, 1), block_dest, dim=0, r=block_scores_rows.reshape(-1, 1))


def _store_direct_visible_blocks(visible_blocks, blocks_ddr, *, ddr_row_start: int):
    """Fast-path for latest <= 8 * block_capacity: store 0..visible_blocks-1 directly to DDR."""
    num_rows, block_capacity = visible_blocks.shape[0], blocks_ddr.shape[-1]
    block_ordinals = ax.dsl.from_numpy(np.arange(block_capacity, dtype=np.int32))
    keep = ax.dsl.minimum(ax.dsl.sub(visible_blocks, block_ordinals, output_dtype=ax.uint8), scalar(1, ax.uint8))
    table = ax.dsl.where(keep, block_ordinals, scalar(-1, ax.int32))
    ax.dsl.store(table, r=blocks_ddr[ddr_row_start : ddr_row_start + num_rows])


def _rank_and_store_blocks_width(
    block_scores, blocks_ddr, *, ddr_row_start: int, active_width: int, block_score_stride: int
):
    """Run chunked 8-row 16-pass topk(k=128) on block_scores[:, :active_width], sort, and store."""
    num_rows, block_capacity = block_scores.shape[0], blocks_ddr.shape[-1]
    b_offsets = ax.dsl.from_numpy(
        (np.arange(INDEX_QUERY_TILE, dtype=np.int32) * block_score_stride).reshape(INDEX_QUERY_TILE, 1)
    )
    excluded_scores = ax.dsl.full((INDEX_QUERY_TILE * TOPK_PASS, 1), ax.fp32, fill_value=-np.inf)
    for row in range(0, num_rows, INDEX_QUERY_TILE):
        rows = slice(row, row + INDEX_QUERY_TILE)
        best_b_scores = ax.dsl.create_tensor((INDEX_QUERY_TILE, block_capacity), ax.fp32)
        best_b_ids = ax.dsl.create_tensor((INDEX_QUERY_TILE, block_capacity), ax.int32)
        candidates = block_scores[rows, :active_width]
        score_storage = block_scores[rows].reshape(-1, 1)
        for start in range(0, block_capacity, TOPK_PASS):
            stop = min(start + TOPK_PASS, block_capacity)
            cols = slice(start, stop)
            ax.dsl.topk(candidates, k=stop - start, r_values=best_b_scores[:, cols], r_indices=best_b_ids[:, cols])
            if stop < block_capacity:
                blk_scatter = ax.dsl.add(b_offsets, best_b_ids[:, cols]).reshape(-1)
                ax.dsl.select_scatter(excluded_scores, blk_scatter, dim=0, r=score_storage)
        sorted_blk = ax.dsl.create_tensor((INDEX_QUERY_TILE, block_capacity), ax.int32)
        _sort_block_ascending(best_b_scores, best_b_ids, sorted_blk)
        ax.dsl.store(sorted_blk, r=blocks_ddr[ddr_row_start + row : ddr_row_start + row + INDEX_QUERY_TILE])


def _dispatch_publish_blocks(
    latest, visible_blocks, block_scores, blocks_ddr, *, ddr_row_start: int, bmeta: dict
):
    """Gate block ranking at runtime: skip at <=16K, half-width <=8192 at 16K..64K, full above 64K."""
    block_capacity = blocks_ddr.shape[-1]
    block_total, block_score_stride = bmeta["block_total"], bmeta["block_score_stride"]
    need_rank = ax.dsl.clip(ax.dsl.sub(latest, scalar(8 * block_capacity, ax.int32)), min=0, max=1)

    def do_direct(cond_in, lat_in, vis_in, bs_in, bddr_in):
        _store_direct_visible_blocks(vis_in, bddr_in, ddr_row_start=ddr_row_start)
        return cond_in, bddr_in

    def do_rank(cond_in, lat_in, vis_in, bs_in, bddr_in):
        if block_total > 8192:
            over_64k = ax.dsl.clip(ax.dsl.sub(lat_in, scalar(65536, ax.int32)), min=0, max=1)

            def rank_full(c2, b2, d2):
                _rank_and_store_blocks_width(
                    b2, d2, ddr_row_start=ddr_row_start,
                    active_width=block_total, block_score_stride=block_score_stride,
                )
                return c2, d2

            def rank_64k(c2, b2, d2):
                _rank_and_store_blocks_width(
                    b2, d2, ddr_row_start=ddr_row_start,
                    active_width=8192, block_score_stride=block_score_stride,
                )
                return c2, d2

            ax.dsl.if_op(over_64k, None, rank_full, rank_64k, over_64k, bs_in, bddr_in)
        else:
            _rank_and_store_blocks_width(
                bs_in, bddr_in, ddr_row_start=ddr_row_start,
                active_width=block_total, block_score_stride=block_score_stride,
            )
        return cond_in, bddr_in

    ax.dsl.if_op(need_rank, None, do_rank, do_direct, need_rank, latest, visible_blocks, block_scores, blocks_ddr)


def _score_and_merge_dense_rows(
    iq_chunk, iw_chunk, shared_keys, shared_steps, pos_bias, scores, ids, block_start, meta: dict,
    *, zero_f32, blk_scores=None, recent=None, block_dest=None, bmeta=None,
):
    """Score all 8-query blocks against SHARED_OCM keys, optionally update block_scores, and merge topk."""
    num_rows, index_heads, index_width = iq_chunk.shape
    top_k, cand_w, stride = meta["top_k"], meta["candidate_width"], meta["merge_stride"]
    for row in range(0, num_rows, INDEX_QUERY_TILE):
        rows = slice(row, row + INDEX_QUERY_TILE)
        batch_q = iq_chunk[rows].reshape(INDEX_QUERY_TILE * index_heads, index_width)
        batch_w = iw_chunk[rows].reshape(INDEX_QUERY_TILE, index_heads, 1)
        merge_scores = ax.dsl.create_tensor((INDEX_QUERY_TILE, stride), ax.fp32)
        tile_scores = merge_scores[:, top_k:cand_w]
        ax.dsl.move(scores[rows], r=merge_scores[:, :top_k])
        _score_shared_panel_block(
            batch_q, batch_w, shared_keys, shared_steps, tile_scores,
            index_heads=index_heads, scan_width=meta["scan_width"], zero_f32=zero_f32,
        )
        ax.dsl.add(tile_scores, pos_bias[rows], output_dtype=ax.fp32, r=tile_scores)
        if blk_scores is not None:
            _update_block_maxima(tile_scores, recent[rows], block_dest, blk_scores[rows], bmeta)
        _merge_topk_block(merge_scores, scores[rows], ids[rows], meta, block_start=block_start)


def _run_coop_dense_scan(
    iq_chunk, iw_chunk, live_chunk, *, index_keys, index_steps, base_offset0, latest, last_live,
    top_k: int, core: int, scan_width: int, visible_blocks_chunk=None, cap_per_seq: int = 0,
    blocks_ddr=None, ddr_row_start: int = 0, rank_blocks: bool = False,
    member=None, mask_scan_blocks=None, mask_block_limit=None,
):
    """Unified 4-core cooperative SHARED_OCM scan for full, publish, and dense reindex modes."""
    num_rows, _, index_width = iq_chunk.shape
    scan_shard = slice(core * (scan_width // 4), (core + 1) * (scan_width // 4))
    meta = _make_merge_meta(top_k, scan_width)
    zero_i32, zero_f32 = scalar(0, ax.int32), scalar(0.0, ax.fp32)
    scan_width_i32 = scalar(scan_width, ax.int32)
    scan_ids = ax.dsl.from_numpy(np.arange(scan_width, dtype=np.int32))
    best_scores = ax.dsl.full((num_rows, top_k), ax.fp32, fill_value=-np.inf)
    best_ids = ax.dsl.full((num_rows, top_k), ax.int32, fill_value=-1)
    bmeta = _prepare_block_rank_meta(cap_per_seq, scan_width) if rank_blocks else None
    block_state = (
        (ax.dsl.full((num_rows, bmeta["block_score_stride"]), ax.fp32, fill_value=-np.inf),)
        if rank_blocks
        else ()
    )

    def scan_history_tile(block_start, scores, ids, *blk_st):
        shared_keys, shared_steps, pos_bias = _load_shared_index_tile(
            block_start, index_keys=index_keys, index_steps=index_steps, base_offset0=base_offset0,
            last_live=last_live, live_rows=live_chunk, scan_ids=scan_ids, scan_shard=scan_shard,
            scan_width=scan_width, index_width=index_width,
            member=member, scan_blocks=mask_scan_blocks, block_limit=mask_block_limit,
        )
        blk_scores = blk_st[0] if rank_blocks else None
        if rank_blocks:
            block_dest, recent = _prepare_block_tile_scatter(block_start, visible_blocks_chunk, bmeta)
        else:
            block_dest, recent = None, None
        _score_and_merge_dense_rows(
            iq_chunk, iw_chunk, shared_keys, shared_steps, pos_bias, scores, ids, block_start, meta,
            zero_f32=zero_f32, blk_scores=blk_scores, recent=recent, block_dest=block_dest, bmeta=bmeta,
        )
        # Prevent fast cores from overwriting SHARED_OCM shared_keys on iteration t+1 (WAR guard).
        ax.parallel.sync_all()
        return scores, ids, *blk_st

    scan_index = ax.dsl.create_tensor((1,), ax.int32)
    best_scores, best_ids, *block_state = ax.dsl.range(
        scan_index, zero_i32, latest, scan_width_i32, scan_history_tile, best_scores, best_ids, *block_state
    )
    picks_chunk = _sort_all_rows_ascending(best_scores, best_ids)
    if rank_blocks and blocks_ddr is not None:
        _dispatch_publish_blocks(
            latest, visible_blocks_chunk, block_state[0], blocks_ddr,
            ddr_row_start=ddr_row_start, bmeta=bmeta,
        )
    return picks_chunk


def cooperative_select_positions_full(
    iq_own, iw_own, base_offset0, index, index_scale, lengths_own, global_max_len,
    top_k: int, core: int, *, scan_width: int = 2048,
):
    """Run 4-core cooperative SHARED_OCM full-history sparse indexer -> I32[core_rows, top_k]."""
    core_rows = iq_own.shape[0]
    assert core_rows % INDEX_QUERY_TILE == 0 and scan_width % 4 == 0
    one_i32 = scalar(1, ax.int32)
    latest = ax.dsl.maximum(global_max_len, one_i32)
    last_live = ax.dsl.sub(latest, one_i32)
    index_keys = index.view(datatype.mxfp4_x2) if index.dtype == ax.uint8 else index
    index_steps = index_scale.view(ax.mxe8m0)
    picks = _run_coop_dense_scan(
        iq_own, iw_own, lengths_own, index_keys=index_keys, index_steps=index_steps,
        base_offset0=base_offset0, latest=latest, last_live=last_live,
        top_k=top_k, core=core, scan_width=scan_width,
    )
    return ax.dsl.where(valid_ids(picks, lengths_own.reshape(core_rows, 1)), picks, scalar(-1, ax.int32))


def cooperative_select_positions_publish(
    iq_own, iw_own, base_offset0, index, index_scale, lengths_own, global_max_len,
    top_k: int, cap_per_seq: int, blocks_ddr, owner: slice, core: int,
):
    """Run 4-core cooperative SHARED_OCM publish indexer (scan_width=4096) + fused block ranking."""
    core_rows = iq_own.shape[0]
    assert core_rows % INDEX_QUERY_TILE == 0
    one_i32, slot_capacity = scalar(1, ax.int32), scalar(cap_per_seq, ax.int32)
    live = ax.dsl.minimum(lengths_own, slot_capacity)
    latest = ax.dsl.maximum(ax.dsl.minimum(global_max_len, slot_capacity), one_i32)
    last_live = ax.dsl.sub(latest, one_i32)
    visible_blocks = index_quotient(ax.dsl.add(live.reshape(core_rows, 1), scalar(7, ax.int32)), 8)

    block_capacity = blocks_ddr.shape[-1] if blocks_ddr is not None else 0
    rank_blocks = bool(block_capacity and cap_per_seq > 8 * block_capacity)
    scan_width = (min(4096, cap_per_seq) + 7) // 8 * 8
    assert scan_width % 4 == 0
    index_keys = index.view(datatype.mxfp4_x2) if index.dtype == ax.uint8 else index
    index_steps = index_scale.view(ax.mxe8m0)

    split_halves = rank_blocks and (cap_per_seq // 8) > MAX_SINGLE_PASS_BLOCKS and core_rows >= 2 * INDEX_QUERY_TILE
    chunks = (slice(0, core_rows // 2), slice(core_rows // 2, core_rows)) if split_halves else (slice(0, core_rows),)
    picks = ax.dsl.create_tensor((core_rows, top_k), ax.int32) if split_halves else None
    for c_sl in chunks:
        c_picks = _run_coop_dense_scan(
            iq_own[c_sl], iw_own[c_sl], live[c_sl], index_keys=index_keys, index_steps=index_steps,
            base_offset0=base_offset0, latest=latest, last_live=last_live, top_k=top_k, core=core,
            scan_width=scan_width, visible_blocks_chunk=visible_blocks[c_sl], cap_per_seq=cap_per_seq,
            blocks_ddr=blocks_ddr, ddr_row_start=owner.start + c_sl.start, rank_blocks=rank_blocks,
        )
        if split_halves:
            ax.dsl.move(c_picks, r=picks[c_sl])
        else:
            picks = c_picks

    if blocks_ddr is not None and not rank_blocks:
        _store_direct_visible_blocks(visible_blocks, blocks_ddr, ddr_row_start=owner.start)
    return picks


def _build_block_membership_shocm(table, counts, *, cap_per_seq: int, core: int):
    """Build per-core candidate block membership bitmap in SHARED_OCM for cap <= 16*block_capacity."""
    core_rows, block_capacity = table.shape
    block_total = cap_per_seq // 8
    # +32 guarantees a scratch sink column at index block_total (upstream invariant).
    membership_width = (block_total + 32) // 32 * 32
    block_stride = (block_capacity + 15) // 16 * 16
    one_i32, block_limit = scalar(1, ax.int32), scalar(block_total, ax.int32)
    block_ordinals = ax.dsl.from_numpy(np.arange(block_capacity, dtype=np.int32))
    block_row_offsets = ax.dsl.from_numpy(
        (np.arange(INDEX_QUERY_TILE, dtype=np.int32) * membership_width).reshape(INDEX_QUERY_TILE, 1)
    )
    member_writes = ax.dsl.ones((INDEX_QUERY_TILE * block_stride, 1), ax.uint8)

    shared_member = ax.dsl.create_tensor((4, core_rows, membership_width), ax.uint8, ax.MemoryType.SHARED_OCM)
    member = shared_member[slice(core, core + 1)].reshape(core_rows, membership_width)
    ax.dsl.expand(scalar(0, ax.uint8), shape=member.shape, r=member)
    for row in range(0, core_rows, INDEX_QUERY_TILE):
        rows = slice(row, row + INDEX_QUERY_TILE)
        blk_low_ok = ax.dsl.clip(ax.dsl.add(table[rows], one_i32), min=0, max=1)
        blk_high_ok = ax.dsl.clip(ax.dsl.sub(block_limit, table[rows]), min=0, max=1)
        present = ax.dsl.clip(ax.dsl.sub(counts[rows], block_ordinals), min=0, max=1)
        keep = ax.dsl.mul(ax.dsl.mul(blk_low_ok, blk_high_ok, output_dtype=ax.uint8), present, output_dtype=ax.uint8)
        safe_blocks = ax.dsl.where(keep, table[rows], block_limit)
        member_offsets = ax.dsl.create_tensor((INDEX_QUERY_TILE, block_stride), ax.int32)
        ax.dsl.add(safe_blocks, block_row_offsets, r=member_offsets[:, :block_capacity])
        if block_capacity < block_stride:
            scratch = ax.dsl.add(block_limit, block_row_offsets)
            ax.dsl.expand(scratch, shape=member_offsets[:, block_capacity:].shape, r=member_offsets[:, block_capacity:])
        ax.dsl.select_scatter(member_writes, member_offsets.reshape(-1), dim=0, r=member[rows].reshape(-1, 1))
    return member, block_limit


def _prepare_sparse_blk8_tile(
    block_start, live, table, counts, base_blk,
    *, scan_width: int, block_limit, scan_blocks, block_lanes, last_block_ord,
):
    """Gather candidate blocks and compute logical keys, 8-key physical block IDs, and position_bias."""
    core_rows = live.shape[0]
    one_i32, one_u8 = scalar(1, ax.int32), scalar(1, ax.uint8)
    ordinals = ax.dsl.add(scan_blocks, index_quotient(block_start, 8))
    candidates = ax.dsl.index_select(table, ax.dsl.minimum(ordinals, last_block_ord), dim=1)
    # I32[T,S/8] address-safe 8-key physical block IDs (base_offset0 is always a multiple of 8).
    blk_low_ok = ax.dsl.clip(ax.dsl.add(candidates, one_i32), min=0, max=1)
    blk_high_ok = ax.dsl.clip(ax.dsl.sub(block_limit, candidates), min=0, max=1)
    inside = ax.dsl.clip(ax.dsl.sub(counts, ordinals), min=0, max=1)
    blk_valid = ax.dsl.mul(ax.dsl.mul(blk_low_ok, blk_high_ok, output_dtype=ax.uint8), inside, output_dtype=ax.uint8)
    phys_blk = ax.dsl.add(ax.dsl.mul(candidates, blk_valid, output_dtype=ax.int32), base_blk, output_dtype=ax.int32)
    # I32[T,S] per-key logical candidate positions and causal visibility mask.
    logical = ax.dsl.add(ax.dsl.mul(candidates.reshape(core_rows, -1, 1), scalar(8, ax.int32)), block_lanes).reshape(
        core_rows, scan_width
    )
    log_low_ok = ax.dsl.clip(ax.dsl.add(logical, one_i32), min=0, max=1)
    log_high_ok = ax.dsl.clip(ax.dsl.sub(live.reshape(core_rows, 1), logical), min=0, max=1)
    keep = ax.dsl.mul(log_low_ok, log_high_ok, output_dtype=ax.uint8)
    predicate = ax.dsl.mul(keep.reshape(core_rows, -1, 8), inside.reshape(core_rows, -1, 1), output_dtype=ax.uint8)
    predicate = predicate.reshape(core_rows, scan_width)
    invalid = ax.dsl.sub(one_u8, predicate, output_dtype=ax.uint8)
    pos_bias = ax.dsl.mul(invalid, scalar(-128, ax.int16), output_dtype=ax.int16).view(ax.bf16)
    return logical, phys_blk, pos_bias


def _run_reindex_sparse_scan(
    iq_own, iw_own, live, table, counts,
    *, index_keys, index_steps, base_offset0, latest, top_k: int, cap_per_seq: int, scan_width: int,
):
    """Run batched 8-query sparse candidate block scan with 8-key coalesced gather + 3D MXFP4 matmul."""
    core_rows, index_heads, _ = iq_own.shape
    key_dim, step_dim = index_keys.shape[-1], index_steps.shape[-1]
    usable_rows = (index_keys.shape[0] // 8) * 8
    keys_blk8 = index_keys[:usable_rows].reshape(-1, 8 * key_dim)
    steps_blk8 = index_steps[:usable_rows].reshape(-1, 8 * step_dim)
    base_blk = index_quotient(base_offset0, 8)
    block_limit = scalar(cap_per_seq // 8, ax.int32)

    meta = _make_merge_meta(top_k, scan_width)
    zero_i32, zero_f32 = scalar(0, ax.int32), scalar(0.0, ax.fp32)
    scan_width_i32 = scalar(scan_width, ax.int32)
    last_block_ord = scalar(table.shape[-1] - 1, ax.int32)
    scan_blocks = ax.dsl.from_numpy(np.arange(scan_width // 8, dtype=np.int32))
    block_lanes = ax.dsl.from_numpy(np.arange(8, dtype=np.int32))
    best_scores = ax.dsl.full((core_rows, top_k), ax.fp32, fill_value=-np.inf)
    best_ids = ax.dsl.full((core_rows, top_k), ax.int32, fill_value=-1)

    def scan_sparse_tile(block_start, scores, ids):
        logical, phys_blk, pos_bias = _prepare_sparse_blk8_tile(
            block_start, live, table, counts, base_blk,
            scan_width=scan_width, block_limit=block_limit, scan_blocks=scan_blocks,
            block_lanes=block_lanes, last_block_ord=last_block_ord,
        )
        for row in range(0, core_rows, INDEX_QUERY_TILE):
            rows = slice(row, row + INDEX_QUERY_TILE)
            merge_scores = ax.dsl.create_tensor((INDEX_QUERY_TILE, meta["merge_stride"]), ax.fp32)
            tile_scores = merge_scores[:, top_k : meta["candidate_width"]]
            ax.dsl.move(scores[rows], r=merge_scores[:, :top_k])
            _score_sparse_blk8_panel_block(
                iq_own[rows], iw_own[rows].reshape(INDEX_QUERY_TILE, index_heads, 1),
                keys_blk8, steps_blk8, phys_blk[rows], tile_scores,
                index_heads=index_heads, key_dim=key_dim, step_dim=step_dim,
                scan_width=scan_width, zero_f32=zero_f32,
            )
            ax.dsl.add(tile_scores, pos_bias[rows], output_dtype=ax.fp32, r=tile_scores)
            _merge_topk_block(merge_scores, scores[rows], ids[rows], meta, logical_block=logical[rows])
        return scores, ids

    scan_index = ax.dsl.create_tensor((1,), ax.int32)
    best_scores, best_ids = ax.dsl.range(
        scan_index, zero_i32, latest, scan_width_i32, scan_sparse_tile, best_scores, best_ids
    )
    return _sort_all_rows_ascending(best_scores, best_ids)


def cooperative_select_positions_reindex(
    iq_own, iw_own, base_offset0, index, index_scale, lengths_own, blocks_ddr, owner: slice,
    top_k: int, cap_per_seq: int, core: int,
):
    """Run batched 8-query reindex over published candidate blocks (sparse_scan when cap > 16*2048)."""
    core_rows = iq_own.shape[0]
    assert blocks_ddr is not None and core_rows % INDEX_QUERY_TILE == 0
    block_capacity = blocks_ddr.shape[-1]
    sparse_scan = cap_per_seq > 16 * block_capacity
    scan_capacity = 8 * block_capacity if sparse_scan else cap_per_seq
    scan_width = (min(2048 if sparse_scan else 4096, scan_capacity) + 7) // 8 * 8
    assert scan_width % 8 == 0

    one_i32 = scalar(1, ax.int32)
    live = ax.dsl.minimum(lengths_own, scalar(cap_per_seq, ax.int32))
    table = ax.dsl.load(blocks_ddr[owner])
    counts = ax.dsl.minimum(
        index_quotient(ax.dsl.add(live.reshape(core_rows, 1), scalar(7, ax.int32)), 8),
        scalar(block_capacity, ax.int32),
    )
    scan_length = ax.dsl.mul(counts, scalar(8, ax.int32)).reshape(core_rows) if sparse_scan else live

    core_limits = ax.dsl.create_tensor((4,), ax.int32, ax.MemoryType.SHARED_OCM)
    ax.dsl.max(scan_length, dim=0, keepdim=True, r=core_limits[slice(core, core + 1)])
    publish(core_limits)
    latest = ax.dsl.maximum(ax.dsl.max(core_limits, dim=0, keepdim=True), one_i32)
    last_live = ax.dsl.sub(latest, one_i32)

    index_keys = index.view(datatype.mxfp4_x2) if index.dtype == ax.uint8 else index
    index_steps = index_scale.view(ax.mxe8m0)
    if sparse_scan:
        return _run_reindex_sparse_scan(
            iq_own, iw_own, live, table, counts, index_keys=index_keys, index_steps=index_steps,
            base_offset0=base_offset0, latest=latest, top_k=top_k, cap_per_seq=cap_per_seq, scan_width=scan_width,
        )
    member, block_limit = _build_block_membership_shocm(table, counts, cap_per_seq=cap_per_seq, core=core)
    return _run_coop_dense_scan(
        iq_own, iw_own, live, index_keys=index_keys, index_steps=index_steps,
        base_offset0=base_offset0, latest=latest, last_live=last_live,
        top_k=top_k, core=core, scan_width=scan_width,
        member=member, mask_scan_blocks=ax.dsl.from_numpy(np.arange(scan_width // 8, dtype=np.int32)),
        mask_block_limit=block_limit,
    )
