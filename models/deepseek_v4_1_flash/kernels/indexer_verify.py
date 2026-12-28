"""4-Core Cooperative Multi-Row Verify Indexer (T <= 8, ctx >= 16K).

Eliminates 4x (T=4) / 8x (T=8) redundant DDR key scans and 3-core idle time (T=1)
in `attention_batched_opt` for single-sequence decode/verify (`L2/L8/L14/L20`).
Uses BF16 score tiles (matching `_score_tile_batched` for 2x faster DAU Top-K).

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.opset import datatype

from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import index_quotient, valid_ids
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar

VERIFY_COOP_TILE = 2048
VERIFY_SHARD_K = 256
VERIFY_SHARD_BK = 512



def _score_verify_tile_multi(iq_flat, iw_3d, base_off, index, index_scale, ids_t, valid_t, rows: int, index_desc=None, index_scale_desc=None):
    """Score T queries x 32 heads against one shared 2048-key tile into BF16[T, 2048]."""
    tile = ids_t.shape[0]
    ih = iw_3d.shape[1]
    safe = ax.dsl.mul(ids_t, valid_t, output_dtype=ax.int32)
    phys = ax.dsl.add(safe, base_off, output_dtype=ax.int32)
    scores_all = ax.dsl.create_tensor((rows, tile), ax.bf16)
    zero_f = scalar(0.0, ax.fp32)
    for p0 in range(0, tile, 512):
        p1 = min(p0 + 512, tile)
        pw = p1 - p0
        k_sl = index_desc.load((phys[p0:p1], 0)) if index_desc is not None else ax.dsl.index_select(index, phys[p0:p1], dim=0)
        s_sl = index_scale_desc.load((phys[p0:p1], 0)) if index_scale_desc is not None else ax.dsl.index_select(index_scale, phys[p0:p1], dim=0)
        dot = ax.dsl.matmul(
            iq_flat,
            k_sl.view(datatype.mxfp4_x2),
            transposed=True,
            w_scale=s_sl.view(ax.mxe8m0),
            output_dtype=ax.fp32,
        ).reshape(rows, ih, pw)
        ax.dsl.maximum(dot, zero_f, r=dot)
        weighted = ax.dsl.mul(dot, iw_3d, output_dtype=ax.fp32)
        ax.dsl.sum(weighted, dim=1, output_dtype=ax.bf16, r=scores_all[:, p0:p1])
    return scores_all


def _merge_shard_topk(prev_s, prev_i, tile_s, tile_i, k: int):
    """Merge [1, k] running winners with [1, W] BF16 tile scores into [1, k] BF16/I32."""
    merged_s = ax.dsl.concat(prev_s, tile_s, dim=-1)
    merged_i = ax.dsl.concat(prev_i, tile_i, dim=-1)
    new_s, order = ax.dsl.topk(merged_s, k=k)
    new_i = ax.dsl.index_select(merged_i.reshape(-1), order.reshape(-1), dim=0).reshape(1, k)
    return new_s, new_i


def _compute_shard_bounds(core: int, max_len):
    """Compute 4-core uniform-trip disjoint shard bounds [scan_start, scan_stop)."""
    one_i = scalar(1, ax.int32)
    tile_i = scalar(VERIFY_COOP_TILE, ax.int32)
    total_tiles = ax.dsl.maximum(
        one_i, index_quotient(max_len + scalar(VERIFY_COOP_TILE - 1, ax.int32), VERIFY_COOP_TILE)
    )
    tiles_per_core = index_quotient(total_tiles + scalar(3, ax.int32), 4)
    start_tile = scalar(core, ax.int32) * tiles_per_core
    scan_start = start_tile * tile_i
    scan_stop = ax.dsl.minimum((start_tile + tiles_per_core) * tile_i, max_len)
    return scan_start, scan_stop, tiles_per_core


def _init_coop_state(rows: int, shard_k: int, rank_blocks: bool, shard_bk: int):
    """Allocate per-row running top-k (and optional L20 block top-k) state tensors."""
    state = []
    for _ in range(rows):
        state.append(ax.dsl.full((1, shard_k), ax.bf16, fill_value=-3e38))
        state.append(ax.dsl.full((1, shard_k), ax.int32, fill_value=-1))
        if rank_blocks:
            state.append(ax.dsl.full((1, shard_bk), ax.bf16, fill_value=-3e38))
            state.append(ax.dsl.full((1, shard_bk), ax.int32, fill_value=-1))
    return state


def _publish_shard_winners(core: int, rows: int, final_st, shard_k: int, rank_blocks: bool, shard_bk: int):
    """Publish each core local top-k winners into SHARED_OCM for cross-core merge."""
    stride_st = 4 if rank_blocks else 2
    sh_s = ax.dsl.create_tensor((rows, 4, shard_k), ax.bf16, ax.MemoryType.SHARED_OCM)
    sh_i = ax.dsl.create_tensor((rows, 4, shard_k), ax.int32, ax.MemoryType.SHARED_OCM)
    sh_bs = ax.dsl.create_tensor((rows, 4, shard_bk), ax.bf16, ax.MemoryType.SHARED_OCM) if rank_blocks else None
    sh_bi = ax.dsl.create_tensor((rows, 4, shard_bk), ax.int32, ax.MemoryType.SHARED_OCM) if rank_blocks else None
    for r_i in range(rows):
        ax.dsl.move(final_st[r_i * stride_st].reshape(1, 1, shard_k), r=sh_s[r_i : r_i + 1, core : core + 1])
        ax.dsl.move(final_st[r_i * stride_st + 1].reshape(1, 1, shard_k), r=sh_i[r_i : r_i + 1, core : core + 1])
        if rank_blocks:
            ax.dsl.move(final_st[r_i * stride_st + 2].reshape(1, 1, shard_bk), r=sh_bs[r_i : r_i + 1, core : core + 1])
            ax.dsl.move(final_st[r_i * stride_st + 3].reshape(1, 1, shard_bk), r=sh_bi[r_i : r_i + 1, core : core + 1])
    if rank_blocks:
        publish(sh_s, sh_i, sh_bs, sh_bi)
    else:
        publish(sh_s, sh_i)
    return sh_s, sh_i, sh_bs, sh_bi


def _finalize_coop_winners(
    owner: slice, sh_s, sh_i, selected, k_sel: int, shard_k: int,
    rank_blocks: bool, sh_bs, sh_bi, blocks, bk: int, shard_bk: int,
):
    """Merge 4-core shard winners in SHARED_OCM into final per-row Top-K (and L20 blocks)."""
    if owner.start >= owner.stop:
        return None
    loc_n = owner.stop - owner.start
    picks = ax.dsl.create_tensor((loc_n, k_sel), ax.int32)
    for lane in range(loc_n):
        r_idx = owner.start + lane
        cand_s = ax.dsl.create_tensor((1, 4 * shard_k), ax.bf16)
        cand_i = ax.dsl.create_tensor((4 * shard_k,), ax.int32)
        ax.dsl.move(sh_s[r_idx : r_idx + 1].reshape(1, 4 * shard_k), r=cand_s)
        ax.dsl.move(sh_i[r_idx : r_idx + 1].reshape(4 * shard_k), r=cand_i)
        _, ord_k = ax.dsl.topk(cand_s, k=k_sel)
        win_i = ax.dsl.index_select(cand_i, ord_k.reshape(-1), dim=0).reshape(1, k_sel)
        ax.dsl.move(win_i, r=picks[lane : lane + 1])
        if rank_blocks and blocks is not None:
            bc_s = ax.dsl.create_tensor((1, 4 * shard_bk), ax.bf16)
            bc_i = ax.dsl.create_tensor((4 * shard_bk,), ax.int32)
            ax.dsl.move(sh_bs[r_idx : r_idx + 1].reshape(1, 4 * shard_bk), r=bc_s)
            ax.dsl.move(sh_bi[r_idx : r_idx + 1].reshape(4 * shard_bk), r=bc_i)
            _, ord_b = ax.dsl.topk(bc_s, k=bk)
            win_b = ax.dsl.index_select(bc_i, ord_b.reshape(-1), dim=0).reshape(1, bk)
            ax.dsl.store(win_b, r=blocks[r_idx : r_idx + 1])
    ax.dsl.store(picks, r=selected[owner])
    return picks


def select_positions_coop_verify(
    iq_sh,
    iw_sh,
    base_off,
    all_lens,
    global_max_len,
    cap_per_seq: int,
    index,
    index_scale,
    blocks,
    selected,
    mode: str,
    owner: slice,
    index_start_addr=None,
    index_scale_start_addr=None,
):
    """4-core cooperative multi-row sparse indexer for same-sequence T <= 8 verify steps."""
    rows, ih, idim = iq_sh.shape
    core = ax.program_id(0)
    k_sel = selected.shape[-1]
    bk = blocks.shape[-1] if (mode == "publish" and blocks is not None) else 0
    rank_blocks = bool(bk and cap_per_seq > 8 * bk)
    shard_k = 512 if rows == 1 else VERIFY_SHARD_K
    shard_bk = VERIFY_SHARD_BK

    iq_flat = ax.dsl.create_tensor((rows * ih, idim), iq_sh.dtype)
    ax.dsl.move(iq_sh.reshape(rows * ih, idim), r=iq_flat)
    iw_3d = ax.dsl.create_tensor((rows, ih, 1), ax.fp32)
    ax.dsl.move(iw_sh.reshape(rows, ih, 1), r=iw_3d)
    lens_loc = ax.dsl.create_tensor((rows,), ax.int32)
    ax.dsl.move(all_lens, r=lens_loc)

    scan_start, scan_stop, n_tiles = _compute_shard_bounds(core, global_max_len)
    offsets = ax.dsl.from_numpy(np.arange(VERIFY_COOP_TILE, dtype=np.int32))
    blk_offs = ax.dsl.from_numpy(np.arange(VERIFY_COOP_TILE // 8, dtype=np.int32)) if rank_blocks else None
    neg_inf, pos_inf, neg_one = scalar(-3e38, ax.bf16), scalar(3e38, ax.bf16), scalar(-1, ax.int32)
    zero_i, one_i, tile_i = scalar(0, ax.int32), scalar(1, ax.int32), scalar(VERIFY_COOP_TILE, ax.int32)
    stride_st = 4 if rank_blocks else 2

    def tile_step(it, *state):
        # Create tensor descriptors inside the range body so the encoded OCM start_addr_32b
        # is scoped to each iteration and never clobbered by OCM liveness reuse across iterations.
        idx_d = (
            ax.dsl.make_tensor_descriptor(
                index, shape=index.shape, strides=(index.shape[1], 1), block_shape=(1, index.shape[1]), start_addr=index_start_addr
            )
            if index_start_addr is not None else None
        )
        idx_sc_d = (
            ax.dsl.make_tensor_descriptor(
                index_scale, shape=index_scale.shape, strides=(index_scale.shape[1], 1), block_shape=(1, index_scale.shape[1]), start_addr=index_scale_start_addr
            )
            if index_scale_start_addr is not None else None
        )
        ids_t = offsets + (scan_start + it * tile_i)
        scores_all = _score_verify_tile_multi(
            iq_flat, iw_3d, base_off, index, index_scale, ids_t, valid_ids(ids_t, scan_stop), rows,
            index_desc=idx_d, index_scale_desc=idx_sc_d,
        )
        ids_row = ids_t.reshape(1, VERIFY_COOP_TILE)
        nxt = []
        for r_i in range(rows):
            len_r = lens_loc[r_i : r_i + 1]
            row_lim = ax.dsl.minimum(scan_stop, len_r)
            v_r = valid_ids(ids_t, row_lim).reshape(1, VERIFY_COOP_TILE)
            s_r = ax.dsl.where(v_r, scores_all[r_i : r_i + 1], neg_inf)
            i_r = ax.dsl.where(v_r, ids_row, neg_one)
            ns, ni = _merge_shard_topk(state[r_i * stride_st], state[r_i * stride_st + 1], s_r, i_r, shard_k)
            nxt.extend((ns, ni))
            if rank_blocks:
                ord_b = index_quotient(ids_t[:1], 8) + blk_offs
                newest = index_quotient(len_r - one_i, 8)
                live_b = valid_ids(ord_b, index_quotient(row_lim + scalar(7, ax.int32), 8))
                is_last = ax.dsl.mul(live_b, ax.dsl.clip(ord_b - newest + one_i, min=0, max=1), output_dtype=ax.uint8)
                bs = ax.dsl.where(is_last, pos_inf, ax.dsl.max(s_r.reshape(-1, 8), dim=-1))
                bi = ax.dsl.where(live_b, ord_b, neg_one)
                nbs, nbi = _merge_shard_topk(
                    state[r_i * stride_st + 2],
                    state[r_i * stride_st + 3],
                    bs.reshape(1, -1),
                    bi.reshape(1, -1),
                    shard_bk,
                )
                nxt.extend((nbs, nbi))
        return tuple(nxt)

    init_state = _init_coop_state(rows, shard_k, rank_blocks, shard_bk)
    final_st = ax.dsl.range(scalar(0, ax.int32), zero_i, n_tiles, one_i, tile_step, *init_state)
    sh_s, sh_i, sh_bs, sh_bi = _publish_shard_winners(core, rows, final_st, shard_k, rank_blocks, shard_bk)
    return _finalize_coop_winners(
        owner, sh_s, sh_i, selected, k_sel, shard_k, rank_blocks, sh_bs, sh_bi, blocks, bk, shard_bk
    )
