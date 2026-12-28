"""4-core Multi-Sequence Batched Attention kernel for DeepSeek-V4.1-Flash (C = 2..8, T = 8/16/32).

Shares 100% of Attention weight reads (hc, W_qa, W_qb, W_kv, W_oa, W_ob, wc, wg, wk, wi, wh)
across up to MAX_SEQS=8 concurrent sequences in a single NPU launch while preserving strict
per-sequence KV isolation (zero cross-sequence leakage, zero extra weight CMM).

Contiguous 8-slot + 1-trash-row KV pool layout (zero-copy compatible with single-seq C=1):
  - swa:       FP8[2049, 512]   (slot s owns [s*256 .. s*256+255]; row 2048 = pad trash)
  - swa_scale: U8[2049, 16]
  - main:      U8[8*cap+1, 256] (cap=4096 for ratio=2 -> 32769; cap=8192 for ratio=1 -> 65537)
  - main_scale:FP8[8*cap+1, 32]
  - index:     U8[8*cap+1, 64]
  - index_scale:U8[8*cap+1, 4]

Kept in a dedicated module so `attention_opt.py` AST and all existing AOT keys stay 100% untouched.
Zero `ax.dsl.nonzero` usage; zero edits to `npu-codebase`.
"""

from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.opset import datatype
from ax_kernels.utils import rmsnorm, token_slice

from .linear_opt import (
    distributed_projection,
    project_context,
)
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import (
    BYTE_INDEX_TILE,
    INDEX_TILE,
    _merge_scores,
    _ordered_ids,
    prefix_ids,
    ring_slots,
    rotate,
    valid_ids,
    window_mask,
)
from ax_kernels.deepseek_v4_1_flash_c4.cache import rounded_index_query
from ax_kernels.deepseek_v4_1_flash_c4.common import (
    begin_branch,
    hidden_projection_tiles,
    index_quotient,
    publish,
    scalar,
    value,
)
from .linear_opt import linear

from .indexer_verify import select_positions_coop_verify
from .kv_native import (
    maybe_preload_main_scale_shocm,
    native_sparse_attention_row,
    quantize_index_mxfp4,
    quantize_main_nvfp4,
    quantize_swa_mxfp8,
)
from .attention_opt import (
    _distributed_projection_pipelined,
    _project_context_pipelined,
)
from .mhc_opt import mhc_ksplit_begin

SWA_RING_CAP = 256


def _make_row_desc(tensor, start_addr):
    """Build a capacity-independent 1-row DDR descriptor when start_addr (U32[2]) is given."""
    if start_addr is None or tensor is None:
        return None
    return ax.dsl.make_tensor_descriptor(
        tensor,
        shape=tensor.shape,
        strides=(tensor.shape[1], 1),
        block_shape=(1, tensor.shape[1]),
        start_addr=start_addr,
    )


def _gather_rows(tensor, idx, desc=None):
    """Gather rows by 1D I32 indices via descriptor (runtime 64-bit PA) or static index_select."""
    if desc is not None:
        return desc.load((idx, 0))
    return ax.dsl.index_select(tensor, idx, dim=0)


def _score_tile_batched(query, head_weight, base_offset, cache, scales, ids, valid, index_desc=None, index_scale_desc=None):
    """Score tile of compressed index keys belonging strictly to one sequence's [base_offset .. base_offset+cap)."""
    tile = ids.shape[0]
    safe_logical = ax.dsl.mul(ids, valid, output_dtype=ax.int32)
    phys = ax.dsl.add(safe_logical, base_offset, output_dtype=ax.int32)
    score = ax.dsl.create_tensor((1, tile), ax.bf16)
    for start in range(0, tile, 512):
        part = slice(start, min(start + 512, tile))
        keys = _gather_rows(cache, phys[part], index_desc)
        scale = _gather_rows(scales, phys[part], index_scale_desc)
        if cache.dtype == ax.uint8:
            dot = ax.dsl.matmul(
                query,
                keys.view(datatype.mxfp4_x2),
                w_scale=scale.view(ax.mxe8m0),
                transposed=True,
                output_dtype=ax.fp32,
            )
        else:
            dot = linear(query, keys, scale, "index_score", output_dtype=ax.fp32)
        ax.dsl.sum(
            ax.dsl.maximum(dot, scalar(0)) * head_weight.reshape(-1, 1),
            dim=0,
            keepdim=True,
            output_dtype=ax.bf16,
            r=score[:, part],
        )
    return ax.dsl.where(valid.reshape(1, tile), score, scalar(-3e38, ax.bf16)).reshape(1, tile)


def _select_positions_batched(
    q,
    weights,
    base_offset,
    cap_per_seq: int,
    index,
    ks,
    length,
    blocks,
    selected,
    mode: str,
    global_max_len=None,
    index_start_addr=None,
    index_scale_start_addr=None,
):
    """Per-query sparse indexer strictly isolated to [base_offset .. base_offset + cap_per_seq)."""
    k = selected.shape[-1]
    bk = blocks.shape[-1] if (mode == "publish" and blocks is not None) else 0
    rank_blocks = bool(bk and cap_per_seq > 8 * bk)
    if bk and not rank_blocks:
        prefix_ids(index_quotient(length + scalar(7, ax.int32), 8), blocks)
    if mode != "reindex" and cap_per_seq <= k and not rank_blocks:
        prefix_ids(length, selected)
        return

    capacity = cap_per_seq
    if mode == "reindex" and blocks is not None:
        capacity = min(capacity, blocks.shape[-1] * 8)
    tile = BYTE_INDEX_TILE if index.dtype == ax.uint8 else INDEX_TILE
    tile = min(tile, 1 << max(3, (capacity - 1).bit_length()))

    if mode in ("full", "publish", "reindex") and capacity <= tile and not rank_blocks:
        # At ctx=4096 (cap=4096 or 8192 <= BYTE_INDEX_TILE=8192), single tile scores all visible keys
        # with zero dynamic range loop and 100% exact Top-K equivalence to select_positions!
        ids = ax.dsl.from_numpy(np.arange(capacity, dtype=np.int32))
        idx_d = _make_row_desc(index, index_start_addr)
        idx_sc_d = _make_row_desc(ks, index_scale_start_addr)
        scores = _score_tile_batched(q, weights, base_offset, index, ks, ids, valid_ids(ids, length), index_desc=idx_d, index_scale_desc=idx_sc_d)
        _, order = ax.dsl.topk(scores, k=k)
        out_ids = ax.dsl.where(valid_ids(order, length), order, scalar(-1, ax.int32))
        _ordered_ids(out_ids, selected)
        return

    # Exact dynamic multi-tile indexer for cap > 8192 (16K..256K; scans only active tiles!)
    one, zero = scalar(1, ax.int32), scalar(0, ax.int32)
    tile_len_ref = global_max_len if global_max_len is not None else length
    if mode == "reindex" and blocks is not None:
        max_blks = scalar((capacity + 7) // 8, ax.int32)
        blocks_to_scan = ax.dsl.minimum(max_blks, index_quotient(length + scalar(7, ax.int32), 8))
        count = blocks_to_scan * scalar(8, ax.int32)
        ref_blks = ax.dsl.minimum(max_blks, index_quotient(tile_len_ref + scalar(7, ax.int32), 8))
        ref_count = ref_blks * scalar(8, ax.int32)
    else:
        count = length
        ref_count = tile_len_ref
    tiles = ax.dsl.maximum(one, index_quotient(ref_count + scalar(tile - 1, ax.int32), tile))
    positions = ax.dsl.from_numpy(np.arange(tile, dtype=np.int32))
    inputs = (q, weights, base_offset, index, ks, length, positions)
    if mode == "reindex":
        inputs += (value(blocks).reshape(-1), count)
    widths = (k, bk) if rank_blocks else (k,)
    initial = tuple(
        t
        for width in widths
        for t in (
            ax.dsl.full((1, width), ax.bf16, fill_value=-3e38),
            ax.dsl.full((1, width), ax.int32, fill_value=-1),
        )
    )

    def tile_body(it, *state):
        query, head_weight, base_off, cache, scales, live_len, offsets = state[:7]
        start = it * scalar(tile, ax.int32)
        ids_t = offsets + start
        base = ids_t[:1]
        if mode == "reindex":
            block_table, n_lim = state[7:9]
            ordinals = index_quotient(base, 8) + ax.dsl.from_numpy(np.arange(tile // 8, dtype=np.int32))
            safe = ax.dsl.minimum(ordinals, scalar(block_table.shape[-1] - 1, ax.int32))
            group = ax.dsl.index_select(block_table, safe, dim=0)
            lanes_8 = ax.dsl.from_numpy(np.arange(8, dtype=np.int32)).reshape(1, 8)
            logical = (group.reshape(-1, 1) * scalar(8, ax.int32) + lanes_8).reshape(tile)
            valid = ax.dsl.mul(valid_ids(ids_t, n_lim), valid_ids(logical, live_len), output_dtype=ax.uint8)
            ids_t = logical
        else:
            valid = valid_ids(ids_t, live_len)
        idx_d = _make_row_desc(cache, index_start_addr)
        idx_sc_d = _make_row_desc(scales, index_scale_start_addr)
        score = _score_tile_batched(query, head_weight, base_off, cache, scales, ids_t, valid, index_desc=idx_d, index_scale_desc=idx_sc_d)
        ids_m = ax.dsl.where(valid, ids_t, scalar(-1, ax.int32)).reshape(1, tile)
        old = state[len(inputs) :]
        result = _merge_scores(
            *old[:2],
            score,
            ids_m,
            partition=(k == 512 and tile >= 4096),
        )
        if rank_blocks:
            ordinal = index_quotient(base, 8) + ax.dsl.from_numpy(np.arange(tile // 8, dtype=np.int32))
            newest = index_quotient(live_len - scalar(1, ax.int32), 8)
            live = valid_ids(ordinal, newest + scalar(1, ax.int32))
            last = ax.dsl.mul(
                live, ax.dsl.clip(ordinal - newest + scalar(1, ax.int32), min=0, max=1), output_dtype=ax.uint8
            )
            bs = ax.dsl.where(last, scalar(3e38, ax.bf16), ax.dsl.max(score.reshape(-1, 8), dim=-1))
            bi = ax.dsl.where(live, ordinal, scalar(-1, ax.int32))
            result += _merge_scores(*old[2:], bs.reshape(1, -1), bi.reshape(1, -1))
        return (*state[: len(inputs)], *result)

    res = ax.dsl.range(scalar(0, ax.int32), zero, tiles, one, tile_body, *inputs, *initial)[len(inputs) :]
    for group_idx in range(len(widths)):
        _ordered_ids(res[2 * group_idx + 1], blocks if group_idx else selected)


def _append_source_batched(
    x,
    pair_a_idx,
    pair_b_idx,
    main_write_dest,
    ccos,
    csin,
    wc,
    sc,
    wg,
    sg,
    nc,
    wk,
    sk,
    nk,
    main,
    ms,
    index,
    ks,
    ratio: int,
    *,
    carry_pool=None,
    verify_carry=None,
    shard_projection: bool = True,
):
    """Multi-sequence compressed KV writer using explicit per-pair indices & isolated write destinations."""
    rows, width = x.shape[0], wc.shape[0]
    dtype = ax.fp32 if ratio == 2 else ax.bf16
    core = ax.program_id(0)
    if shard_projection or core == 0:
        cols = token_slice(core, 4, width) if shard_projection else slice(0, width)
        shape = (rows, width)
        memory = ax.MemoryType.SHARED_OCM if shard_projection else ax.MemoryType.OCM
        new = ax.dsl.create_tensor(shape, dtype, memory)
        linear(
            x,
            wc[cols],
            sc[cols],
            "source",
            output_dtype=dtype,
            accumulation_dtype=ax.fp32,
            oc_tile_size=256,
            **hidden_projection_tiles(x.shape[-1]),
            r=new[:, cols],
        )
        if ratio == 2:
            gate = ax.dsl.create_tensor(shape, ax.fp32, memory)
            linear(
                x,
                wg[cols],
                sg[cols],
                "compress_gate",
                output_dtype=ax.fp32,
                oc_tile_size=256,
                **hidden_projection_tiles(x.shape[-1]),
                r=gate[:, cols],
            )
            if shard_projection:
                publish(gate)
        if shard_projection:
            publish(new)

    if core == 0:
        if ratio == 2:
            idx_a = value(pair_a_idx)
            idx_b = value(pair_b_idx)
            if carry_pool is not None:
                cp = value(carry_pool)
                all_val = ax.dsl.concat(cp[:, 0:1, :].reshape(cp.shape[0], width), new, dim=0)
                all_gate = ax.dsl.concat(cp[:, 1:2, :].reshape(cp.shape[0], width), gate, dim=0)
                pair_a = ax.dsl.index_select(all_val, idx_a, dim=0)
                pair_b = ax.dsl.index_select(all_val, idx_b, dim=0)
                gate_a = ax.dsl.index_select(all_gate, idx_a, dim=0)
                gate_b = ax.dsl.index_select(all_gate, idx_b, dim=0)
            else:
                pair_a = ax.dsl.index_select(new, idx_a, dim=0)
                pair_b = ax.dsl.index_select(new, idx_b, dim=0)
                gate_a = ax.dsl.index_select(gate, idx_a, dim=0)
                gate_b = ax.dsl.index_select(gate, idx_b, dim=0)
            gates = ax.dsl.concat(gate_a.reshape(-1, 1, width), gate_b.reshape(-1, 1, width), dim=1)
            values = ax.dsl.concat(pair_a.reshape(-1, 1, width), pair_b.reshape(-1, 1, width), dim=1)
            latent = ax.dsl.sum(values * ax.dsl.softmax(gates, dim=1), dim=1, output_dtype=ax.bf16)
            if verify_carry is not None:
                ax.dsl.store(new.reshape(rows, 1, width), r=verify_carry[:, :1])
                ax.dsl.store(gate.reshape(rows, 1, width), r=verify_carry[:, 1:2])
        else:
            latent = new
        latent = rmsnorm(latent, value(nc), eps=1e-20)
        key = rmsnorm(
            linear(
                latent,
                wk,
                sk,
                "index_key",
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                ic_tile_size=512,
                oc_tile_size=256,
            ),
            value(nk),
            eps=1e-20,
        )
        cos_v, sin_v = value(ccos), value(csin)
        rotate(key, cos_v, sin_v, r=key)
        rotate(latent, cos_v, sin_v, r=latent)
        kp, kf = quantize_index_mxfp4(key)
        mp, mf = quantize_main_nvfp4(latent)
        dest = value(main_write_dest)
        for data, cache in ((kp, index), (kf, ks), (mp, main), (mf, ms)):
            ax.dsl.select_scatter(data, dest, dim=0, r=cache)
    publish(main, ms, index, ks)


def _update_window_batched(raw, norm, cosine, sine, swa_write_dest, owner, swa, swa_scale):
    """Write every row's rotated SWA KV strictly to its own sequence's ring slot (pad -> trash slot 2048)."""
    if owner.start < owner.stop:
        kv = rmsnorm(raw[owner], value(norm), eps=1e-20)
        rotate(kv, cosine, sine, r=kv)
        payload, scale = quantize_swa_mxfp8(kv)
        dest = value(swa_write_dest[owner])
        ax.dsl.select_scatter(payload, dest, dim=0, r=swa)
        ax.dsl.select_scatter(scale, dest, dim=0, r=swa_scale)
    publish(swa, swa_scale)


def _attend_window_rows_batched(
    q,
    pos,
    swa_base_owner,
    main_base_owner,
    sink,
    out,
    swa,
    swa_scale,
    picks,
    lengths,
    main,
    main_scale,
    swa_desc=None,
    swa_scale_desc=None,
    main_desc=None,
    main_scale_desc=None,
):
    """Per-row strictly sequence-isolated native sparse attention over SWA-128 + K compressed main slots."""
    loc_rows = q.shape[0]
    k = picks.shape[-1] if picks is not None else 0
    swa_offsets = ax.dsl.from_numpy(np.arange(-127, 1, dtype=np.int32))
    sink_bf16 = ax.dsl.cast(sink, dtype=ax.bf16) if sink.dtype != ax.bf16 else sink

    for r in range(loc_rows):
        p_r = pos[r : r + 1]
        sb_r = swa_base_owner[r : r + 1]
        hist_pos = p_r + swa_offsets
        valid_swa = window_mask(hist_pos).reshape(1, 128)
        ring = ax.dsl.add(
            sb_r,
            ring_slots(ax.dsl.maximum(hist_pos, scalar(0, ax.int32)), SWA_RING_CAP),
            output_dtype=ax.int32,
        )
        sw_fp8 = _gather_rows(swa, ring, swa_desc)
        sw_sc = _gather_rows(swa_scale, ring, swa_scale_desc)
        if not k:
            native_sparse_attention_row(
                q[r : r + 1], None, sw_fp8, sw_sc, None, None, valid_swa, sink_bf16, out_r=out[r : r + 1]
            )
        else:
            ids = picks[r : r + 1].reshape(-1)
            safe_mask = valid_ids(ids, lengths[r : r + 1])
            mb_r = main_base_owner[r : r + 1]
            phys = ax.dsl.add(ax.dsl.mul(ids, safe_mask, output_dtype=ax.int32), mb_r, output_dtype=ax.int32)
            m_pay = _gather_rows(main, phys, main_desc)
            m_sc = _gather_rows(main_scale, phys, main_scale_desc)
            valid_all = ax.dsl.concat(valid_swa, safe_mask.reshape(1, k), dim=1)
            native_sparse_attention_row(
                q[r : r + 1], None, sw_fp8, sw_sc, m_pay, m_sc, valid_all, sink_bf16, out_r=out[r : r + 1]
            )


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def attention_batched_opt(
    residual,
    incoming_pre,
    positions,
    cos,
    sin,
    swa_base,
    swa_write_dest,
    main_base,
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
    swa,
    swa_scale,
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
    cap_per_seq=4096,
    valid_lengths=None,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
    carry_pool=None,
    verify_carry=None,
    opt_prefetch_proj=True,
    opt_proj_slab=256,
    swa_start_addr=None,
    swa_scale_start_addr=None,
    main_start_addr=None,
    main_scale_start_addr=None,
    index_start_addr=None,
    index_scale_start_addr=None,
):
    """4-core Multi-Sequence Batched Attention (T=8/16/32, up to 8 isolated concurrent sequences)."""
    rows, _, hidden = residual.shape
    heads, dim = sink.shape[0], wkv.shape[0]
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    start, end = owner.start, owner.stop
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    is_native = hc_scale is None
    w2_auto = ((not is_native) and rows >= 16) or (is_native and mode in ("swa", "reuse"))
    if w2_auto:
        mhc_ksplit_begin(
            residual, incoming_pre, hc, hc_scale, base, gain, norm,
            layer_input, next_pre, post, comb, previous=previous, store_post_comb=True,
        )
    else:
        begin_branch(
            residual, incoming_pre, hc, hc_scale, base, gain, norm,
            layer_input, next_pre, post, comb, previous=previous,
        )
        publish(layer_input)

    computes_index = mode in ("full", "publish", "reindex")
    if mode in ("full", "publish"):
        _append_source_batched(
            layer_input,
            pair_a_idx,
            pair_b_idx,
            main_write_dest,
            ccos,
            csin,
            wc,
            sc,
            wg,
            sg,
            nc,
            wk,
            sk,
            nk,
            main,
            main_scale,
            index,
            index_scale,
            ratio,
            carry_pool=carry_pool,
            verify_carry=verify_carry,
            shard_projection=True,
        )

    pos = cosine = sine = None
    if start < end:
        pos = value(positions[owner])
        cosine = value(cos[owner])
        sine = value(sin[owner])

    raw_window = ax.dsl.create_tensor((rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj = (
        (lambda *a, **k: _distributed_projection_pipelined(*a, slab=opt_proj_slab, **k))
        if opt_prefetch_proj
        else distributed_projection
    )
    _proj(layer_input, wkv, skv, raw_window, "swa_kv")
    publish(raw_window)
    _update_window_batched(raw_window, nkv, cosine, sine, swa_write_dest, owner, swa, swa_scale)

    raw_latent = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(layer_input, wqa, sqa, raw_latent, "q_latent")
    publish(raw_latent)
    normalized_q = rmsnorm(raw_latent, value(nq), eps=1e-20)

    if computes_index:
        index_query = ax.dsl.create_tensor((rows, wi.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
        _proj(normalized_q, wi, si, index_query, "index_q")
        publish(index_query)

    lengths = None
    if start < end and mode != "swa":
        causal = index_quotient(pos + scalar(1, ax.int32), ratio)
        lengths = causal if valid_lengths is None else ax.dsl.minimum(value(valid_lengths[owner]), causal)

    k_sel_pre = selected.shape[-1] if computes_index else 0
    bk_sel_pre = blocks.shape[-1] if (computes_index and mode == "publish" and blocks is not None) else 0
    rank_blk_pre = bool(bk_sel_pre and int(cap_per_seq) > 8 * bk_sel_pre)
    tile_pre = BYTE_INDEX_TILE if (computes_index and index.dtype == ax.uint8) else INDEX_TILE
    tile_pre = min(tile_pre, 1 << max(3, (int(cap_per_seq) - 1).bit_length())) if computes_index else 0
    fits_direct = mode != "reindex" and int(cap_per_seq) <= k_sel_pre and not rank_blk_pre
    fits_single_tile = mode in ("full", "publish", "reindex") and int(cap_per_seq) <= tile_pre and not rank_blk_pre
    uses_range_pre = computes_index and (not fits_direct) and (not fits_single_tile)
    use_coop_verify = (
        computes_index
        and rows <= 8
        and mode in ("full", "publish")
        and uses_range_pre
    )

    picks = None
    if use_coop_verify:
        ih = wh.shape[0]
        idim = index_query.shape[-1] // ih
        iq_sh = ax.dsl.create_tensor((rows, ih, idim), index_query.dtype, ax.MemoryType.SHARED_OCM)
        iw_sh = ax.dsl.create_tensor((rows, ih), ax.fp32, ax.MemoryType.SHARED_OCM)
        if start < end:
            loc_n = end - start
            q_loc = ax.dsl.create_tensor(index_query[owner].shape, index_query.dtype)
            ax.dsl.move(index_query[owner], r=q_loc)
            q_loc_3d = q_loc.reshape(loc_n, ih, idim)
            q_rot = rounded_index_query(rotate(q_loc_3d, cosine, sine, r=q_loc_3d))
            ax.dsl.move(q_rot, r=iq_sh[owner])
            iw_loc = linear(
                layer_input[owner], wh, sh, "head_weight",
                output_dtype=ax.fp32, oc_tile_size=256,
                **hidden_projection_tiles(layer_input.shape[-1]),
            ) * scalar((idim * ih) ** -0.5)
            ax.dsl.move(iw_loc, r=iw_sh[owner])
        publish(iq_sh, iw_sh)
        all_causal = index_quotient(value(positions) + scalar(1, ax.int32), ratio)
        all_lens = all_causal if valid_lengths is None else ax.dsl.minimum(value(valid_lengths), all_causal)
        global_max_len = ax.dsl.max(all_lens, dim=0, keepdim=True)
        base0 = value(main_base[:1])
        picks = select_positions_coop_verify(
            iq_sh, iw_sh, base0, all_lens, global_max_len, int(cap_per_seq),
            index, index_scale, blocks, selected, mode, owner,
            index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
        )
    elif computes_index and start < end:
        loc_n = end - start
        ih = wh.shape[0]
        queries_loc = ax.dsl.create_tensor(index_query[owner].shape, index_query.dtype)
        ax.dsl.move(index_query[owner], r=queries_loc)
        queries = queries_loc.reshape(loc_n, ih, -1)
        iq = rounded_index_query(rotate(queries, cosine, sine, r=queries))
        iw = linear(
            layer_input[owner], wh, sh, "head_weight",
            output_dtype=ax.fp32, oc_tile_size=256,
            **hidden_projection_tiles(layer_input.shape[-1]),
        ) * scalar((iq.shape[-1] * ih) ** -0.5)
        mb_loc = value(main_base[owner])
        k_sel_chk = selected.shape[-1]
        bk_sel_chk = blocks.shape[-1] if (mode == "publish" and blocks is not None) else 0
        rank_blk_chk = bool(bk_sel_chk and int(cap_per_seq) > 8 * bk_sel_chk)
        cap_eff_chk = min(int(cap_per_seq), blocks.shape[-1] * 8) if (mode == "reindex" and blocks is not None) else int(cap_per_seq)
        tile_eff_chk = BYTE_INDEX_TILE if index.dtype == ax.uint8 else INDEX_TILE
        tile_eff_chk = min(tile_eff_chk, 1 << max(3, (cap_eff_chk - 1).bit_length()))
        uses_range_chk = not (mode != "reindex" and int(cap_per_seq) <= k_sel_chk and not rank_blk_chk) and not (
            mode in ("full", "publish", "reindex") and cap_eff_chk <= tile_eff_chk and not rank_blk_chk
        )
        # 4-core lockstep max length across all rows so dynamic tile loop never diverges across cores.
        all_causal = index_quotient(value(positions) + scalar(1, ax.int32), ratio)
        all_lens = all_causal if valid_lengths is None else ax.dsl.minimum(value(valid_lengths), all_causal)
        global_max_len = ax.dsl.max(all_lens, dim=0, keepdim=True)
        use_compact_loop = loc_n >= 8 and uses_range_chk and (rows % 4 == 0)
        if use_compact_loop:
            # Compact 1-body range loop for T=64 ctx>=16K: avoids 16x unrolled dynamic-range bloat (5.5 MB -> <0.9 MB)
            # and guarantees identical 4-core lockstep EUChunk structure across CORE0..CORE3.
            one_i = scalar(1, ax.int32)
            zero_i = scalar(0, ax.int32)
            idx_carry = ax.dsl.full((1,), ax.int32, fill_value=0)
            is_pub = mode == "publish" and blocks is not None
            is_reidx = mode == "reindex" and blocks is not None

            def lane_body(li, dummy):
                li_1 = li.reshape(1)
                g1 = ax.dsl.add(li_1, scalar(start, ax.int32), output_dtype=ax.int32)
                iq1 = ax.dsl.index_select(iq, li_1, dim=0).reshape(*iq.shape[1:])
                iw1 = ax.dsl.index_select(iw, li_1, dim=0)
                mb1 = ax.dsl.index_select(mb_loc, li_1, dim=0)
                ln1 = ax.dsl.index_select(lengths, li_1, dim=0)
                pk1 = ax.dsl.create_tensor((1, selected.shape[-1]), ax.int32)
                if is_pub:
                    bk1 = ax.dsl.create_tensor((1, blocks.shape[-1]), ax.int32)
                    _select_positions_batched(
                        iq1, iw1, mb1, int(cap_per_seq), index, index_scale, ln1, bk1, pk1, mode,
                        global_max_len=global_max_len, index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
                    )
                    ax.dsl.select_scatter(bk1, g1, dim=0, r=blocks)
                elif is_reidx:
                    bk_in = ax.dsl.index_select(blocks, g1, dim=0)
                    _select_positions_batched(
                        iq1, iw1, mb1, int(cap_per_seq), index, index_scale, ln1, bk_in, pk1, mode,
                        global_max_len=global_max_len, index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
                    )
                else:
                    _select_positions_batched(
                        iq1, iw1, mb1, int(cap_per_seq), index, index_scale, ln1, None, pk1, mode,
                        global_max_len=global_max_len, index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
                    )
                ax.dsl.select_scatter(pk1, g1, dim=0, r=selected)
                pz = ax.dsl.mul(pk1[0:1, 0:1].reshape(1), scalar(0, ax.int32), output_dtype=ax.int32)
                return (ax.dsl.add(dummy, pz, output_dtype=ax.int32),)

            (idx_done,) = ax.dsl.range(scalar(0, ax.int32), scalar(0, ax.int32), scalar(loc_n, ax.int32), one_i, lane_body, idx_carry)
            last_g = ax.dsl.add(scalar(end - 1, ax.int32).reshape(1), idx_done, output_dtype=ax.int32)
            last_p = ax.dsl.index_select(selected, last_g, dim=0)
            ax.dsl.store(last_p, r=selected[end - 1 : end])
            if is_pub:
                last_b = ax.dsl.index_select(blocks, last_g, dim=0)
                ax.dsl.store(last_b, r=blocks[end - 1 : end])
                publish(selected, blocks)
            else:
                publish(selected)
            rb_z = ax.dsl.mul(last_p[0:1, 0:1].reshape(1), scalar(0, ax.int32), output_dtype=ax.int32)
            own_g = ax.dsl.add(ax.dsl.from_numpy(np.arange(start, end, dtype=np.int32)), rb_z, output_dtype=ax.int32)
            picks = ax.dsl.index_select(selected, own_g, dim=0)
        else:
            picks = ax.dsl.create_tensor((loc_n, selected.shape[-1]), ax.int32)
            for lane in range(loc_n):
                block_row = blocks[start + lane : start + lane + 1] if (mode in ("reindex", "publish") and blocks is not None) else None
                _select_positions_batched(
                    iq[lane : lane + 1].reshape(*iq.shape[1:]),
                    iw[lane : lane + 1],
                    mb_loc[lane : lane + 1],
                    int(cap_per_seq),
                    index,
                    index_scale,
                    lengths[lane : lane + 1],
                    block_row,
                    picks[lane : lane + 1],
                    mode,
                    global_max_len=global_max_len if uses_range_chk else None, index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
                )
            ax.dsl.store(picks, r=selected[owner])

    if computes_index and not use_coop_verify:
        max_loc_n = (rows + 3) // 4
        my_loc_n = max(0, end - start)
        if my_loc_n < max_loc_n:
            k_sel = selected.shape[-1]
            bk_sel = blocks.shape[-1] if (mode == "publish" and blocks is not None) else 0
            rank_blk = bool(bk_sel and int(cap_per_seq) > 8 * bk_sel)
            cap_eff = int(cap_per_seq)
            if mode == "reindex" and blocks is not None:
                cap_eff = min(cap_eff, blocks.shape[-1] * 8)
            tile_eff = BYTE_INDEX_TILE if index.dtype == ax.uint8 else INDEX_TILE
            tile_eff = min(tile_eff, 1 << max(3, (cap_eff - 1).bit_length()))
            uses_range = not (mode != "reindex" and int(cap_per_seq) <= k_sel and not rank_blk) and not (
                mode in ("full", "publish", "reindex") and cap_eff <= tile_eff and not rank_blk
            )
            if uses_range:
                zero_i = scalar(0, ax.int32)
                one_i = scalar(1, ax.int32)
                for _ in range(max_loc_n - my_loc_n):
                    dummy_s = ax.dsl.full((1,), ax.int32, fill_value=0)
                    ax.dsl.range(scalar(0, ax.int32), zero_i, zero_i, one_i, lambda _it, s: (s + scalar(0, ax.int32),), dummy_s)

    raw_query = ax.dsl.create_tensor((rows, wqb.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(normalized_q, wqb, sqb, raw_query, "q")
    publish(raw_query)

    raw_q_heads = raw_query.reshape(rows, heads, dim)
    context_heads = ax.dsl.create_tensor((rows, heads, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    main_scale_use = (
        maybe_preload_main_scale_shocm(main_scale, core)
        if (rows >= 32 and mode != "swa" and main_scale is not None and main_scale_start_addr is None)
        else main_scale
    )
    if start < end:
        # Compute in private LOCAL_OCM to avoid 4-core SHARED_OCM contention & round-2 WAR cycles.
        q = ax.dsl.mul(raw_q_heads[owner], scalar(dim**-0.5), output_dtype=ax.bf16)
        rotate(q, cosine, sine, r=q)
        head_sink = value(sink)
        if mode == "swa":
            picks_use = None
            lengths_use = None
            mb_use = None
        elif mode == "reuse":
            picks_use = value(selected[owner])
            lengths_use = lengths
            mb_use = value(main_base[owner])
        else:
            picks_use = picks
            lengths_use = lengths
            mb_use = value(main_base[owner])
        swa_desc_loc = _make_row_desc(swa, swa_start_addr)
        swa_sc_desc_loc = _make_row_desc(swa_scale, swa_scale_start_addr)
        main_desc_loc = _make_row_desc(main, main_start_addr) if mode != "swa" else None
        main_sc_desc_loc = _make_row_desc(main_scale_use, main_scale_start_addr) if mode != "swa" else None
        _attend_window_rows_batched(
            q,
            pos,
            value(swa_base[owner]),
            mb_use,
            head_sink,
            q,
            swa,
            swa_scale,
            picks_use,
            lengths_use,
            main,
            main_scale_use,
            swa_desc=swa_desc_loc,
            swa_scale_desc=swa_sc_desc_loc,
            main_desc=main_desc_loc,
            main_scale_desc=main_sc_desc_loc,
        )
        rotate(q, cosine, sine, inverse=True, r=q)
        ax.dsl.move(q, r=context_heads[owner])

    publish(context_heads)
    if opt_prefetch_proj:
        _project_context_pipelined(context_heads, woa, soa, wob, sob, partial, False, None, slab=opt_proj_slab)
    else:
        project_context(context_heads, woa, soa, wob, sob, partial, False, None)
    return partial, next_pre, post, comb, residual_out
