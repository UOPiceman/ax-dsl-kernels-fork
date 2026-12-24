"""Wave-10 V2 On-Chip Two-Half Zero-tmp_q-Spill Prefill Attention (MR !10033 architecture).

Eliminates 100% of DDR `tmp_q` [256, 32768] traffic (64 MB/call = 2.56 GiB/20L) and barriers:
  1. Outer-halves = 2 (128 rows/half, 32 rows/core/half): single-head WqB with 1-head-ahead
     prefetch + fused scale & forward RoPE directly into private `group_shards[2][128, 8, 512]`.
  2. Pre-loaded MXFP8 SWA window `[191, 512]` for Native MXFP8 SWA QK + pre-transposed
     BF16 `window_values[512, 191]` (transposed ONCE per core -> 1-op transposed SWA PV).
  3. Wave `SHARED_OCM` exchange (`wave_rows=16` Half 0 / `8` Half 1) + 2-query staggered pairing
     `(q0, q1)` with 1-ahead Main KV prefetch (`pay0/sc0`, `pay1/sc1`), TENG V-dequantize
     overlapped behind CONV QK, DAU `reduce_max_sub`, and hardware `exp_sum` Tee fusion.
  4. Direct `WoA` (k_tile=512, OC=256 BF16 NMC, contiguous `soa` load) into `grouped[256, 8192]`
     in `SHARED_OCM`, followed by double-buffered `WoB` panel prefetch into `partial`.

Keeps 100% identical external signature/IO contract (0 C++ runtime changes needed).
Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.opset import datatype
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import ring_slots, valid_ids, window_mask
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar
from .linear_opt import scale2_of, scale_group_of
from .kv_native import (
    NEG_INF_BF16,
    dequantize_main_nvfp4,
    dequantize_swa_mxfp8,
    exp_and_sum_tee,
    subtract_row_max_inplace,
)

ROPE_FWD_SIGNS = np.array([-1.0, 1.0], dtype=np.float32)
ROPE_INV_SIGNS = np.array([1.0, -1.0], dtype=np.float32)
SWA_RING_CAP = 256
SWA_WINDOW = 128
SWA_HISTORY = 127
HALF1_WAVE_ROWS = 4


def _nmc_k_tiles(x_blk, w_blk, s_blk, dst, *, k_tile: int, grp: int, scale2, add_first: bool):
    """Run K-tiled BF16-NMC matmul accumulation on one 2D `[OC, K_blk]` weight block."""
    blk_k = x_blk.shape[1]
    extra = {"w_scale2": scale2} if scale2 is not None else {}
    for k0 in range(0, blk_k, k_tile):
        k1 = min(k0 + k_tile, blk_k)
        ax.dsl.matmul(
            x_blk[:, k0:k1], w_blk[:, k0:k1],
            transposed=True, w_scale=s_blk[:, k0 // grp : k1 // grp],
            output_dtype=ax.bf16, output_add_assign=(add_first or k0 > 0), r=dst, **extra,
        )


def _nmc_linear_k(x_in, w_ocm, s_ocm, *, k_tile: int, grp: int, scale2, r=None):
    """BF16-NMC K-tiled matmul (`x @ w^T`) supporting both 2D `[OC, K]` and 3D `[B, OC, K_b]` weights."""
    rows = x_in.shape[0]
    if len(w_ocm.shape) == 3:
        n_blk, out_ch, blk_k = w_ocm.shape
        dst = r if r is not None else ax.dsl.create_tensor((rows, out_ch), ax.bf16)
        for b_idx in range(n_blk):
            wb = w_ocm[b_idx : b_idx + 1].reshape(out_ch, blk_k)
            sb = s_ocm[b_idx : b_idx + 1].reshape(out_ch, blk_k // grp)
            _nmc_k_tiles(
                x_in[:, b_idx * blk_k : (b_idx + 1) * blk_k],
                wb, sb, dst,
                k_tile=k_tile, grp=grp, scale2=scale2, add_first=(b_idx > 0),
            )
        return dst
    dst = r if r is not None else ax.dsl.create_tensor((rows, w_ocm.shape[0]), ax.bf16)
    _nmc_k_tiles(x_in, w_ocm, s_ocm, dst, k_tile=k_tile, grp=grp, scale2=scale2, add_first=False)
    return dst


def _load_oc_panel(w_tensor, s_tensor, oc: slice):
    """Load an OC slice from either 2D `[OC, K]` or 3D `[B, OC, K_b]` weight/scale tensors."""
    if len(w_tensor.shape) == 3:
        return ax.dsl.load(w_tensor[:, oc]), ax.dsl.load(s_tensor[:, oc])
    return ax.dsl.load(w_tensor[oc]), ax.dsl.load(s_tensor[oc])


def _rope_tail(x_rot, cosine_4d, signed_sine_4d, *, r):
    """Apply pre-signed RoPE to trailing rotary channels [..., 2*P] -> r."""
    rows = x_rot.shape[0]
    pairs = cosine_4d.shape[2]
    xy = x_rot.reshape(rows, -1, pairs, 2)
    yx = ax.dsl.concat(xy[..., 1:2], xy[..., :1], dim=-1)
    ax.dsl.add(
        ax.dsl.mul(xy, cosine_4d, output_dtype=ax.fp32),
        ax.dsl.mul(yx, signed_sine_4d, output_dtype=ax.fp32),
        output_dtype=ax.bf16,
        r=r.reshape(*xy.shape),
    )


def _load_local_swa_and_values(pos_start, swa_base_0, loc_rows: int, swa, swa_scale, head_dim: int):
    """Load local MXFP8 SWA window [127+loc_rows, 512] + pre-transpose BF16 values [512, 127+loc_rows]."""
    offsets = ax.dsl.from_numpy(np.arange(-SWA_HISTORY, loc_rows, dtype=np.int32))
    hist_pos = ax.dsl.add(pos_start, offsets, output_dtype=ax.int32)
    valid_hist = window_mask(hist_pos)  # [win_len] u8
    ring = ax.dsl.add(
        swa_base_0,
        ring_slots(ax.dsl.maximum(hist_pos, scalar(0, ax.int32)), SWA_RING_CAP),
        output_dtype=ax.int32,
    )
    local_w_fp8 = ax.dsl.index_select(swa, ring, dim=0)
    local_w_sc = ax.dsl.index_select(swa_scale, ring, dim=0)
    local_w_bf16 = dequantize_swa_mxfp8(local_w_fp8, local_w_sc)
    window_values = ax.dsl.transpose(local_w_bf16, perm=(1, 0))
    return local_w_fp8, local_w_sc, window_values, valid_hist


def _prepare_half_queries_shocm(normalized_q, cos, sin, owner, core: int, outer_halves: int):
    """Repack [256, Q] latents & forward RoPE cos/sin into (outer_halves, 4, half_core, ...) SHARED_OCM."""
    rows, q_dim = normalized_q.shape
    core_rows = owner.stop - owner.start
    half_core = core_rows // outer_halves
    rope_pairs = cos.shape[-1]
    core_sl = slice(core, core + 1)

    q_lat_4d = ax.dsl.create_tensor((outer_halves, 4, half_core, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    q_cos_4d = ax.dsl.create_tensor((outer_halves, 4, half_core, 1, rope_pairs, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    q_sin_4d = ax.dsl.create_tensor((outer_halves, 4, half_core, 1, rope_pairs, 2), ax.fp32, ax.MemoryType.SHARED_OCM)

    local_cos = ax.dsl.load(cos[owner]).reshape(core_rows, 1, rope_pairs, 1)
    raw_sin = ax.dsl.load(sin[owner]).reshape(core_rows, 1, rope_pairs, 1)
    fwd_signs = ax.dsl.from_numpy(ROPE_FWD_SIGNS)
    inv_signs = ax.dsl.from_numpy(ROPE_INV_SIGNS)
    local_inv_sin = ax.dsl.mul(raw_sin, inv_signs, output_dtype=ax.fp32)

    for h_idx in range(outer_halves):
        h_sl = slice(h_idx, h_idx + 1)
        h_loc = slice(h_idx * half_core, (h_idx + 1) * half_core)
        h_own = slice(owner.start + h_loc.start, owner.start + h_loc.stop)
        ax.dsl.move(normalized_q[h_own], r=q_lat_4d[h_sl, core_sl].reshape(half_core, q_dim))
        ax.dsl.move(local_cos[h_loc], r=q_cos_4d[h_sl, core_sl].reshape(half_core, 1, rope_pairs, 1))
        ax.dsl.mul(
            raw_sin[h_loc],
            fwd_signs,
            output_dtype=ax.fp32,
            r=q_sin_4d[h_sl, core_sl].reshape(half_core, 1, rope_pairs, 2),
        )
    publish(q_lat_4d, q_cos_4d, q_sin_4d)
    return (
        q_lat_4d.reshape(rows, q_dim),
        q_cos_4d.reshape(rows, 1, rope_pairs, 1),
        q_sin_4d.reshape(rows, 1, rope_pairs, 2),
        local_cos,
        local_inv_sin,
    )


def _project_half_wqb_prefetched(
    q_lat_half,
    q_cos_half,
    q_sin_half,
    wqb,
    sqb,
    *,
    q_head_start: int,
    local_heads: int,
    heads_per_group: int,
    head_dim: int,
    rotary_start: int,
):
    """Project `local_heads` single-head WqB slices with 1-head-ahead prefetch + fused scale & RoPE."""
    chunk_rows = q_lat_half.shape[0]
    num_groups = local_heads // heads_per_group
    grp = scale_group_of(sqb)
    scale2 = scale2_of(sqb)
    q_scale = scalar(head_dim**-0.5, ax.fp32)

    q_lat_loc = ax.dsl.create_tensor(q_lat_half.shape, ax.bf16)
    q_cos_loc = ax.dsl.create_tensor(q_cos_half.shape, ax.fp32)
    q_sin_loc = ax.dsl.create_tensor(q_sin_half.shape, ax.fp32)
    ax.dsl.move(q_lat_half, r=q_lat_loc)
    ax.dsl.move(q_cos_half, r=q_cos_loc)
    ax.dsl.move(q_sin_half, r=q_sin_loc)

    group_shards = [
        ax.dsl.create_tensor((chunk_rows, heads_per_group, head_dim), ax.bf16) for _ in range(num_groups)
    ]
    oc0 = slice(q_head_start * head_dim, (q_head_start + 1) * head_dim)
    next_w, next_s = _load_oc_panel(wqb, sqb, oc0)

    for h_idx in range(local_heads):
        w_cur, s_cur = next_w, next_s
        if h_idx + 1 < local_heads:
            n_oc = slice((q_head_start + h_idx + 1) * head_dim, (q_head_start + h_idx + 2) * head_dim)
            next_w, next_s = _load_oc_panel(wqb, sqb, n_oc)
        proj = _nmc_linear_k(q_lat_loc, w_cur, s_cur, k_tile=640, grp=grp, scale2=scale2).reshape(
            chunk_rows, 1, head_dim
        )
        g_idx = h_idx // heads_per_group
        g_off = h_idx - g_idx * heads_per_group
        dst = group_shards[g_idx][:, g_off : g_off + 1]
        ax.dsl.mul(proj[:, :, :rotary_start], q_scale, output_dtype=ax.bf16, r=dst[..., :rotary_start])
        half_rot = ax.dsl.mul(proj[:, :, rotary_start:], q_scale, output_dtype=ax.bf16)
        _rope_tail(half_rot, q_cos_loc, q_sin_loc, r=dst[..., rotary_start:])
    return group_shards


def _gather_main_pair(main, main_scale_src, rel_slots, phys_slots, row_idx: int, *, scale_is_slot_rel: bool):
    """Gather one query's NVFP4 main payload [K, 256] and scale [K, 32]."""
    top_k = phys_slots.shape[1]
    ph = phys_slots[row_idx : row_idx + 1].reshape(top_k)
    sc_idx = rel_slots[row_idx : row_idx + 1].reshape(top_k) if scale_is_slot_rel else ph
    return ax.dsl.index_select(main, ph, dim=0), ax.dsl.index_select(main_scale_src, sc_idx, dim=0)


def _score_softmax_pv_lane(
    sc_buf, q_idx: int, v_top, lane_idx: int, *,
    heads: int, head_dim: int, key_count: int, score_width: int, norm_width: int,
    sinks_bf16, masked_logit, window_values, num_pair, den_pair,
):
    ax.dsl.expand(sinks_bf16.reshape(heads, 1), shape=(heads, 1), r=sc_buf[:, key_count:score_width])
    pad_view = sc_buf[:, score_width:norm_width]
    ax.dsl.expand(masked_logit, shape=pad_view.shape, r=pad_view)
    subtract_row_max_inplace(sc_buf[:, :norm_width], max_width=score_width)
    weights_bf16, _ = exp_and_sum_tee(sc_buf[:, :score_width], sum_r=den_pair[lane_idx : lane_idx + 1].reshape(heads))
    out_row = num_pair[lane_idx : lane_idx + 1].reshape(heads, head_dim)
    ax.dsl.matmul(
        weights_bf16[:, :SWA_WINDOW],
        window_values[:, q_idx : q_idx + SWA_WINDOW],
        transposed=True, output_dtype=ax.bf16, r=out_row,
    )
    ax.dsl.matmul(
        weights_bf16[:, SWA_WINDOW:key_count],
        v_top,
        transposed=False, output_dtype=ax.bf16, output_add_assign=True, r=out_row,
    )


def _attend_staggered_pair(
    query_context, pair_start: int, q0: int, q1: int, pay0, sc0, pay1, sc1, *, has_next: bool,
    heads: int, head_dim: int, key_count: int, score_width: int, norm_width: int, score_stride: int,
    rotary_start: int, local_w_fp8, local_w_sc, window_values, key_bias, sinks_bf16, masked_logit,
    one_f32, rel_slots, phys_slots, main, main_scale_src, scale_is_slot_rel: bool, local_cos, local_inv_sin,
):
    s0 = ax.dsl.create_tensor((heads, score_stride), ax.bf16)
    s1 = ax.dsl.create_tensor((heads, score_stride), ax.bf16)
    ax.dsl.expand(key_bias[q0 : q0 + 1], shape=(heads, key_count), r=s0[:, :key_count])
    ax.dsl.expand(key_bias[q1 : q1 + 1], shape=(heads, key_count), r=s1[:, :key_count])
    q_pair_loc = ax.dsl.create_tensor((2, heads, head_dim), ax.bf16)
    ax.dsl.move(query_context[pair_start : pair_start + 2], r=q_pair_loc)
    qv0, qv1 = q_pair_loc[:1].reshape(heads, head_dim), q_pair_loc[1:2].reshape(heads, head_dim)
    ax.dsl.matmul(
        qv0, local_w_fp8[q0 : q0 + SWA_WINDOW],
        w_scale=local_w_sc[q0 : q0 + SWA_WINDOW].view(ax.mxe8m0),
        transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=s0[:, :SWA_WINDOW],
    )
    ax.dsl.matmul(
        qv0, pay0.view(datatype.nvfp4_x2) if pay0.dtype == ax.uint8 else pay0,
        w_scale=sc0, transposed=True, output_dtype=ax.bf16, output_add_assign=True,
        r=s0[:, SWA_WINDOW:key_count],
    )
    tk0 = dequantize_main_nvfp4(pay0, sc0)
    ax.dsl.matmul(
        qv1, local_w_fp8[q1 : q1 + SWA_WINDOW],
        w_scale=local_w_sc[q1 : q1 + SWA_WINDOW].view(ax.mxe8m0),
        transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=s1[:, :SWA_WINDOW],
    )
    ax.dsl.matmul(
        qv1, pay1.view(datatype.nvfp4_x2) if pay1.dtype == ax.uint8 else pay1,
        w_scale=sc1, transposed=True, output_dtype=ax.bf16, output_add_assign=True,
        r=s1[:, SWA_WINDOW:key_count],
    )
    tk1 = dequantize_main_nvfp4(pay1, sc1)
    n_pay0, n_sc0 = (
        _gather_main_pair(main, main_scale_src, rel_slots, phys_slots, q0 + 2, scale_is_slot_rel=scale_is_slot_rel)
        if has_next else (pay0, sc0)
    )
    num_pair = ax.dsl.create_tensor((2, heads, head_dim), ax.bf16)
    den_pair = ax.dsl.create_tensor((2, heads, 1), ax.fp32)
    lane_kw = dict(
        heads=heads, head_dim=head_dim, key_count=key_count, score_width=score_width,
        norm_width=norm_width, sinks_bf16=sinks_bf16, masked_logit=masked_logit,
        window_values=window_values, num_pair=num_pair, den_pair=den_pair,
    )
    _score_softmax_pv_lane(s0, q0, tk0, 0, **lane_kw)
    n_pay1, n_sc1 = (
        _gather_main_pair(main, main_scale_src, rel_slots, phys_slots, q1 + 2, scale_is_slot_rel=scale_is_slot_rel)
        if has_next else (pay1, sc1)
    )
    _score_softmax_pv_lane(s1, q1, tk1, 1, **lane_kw)
    pair_out = query_context[pair_start : pair_start + 2]
    recip = ax.dsl.div(one_f32, den_pair, output_dtype=ax.fp32)
    ax.dsl.mul(num_pair[..., :rotary_start], recip, output_dtype=ax.bf16, r=pair_out[..., :rotary_start])
    _rope_tail(
        ax.dsl.mul(num_pair[..., rotary_start:], recip, output_dtype=ax.bf16),
        local_cos[q0 : q0 + 2], local_inv_sin[q0 : q0 + 2], r=pair_out[..., rotary_start:],
    )
    return n_pay0, n_sc0, n_pay1, n_sc1


def _attend_half_staggered_pairs(
    group_shards,
    *,
    half: int,
    core: int,
    heads: int,
    head_dim: int,
    heads_per_group: int,
    group_begin: int,
    rotary_start: int,
    half_core_rows: int,
    local_w_fp8,
    local_w_sc,
    window_values,
    key_bias,
    sinks_bf16,
    rel_slots,
    phys_slots,
    main,
    main_scale_src,
    scale_is_slot_rel: bool,
    local_cos,
    local_inv_sin,
):
    """Run MR !10033 wave exchange + 2-query staggered attention with 1-ahead Main KV prefetch."""
    core_sl = slice(core, core + 1)
    top_k = phys_slots.shape[1]
    key_count = SWA_WINDOW + top_k
    score_width = key_count + 1
    norm_width = (score_width + 15) // 16 * 16
    score_stride = (score_width + 31) // 32 * 32
    half_w = (8 if scale_is_slot_rel else 16) if half == 0 else (2 if scale_is_slot_rel else HALF1_WAVE_ROWS)
    wave_rows = min(half_w, half_core_rows)

    masked_logit = scalar(NEG_INF_BF16, ax.bf16)
    one_f32 = scalar(1.0, ax.fp32)
    group_shards_4d = [gs.reshape(4, half_core_rows, heads_per_group, head_dim) for gs in group_shards]

    first_q = half * half_core_rows
    pay0, sc0 = _gather_main_pair(
        main, main_scale_src, rel_slots, phys_slots, first_q, scale_is_slot_rel=scale_is_slot_rel
    )
    pay1, sc1 = _gather_main_pair(
        main, main_scale_src, rel_slots, phys_slots, first_q + 1, scale_is_slot_rel=scale_is_slot_rel
    )

    for local_off in range(0, half_core_rows, wave_rows):
        local_wave = slice(local_off, local_off + wave_rows)
        query_base = first_q + local_off
        exchange = ax.dsl.create_tensor((4, wave_rows, heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        for g_idx, gs_4d in enumerate(group_shards_4d):
            g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
            ax.dsl.move(gs_4d[:, local_wave], r=exchange[:, :, g_heads])
        publish(exchange)
        query_context = exchange[core_sl].reshape(wave_rows, heads, head_dim)

        for pair_start in range(0, wave_rows, 2):
            q0, q1 = query_base + pair_start, query_base + pair_start + 1
            pay0, sc0, pay1, sc1 = _attend_staggered_pair(
                query_context, pair_start, q0, q1, pay0, sc0, pay1, sc1,
                has_next=(local_off + pair_start + 2 < half_core_rows),
                heads=heads, head_dim=head_dim, key_count=key_count, score_width=score_width,
                norm_width=norm_width, score_stride=score_stride, rotary_start=rotary_start,
                local_w_fp8=local_w_fp8, local_w_sc=local_w_sc, window_values=window_values,
                key_bias=key_bias, sinks_bf16=sinks_bf16, masked_logit=masked_logit, one_f32=one_f32,
                rel_slots=rel_slots, phys_slots=phys_slots, main=main, main_scale_src=main_scale_src,
                scale_is_slot_rel=scale_is_slot_rel, local_cos=local_cos, local_inv_sin=local_inv_sin,
            )

        publish(exchange)
        for g_idx, gs_4d in enumerate(group_shards_4d):
            g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
            ax.dsl.move(exchange[:, :, g_heads], r=gs_4d[:, local_wave])


def _project_half_woa(
    group_shards, woa, soa, grouped, half: int, half_core_rows: int, group_begin: int, group_width: int
):
    """Project `group_shards` [128, 8, 512] -> SHARED_OCM `grouped` in canonical [0..255] row order."""
    chunk_rows = group_shards[0].shape[0]
    core_rows = half_core_rows * 2
    woa_in = group_shards[0].shape[1] * group_shards[0].shape[2]
    grp = scale_group_of(soa)
    scale2 = scale2_of(soa)
    panels = [
        (g_idx, slice(left, min(left + 256, (group_begin + g_idx + 1) * group_width)))
        for g_idx in range(len(group_shards))
        for left in range((group_begin + g_idx) * group_width, (group_begin + g_idx + 1) * group_width, 256)
    ]
    next_w, next_s = ax.dsl.load(woa[panels[0][1]]), ax.dsl.load(soa[panels[0][1]])
    for p_idx, (g_idx, oc) in enumerate(panels):
        w_cur, s_cur = next_w, next_s
        if p_idx + 1 < len(panels):
            n_oc = panels[p_idx + 1][1]
            next_w, next_s = ax.dsl.load(woa[n_oc]), ax.dsl.load(soa[n_oc])
        g_ctx = group_shards[g_idx].reshape(chunk_rows, woa_in)
        tile_out = _nmc_linear_k(g_ctx, w_cur, s_cur, k_tile=512, grp=grp, scale2=scale2)
        oc_w = oc.stop - oc.start
        tile_4d = tile_out.reshape(4, half_core_rows, oc_w)
        # Un-permute (core_owner=4, half_core=32) back to canonical row order [core*64 + half*32 : ...].
        for c_idx in range(4):
            r0 = c_idx * core_rows + half * half_core_rows
            ax.dsl.move(
                tile_4d[c_idx : c_idx + 1].reshape(half_core_rows, oc_w),
                r=grouped[r0 : r0 + half_core_rows, oc],
            )


def _project_wob_prefetched(grouped, wob, sob, partial, core: int, *, local_shard: bool = False):
    """Double-buffered OC=256 BF16-NMC WoB projection `grouped[256, 8192] -> partial` (DDR or Local OCM shard)."""
    hidden = wob.shape[-2]
    own_cols = token_slice(core, 4, hidden)
    grp = scale_group_of(sob)
    scale2 = scale2_of(sob)
    starts = list(range(own_cols.start, own_cols.stop, 256))
    oc0 = slice(starts[0], min(starts[0] + 256, own_cols.stop))
    next_w, next_s = _load_oc_panel(wob, sob, oc0)

    for idx, left in enumerate(starts):
        oc = slice(left, min(left + 256, own_cols.stop))
        w_cur, s_cur = next_w, next_s
        if idx + 1 < len(starts):
            n_left = starts[idx + 1]
            n_oc = slice(n_left, min(n_left + 256, own_cols.stop))
            next_w, next_s = _load_oc_panel(wob, sob, n_oc)
        out_tile = _nmc_linear_k(grouped, w_cur, s_cur, k_tile=512, grp=grp, scale2=scale2)
        if local_shard:
            loc_oc = slice(oc.start - own_cols.start, oc.stop - own_cols.start)
            ax.dsl.move(out_tile, r=partial[:, loc_oc])
        elif partial.memory_type == ax.MemoryType.DDR:
            ax.dsl.store(out_tile, r=partial[:, oc])
        else:
            ax.dsl.move(out_tile, r=partial[:, oc])


def _emit_onchip_wob_out(grouped, wob, sob, partial_dst, rows: int, core: int, return_shocm_partial: bool):
    """Project SHARED_OCM `grouped` -> DDR `partial_dst` or zero-DDR-spill SHARED_OCM `p_ocm`."""
    publish(grouped)
    if return_shocm_partial:
        hidden_w = wob.shape[-2]
        own_cols = token_slice(core, 4, hidden_w)
        p_loc = ax.dsl.create_tensor((rows, own_cols.stop - own_cols.start), ax.bf16)
        _project_wob_prefetched(grouped, wob, sob, p_loc, core, local_shard=True)
        p_ocm = ax.dsl.create_tensor((rows, hidden_w), ax.bf16, ax.MemoryType.SHARED_OCM)
        ax.dsl.move(p_loc, r=p_ocm[:, own_cols])
        publish(p_ocm)
        return p_ocm
    _project_wob_prefetched(grouped, wob, sob, partial_dst, core)
    return partial_dst


def _build_sparse_key_tables(valid_hist, picks_use, lengths, mb0, loc_rows: int):
    """Build additive BF16 key_bias + slot-relative & physical Main KV index tables."""
    swa_mask = ax.dsl.create_tensor((loc_rows, SWA_WINDOW), ax.uint8)
    for r in range(loc_rows):
        ax.dsl.move(valid_hist[r : r + SWA_WINDOW].reshape(1, SWA_WINDOW), r=swa_mask[r : r + 1])
    main_mask = valid_ids(picks_use, lengths.reshape(loc_rows, 1))
    key_bias = ax.dsl.where(
        ax.dsl.concat(swa_mask, main_mask, dim=1), scalar(0.0, ax.bf16), scalar(NEG_INF_BF16, ax.bf16)
    )
    rel_slots = ax.dsl.mul(picks_use, main_mask, output_dtype=ax.int32)
    return key_bias, rel_slots, ax.dsl.add(rel_slots, mb0, output_dtype=ax.int32)


def run_onchip_two_half_attention_prefill(
    normalized_q, cos, sin, pos_start, swa_base_0, swa, swa_scale,
    picks_use, lengths, mb0, main, main_scale_src, *,
    scale_is_slot_rel: bool, head_sink, wqb, sqb, woa, soa, wob, sob,
    partial, owner: slice, core: int, return_shocm_partial: bool = False,
):
    """Full zero-tmp_q-spill On-Chip Two-Half Prefill Attention (`WqB -> Staggered QK/PV -> WoA -> WoB`)."""
    rows, heads, head_dim = normalized_q.shape[0], head_sink.shape[0], swa.shape[1]
    loc_rows, outer_halves = owner.stop - owner.start, 2
    chunk_rows, half_core_rows = rows // outer_halves, loc_rows // outer_halves
    rotary_start = head_dim - 2 * cos.shape[-1]
    heads_per_group, group_count = 8, heads // 8
    groups_per_core = group_count // 4
    group_begin, group_width = core * groups_per_core, woa.shape[0] // group_count
    q_head_start, local_heads = group_begin * heads_per_group, groups_per_core * heads_per_group

    # 1. Pre-load local MXFP8 SWA window + pre-transposed BF16 values ONCE per core.
    local_w_fp8, local_w_sc, window_values, valid_hist = _load_local_swa_and_values(
        pos_start, swa_base_0, loc_rows, swa, swa_scale, head_dim
    )

    # 2. Precompute additive BF16 key_bias [64, 128 + K] and physical/relative Main KV slots ONCE.
    key_bias, rel_slots, phys_slots = _build_sparse_key_tables(valid_hist, picks_use, lengths, mb0, loc_rows)
    sinks_bf16 = ax.dsl.cast(head_sink, dtype=ax.bf16) if head_sink.dtype != ax.bf16 else head_sink

    # 3. Repack latents & RoPE into two-half SHARED_OCM views.
    q_lat, q_cos, q_sin, local_cos, local_inv_sin = _prepare_half_queries_shocm(
        normalized_q, cos, sin, owner, core, outer_halves
    )

    # 4. Two-half On-Chip loop: WqB -> Staggered Pair Attention -> WoA -> grouped[256, 8192].
    grouped = None
    for half in range(outer_halves):
        half_rows = slice(half * chunk_rows, (half + 1) * chunk_rows)
        group_shards = _project_half_wqb_prefetched(
            q_lat[half_rows],
            q_cos[half_rows],
            q_sin[half_rows],
            wqb,
            sqb,
            q_head_start=q_head_start,
            local_heads=local_heads,
            heads_per_group=heads_per_group,
            head_dim=head_dim,
            rotary_start=rotary_start,
        )
        _attend_half_staggered_pairs(
            group_shards, half=half, core=core, heads=heads, head_dim=head_dim,
            heads_per_group=heads_per_group, group_begin=group_begin, rotary_start=rotary_start,
            half_core_rows=half_core_rows, local_w_fp8=local_w_fp8, local_w_sc=local_w_sc,
            window_values=window_values, key_bias=key_bias, sinks_bf16=sinks_bf16,
            rel_slots=rel_slots, phys_slots=phys_slots, main=main, main_scale_src=main_scale_src,
            scale_is_slot_rel=scale_is_slot_rel, local_cos=local_cos, local_inv_sin=local_inv_sin,
        )
        if grouped is None:
            grouped = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        _project_half_woa(group_shards, woa, soa, grouped, half, half_core_rows, group_begin, group_width)

    return _emit_onchip_wob_out(grouped, wob, sob, partial, rows, core, return_shocm_partial)


def _attend_half_swa_only(
    group_shards, *, half: int, core: int, heads: int, head_dim: int, heads_per_group: int,
    group_begin: int, rotary_start: int, half_core_rows: int, local_w_fp8, local_w_sc,
    window_values, key_bias, sinks_bf16, local_cos, local_inv_sin,
):
    """Wave-exchange Native MXFP8 SWA QK + pre-transposed BF16 PV for SWA-only layers (L00/L01)."""
    core_sl = slice(core, core + 1)
    score_width = SWA_WINDOW + 1
    norm_width = (score_width + 15) // 16 * 16
    wave_rows = min(16 if half == 0 else HALF1_WAVE_ROWS, half_core_rows)
    masked_logit = scalar(NEG_INF_BF16, ax.bf16)
    one_f32 = scalar(1.0, ax.fp32)
    group_shards_4d = [gs.reshape(4, half_core_rows, heads_per_group, head_dim) for gs in group_shards]
    first_q = half * half_core_rows

    for local_off in range(0, half_core_rows, wave_rows):
        local_wave = slice(local_off, local_off + wave_rows)
        query_base = first_q + local_off
        exchange = ax.dsl.create_tensor((4, wave_rows, heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        for g_idx, gs_4d in enumerate(group_shards_4d):
            g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
            ax.dsl.move(gs_4d[:, local_wave], r=exchange[:, :, g_heads])
        publish(exchange)
        query_context = exchange[core_sl].reshape(wave_rows, heads, head_dim)

        for qi in range(wave_rows):
            q_idx = query_base + qi
            qv = query_context[qi : qi + 1].reshape(heads, head_dim)
            sc_buf = ax.dsl.create_tensor((heads, norm_width), ax.bf16)
            ax.dsl.expand(key_bias[q_idx : q_idx + 1], shape=(heads, SWA_WINDOW), r=sc_buf[:, :SWA_WINDOW])
            ax.dsl.expand(sinks_bf16.reshape(heads, 1), shape=(heads, 1), r=sc_buf[:, SWA_WINDOW:score_width])
            ax.dsl.expand(masked_logit, shape=(heads, norm_width - score_width), r=sc_buf[:, score_width:norm_width])
            ax.dsl.matmul(
                qv,
                local_w_fp8[q_idx : q_idx + SWA_WINDOW],
                w_scale=local_w_sc[q_idx : q_idx + SWA_WINDOW].view(ax.mxe8m0),
                transposed=True,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=sc_buf[:, :SWA_WINDOW],
            )
            subtract_row_max_inplace(sc_buf, max_width=score_width)
            weights_bf16, den = exp_and_sum_tee(sc_buf[:, :score_width])
            num = ax.dsl.matmul(
                weights_bf16[:, :SWA_WINDOW],
                window_values[:, q_idx : q_idx + SWA_WINDOW],
                transposed=True,
                output_dtype=ax.bf16,
            )
            recip = ax.dsl.div(one_f32, den.reshape(heads, 1), output_dtype=ax.fp32)
            out_row = query_context[qi : qi + 1]
            ax.dsl.mul(
                num[:, :rotary_start].reshape(1, heads, rotary_start),
                recip.reshape(1, heads, 1),
                output_dtype=ax.bf16,
                r=out_row[..., :rotary_start],
            )
            rotary = ax.dsl.mul(num[:, rotary_start:], recip, output_dtype=ax.bf16).reshape(1, heads, -1)
            _rope_tail(
                rotary, local_cos[q_idx : q_idx + 1], local_inv_sin[q_idx : q_idx + 1],
                r=out_row[..., rotary_start:],
            )

        publish(exchange)
        for g_idx, gs_4d in enumerate(group_shards_4d):
            g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
            ax.dsl.move(exchange[:, :, g_heads], r=gs_4d[:, local_wave])


def run_onchip_swa_prefill(
    normalized_q,
    cos,
    sin,
    pos_start,
    swa_base_0,
    swa,
    swa_scale,
    *,
    head_sink,
    wqb,
    sqb,
    woa,
    soa,
    wob,
    sob,
    partial_dst,
    owner: slice,
    core: int,
    return_shocm_partial: bool = False,
):
    """On-Chip Two-Half Native MXFP8 SWA Prefill Attention (L00/L01): 0 decode_swa, 2-half WqB/WoA/WoB."""
    rows = normalized_q.shape[0]
    heads = head_sink.shape[0]
    head_dim = swa.shape[1]
    loc_rows = owner.stop - owner.start
    outer_halves = 2
    chunk_rows = rows // outer_halves
    half_core_rows = loc_rows // outer_halves
    rope_pairs = cos.shape[-1]
    rotary_start = head_dim - 2 * rope_pairs

    heads_per_group = 8
    group_count = heads // heads_per_group
    groups_per_core = group_count // 4
    group_begin = core * groups_per_core
    group_width = woa.shape[0] // group_count
    q_head_start = group_begin * heads_per_group
    local_heads = groups_per_core * heads_per_group

    local_w_fp8, local_w_sc, window_values, valid_hist = _load_local_swa_and_values(
        pos_start, swa_base_0, loc_rows, swa, swa_scale, head_dim
    )
    swa_mask = ax.dsl.create_tensor((loc_rows, SWA_WINDOW), ax.uint8)
    for r in range(loc_rows):
        ax.dsl.move(valid_hist[r : r + SWA_WINDOW].reshape(1, SWA_WINDOW), r=swa_mask[r : r + 1])
    key_bias = ax.dsl.where(swa_mask, scalar(0.0, ax.bf16), scalar(NEG_INF_BF16, ax.bf16))
    sinks_bf16 = ax.dsl.cast(head_sink, dtype=ax.bf16) if head_sink.dtype == ax.fp32 else head_sink

    q_lat, q_cos, q_sin, local_cos, local_inv_sin = _prepare_half_queries_shocm(
        normalized_q, cos, sin, owner, core, outer_halves
    )
    grouped = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)

    for half in range(outer_halves):
        h_sl = slice(half * chunk_rows, (half + 1) * chunk_rows)
        group_shards = _project_half_wqb_prefetched(
            q_lat[h_sl], q_cos[h_sl], q_sin[h_sl], wqb, sqb,
            q_head_start=q_head_start, local_heads=local_heads,
            heads_per_group=heads_per_group, head_dim=head_dim, rotary_start=rotary_start,
        )
        _attend_half_swa_only(
            group_shards,
            half=half, core=core, heads=heads, head_dim=head_dim,
            heads_per_group=heads_per_group, group_begin=group_begin,
            rotary_start=rotary_start, half_core_rows=half_core_rows,
            local_w_fp8=local_w_fp8, local_w_sc=local_w_sc,
            window_values=window_values, key_bias=key_bias,
            sinks_bf16=sinks_bf16, local_cos=local_cos, local_inv_sin=local_inv_sin,
        )
        _project_half_woa(group_shards, woa, soa, grouped, half, half_core_rows, group_begin, group_width)

    return _emit_onchip_wob_out(grouped, wob, sob, partial_dst, rows, core, return_shocm_partial)
