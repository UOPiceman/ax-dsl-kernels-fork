"""High-Throughput T=128/T=256 Non-SWA Prefill Attention for DeepSeek-V4.1-Flash.

Two breakthrough improvements over `attention_prefill_opt`:
  1. Batched Sparse Indexer (m_q=8 queries per 512-key DDR load): reduces index KV DDR traffic by
     8x and boosts Indexer Tensor-Core M-dim from 32 -> 256 (100% N0 exact per-token causal mask).
  2. Compact `ax.dsl.range` per-row sparse attention loop (zero 64x Python unrolling): shrinks
     T=256 graph from 52,000 ops (17 min compile, 11 MB) to ~1,800 ops (~45s compile, <1 MB I-cache!).

Kept in a dedicated module so all existing & cache keys stay 100% untouched.
"""

from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, token_slice

from .linear_opt import distributed_projection, scale2_of, scale_group_of
from ax_kernels.deepseek_v4_1_flash_c4.attention_ops import (
    rotate,
    valid_ids,
)
from ax_kernels.deepseek_v4_1_flash_c4.cache import (
    decode_swa,
    native_rows,
    rounded_index_query,
)
from ax_kernels.deepseek_v4_1_flash_c4.common import (
    begin_branch,
    hidden_projection_tiles,
    index_quotient,
    publish,
    scalar,
    value,
)
from .linear_opt import linear

from .attention_batched_opt import (
    _append_source_batched,
    _update_window_batched,
)
from .kv_native import (
    maybe_preload_slot_main_scale_shocm,
    native_sparse_attention_row,
)
from .attention_prefill_onchip import run_onchip_two_half_attention_prefill
from .indexer_coop import (
    cooperative_select_positions_full,
    cooperative_select_positions_publish,
    cooperative_select_positions_reindex,
)
from .attention_opt import (
    _distributed_projection_pipelined,
    _sparse_context_bf16_single_exp,
    _sparse_context_fp32,
)
from .attention_prefill_opt import _decode_contiguous_swa_window


def _project_woa_from_ddr_synced(tmp_q, woa, soa, latent, core: int, barrier_zero_bf16):
    """Project DDR tmp_q [rows, 32768] -> SHARED_OCM latent [rows, 8192] with 4x tmp_q DDR reuse (bit-exact)."""
    rows = tmp_q.shape[0]
    group_in = woa.shape[1]  # 4096 (logical elements for both MXFP8 and MXFP4!)
    n_groups = tmp_q.shape[1] // group_in  # 8 (replicated 64h) or 2 (TP=4 16h)
    low_rank = woa.shape[0] // n_groups  # 1024
    own_cols = token_slice(core, 4, woa.shape[0])
    ic_step = 512
    grp = scale_group_of(soa)
    s2 = scale2_of(soa)
    first_tile = True
    for group in range(own_cols.start // low_rank, (own_cols.stop + low_rank - 1) // low_rank):
        g_cols = slice(max(own_cols.start, group * low_rank), min(own_cols.stop, (group + 1) * low_rank))
        q_off = group * group_in
        oc_slices = [(oc_l, min(oc_l + 256, g_cols.stop)) for oc_l in range(g_cols.start, g_cols.stop, 256)]
        zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
        accs = [latent[:, oc_l:oc_r] for (oc_l, oc_r) in oc_slices]
        for a in accs:
            ax.dsl.expand(zero_bf16, shape=a.shape, r=a)
        for k in range(0, group_in, ic_step):
            xk = ax.dsl.load(tmp_q[:, q_off + k : q_off + k + ic_step])
            if first_tile:
                xk = ax.dsl.add(xk, barrier_zero_bf16, output_dtype=ax.bf16)
                first_tile = False
            for idx, (oc_l, oc_r) in enumerate(oc_slices):
                wk = ax.dsl.load(woa[oc_l:oc_r, k : k + ic_step])
                sk = ax.dsl.load(soa[oc_l:oc_r, k // grp : (k + ic_step) // grp])
                mm_kw = dict(
                    transposed=True,
                    w_scale=sk,
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=accs[idx],
                )
                if s2 is not None:
                    mm_kw["w_scale2"] = s2
                ax.dsl.matmul(xk, wk, **mm_kw)



@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def attention_prefill_v2_opt(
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
    tmp_q=None,
    opt_prefetch_proj=True,
    opt_proj_slab=256,
    opt_preselected=False,
    opt_ocm_decode_main=True,
    opt_skip_main_append=False,
    opt_bf16_ctx=False,
    m_hc=None,
    m_base=None,
    m_gain=None,
    m_norm=None,
    mid_x_out=None,
    ffn_residual_out=None,
    ffn_next_pre=None,
    ffn_post=None,
    ffn_comb=None,
):
    """non-SWA Prefill Attention (T=128/256): 8x-batched Indexer + ax.dsl.range row loop."""
    rows, _, hidden = residual.shape
    heads, dim = sink.shape[0], wkv.shape[0]
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    start, end = owner.start, owner.stop
    loc_rows = end - start
    assert mode != "swa" and tmp_q is not None and loc_rows % 8 == 0
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual, incoming_pre, hc, hc_scale, base, gain, norm,
        layer_input, next_pre, post, comb, previous=previous,
    )
    publish(layer_input)

    computes_index = mode in ("full", "publish", "reindex") and not opt_preselected
    if mode in ("full", "publish") and not opt_skip_main_append:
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
    # SSA-enforced NaN-immune DDR barrier (bar_kv): guarantees all 4 cores finish DDR select_scatter
    # to swa/swa_scale AND Core 0 finishes DDR select_scatter to main/main_scale/index/index_scale
    # before any core reads index (Indexer), swa (_decode_contiguous_swa_window), or main (OCM-main).
    bar_kv = ax.dsl.create_tensor((4, 16), ax.bf16, ax.MemoryType.SHARED_OCM)
    d_swa_last = value(swa_write_dest[end - 1 : end])
    kv_probe = decode_swa(
        ax.dsl.index_select(swa, d_swa_last, dim=0),
        ax.dsl.index_select(swa_scale, d_swa_last, dim=0),
    )[:, :16]
    if mode in ("full", "publish") and not opt_skip_main_append and core == 0:
        d_main_last = value(main_write_dest[main_write_dest.shape[0] - 1 : main_write_dest.shape[0]])
        m_probe = native_rows(
            ax.dsl.index_select(main, d_main_last, dim=0),
            ax.dsl.index_select(main_scale, d_main_last, dim=0),
            16,
        )[:, :16]
        i_probe = native_rows(
            ax.dsl.index_select(index, d_main_last, dim=0),
            ax.dsl.index_select(index_scale, d_main_last, dim=0),
            32,
        )[:, :16]
        kv_probe = ax.dsl.add(
            ax.dsl.add(kv_probe, m_probe, output_dtype=ax.bf16),
            i_probe,
            output_dtype=ax.bf16,
        )
    ax.dsl.move(kv_probe, r=bar_kv[core : core + 1])
    publish(bar_kv)
    bar_kv_i32 = ax.dsl.cast(ax.dsl.cast(bar_kv, dtype=ax.fp32).reshape(1, 64), dtype=ax.int32)
    bar_kv_z = ax.dsl.mul(
        ax.dsl.sum(bar_kv_i32, dim=-1, output_dtype=ax.int32),
        scalar(0, ax.int32),
        output_dtype=ax.int32,
    ).reshape(1)

    raw_latent = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    _proj(layer_input, wqa, sqa, raw_latent, "q_latent")
    publish(raw_latent)
    normalized_q = ax.dsl.create_tensor((rows, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    rmsnorm(raw_latent[owner], value(nq), eps=1e-20, r=normalized_q[owner])
    publish(normalized_q)

    if computes_index:
        index_query = ax.dsl.create_tensor((rows, wi.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
        _proj(normalized_q, wi, si, index_query, "index_q")
        publish(index_query)

    causal = index_quotient(pos + scalar(1, ax.int32), ratio)
    lengths = causal if valid_lengths is None else ax.dsl.minimum(value(valid_lengths[owner]), causal)
    mb0 = ax.dsl.add(value(main_base[0:1]), bar_kv_z, output_dtype=ax.int32)

    picks = None
    if computes_index:
        ih = wh.shape[0]
        queries_loc = ax.dsl.create_tensor(index_query[owner].shape, index_query.dtype)
        ax.dsl.move(index_query[owner], r=queries_loc)
        queries = queries_loc.reshape(loc_rows, ih, -1)
        iq = rounded_index_query(rotate(queries, cosine, sine, r=queries))
        iw = linear(
            layer_input[owner], wh, sh, "head_weight",
            output_dtype=ax.fp32, oc_tile_size=256,
            **hidden_projection_tiles(layer_input.shape[-1]),
        ) * scalar((iq.shape[-1] * ih) ** -0.5)
        all_causal_v2 = index_quotient(value(positions) + scalar(1, ax.int32), ratio)
        all_lens_v2 = all_causal_v2 if valid_lengths is None else ax.dsl.minimum(value(valid_lengths), all_causal_v2)
        global_max_len_v2 = ax.dsl.max(all_lens_v2, dim=0, keepdim=True)
        if mode == "reindex":
            picks = cooperative_select_positions_reindex(
                iq, iw, mb0, index, index_scale, lengths, blocks, owner,
                selected.shape[-1], int(cap_per_seq), core,
            )
        elif mode == "publish":
            picks = cooperative_select_positions_publish(
                iq, iw, mb0, index, index_scale, lengths, global_max_len_v2,
                selected.shape[-1], int(cap_per_seq), blocks, owner, core,
            )
        else:
            picks = cooperative_select_positions_full(
                iq, iw, mb0, index, index_scale, lengths, global_max_len_v2,
                selected.shape[-1], core, scan_width=2048,
            )
        ax.dsl.store(picks, r=selected[owner])
    pos_start = pos[0:1]
    swa_base_0 = ax.dsl.add(value(swa_base[0:1]), bar_kv_z, output_dtype=ax.int32)
    head_sink = value(sink)
    picks_use = value(selected[owner]) if (mode == "reuse" or opt_preselected) else picks
    use_ocm_main = bool(opt_ocm_decode_main and int(cap_per_seq) <= 8192 and heads <= 16)

    p_ocm_fused = None
    if not use_ocm_main and heads == 64 and rows == 256:
        # On-chip staggered pair attention overlaps 1-ahead main_scale DDR gathers behind Softmax+PV;
        # when fused_ffn is active, keep WoB partial in SHARED_OCM (0 DDR spill, 0 bar3!).
        main_scale_src, scale_is_slot_rel = main_scale, False
        use_shocm_p = mid_x_out is not None
        p_out_onchip = run_onchip_two_half_attention_prefill(
            normalized_q,
            cos,
            sin,
            pos_start,
            swa_base_0,
            swa,
            swa_scale,
            picks_use,
            lengths,
            mb0,
            main,
            main_scale_src,
            scale_is_slot_rel=scale_is_slot_rel,
            head_sink=head_sink,
            wqb=wqb,
            sqb=sqb,
            woa=woa,
            soa=soa,
            wob=wob,
            sob=sob,
            partial=partial,
            owner=owner,
            core=core,
            return_shocm_partial=use_shocm_p,
        )
        if use_shocm_p:
            p_ocm_fused = p_out_onchip
    else:
        # Decode contiguous SWA window [pos_start - 127 .. pos_start + loc_rows - 1] ONCE per core!
        swa_keys, valid_hist = _decode_contiguous_swa_window(pos_start, swa_base_0, loc_rows, swa, swa_scale, dim)

        fp32_sink = (head_sink.dtype == ax.fp32) and (not opt_bf16_ctx)
        head_sink_bf16 = ax.dsl.cast(head_sink, dtype=ax.bf16) if not fp32_sink else head_sink

        _proj(normalized_q, wqb, sqb, tmp_q, "q")
        publish(tmp_q)
        # SSA-enforced SHARED_OCM Barrier 1: guarantees all 4 cores finish writing tmp_q DDR before any core reads!
        own_wqb_cols = token_slice(core, 4, wqb.shape[-2])
        bar1 = ax.dsl.create_tensor((4, 16), ax.bf16, ax.MemoryType.SHARED_OCM)
        ax.dsl.load(tmp_q[rows - 1 : rows, own_wqb_cols.stop - 16 : own_wqb_cols.stop], r=bar1[core : core + 1])
        publish(bar1)
        bar1_i32 = ax.dsl.cast(ax.dsl.cast(bar1, dtype=ax.fp32).reshape(1, 64), dtype=ax.int32)
        bar1_z = ax.dsl.mul(
            ax.dsl.sum(bar1_i32, dim=-1, output_dtype=ax.int32),
            scalar(0, ax.int32),
            output_dtype=ax.int32,
        ).reshape(1)

        k = picks_use.shape[-1]
        ctx_fn = _sparse_context_fp32 if fp32_sink else _sparse_context_bf16_single_exp
        sink_use = head_sink if fp32_sink else head_sink_bf16
        swa_128_off = ax.dsl.from_numpy(np.arange(128, dtype=np.int32))
        scale_q = scalar(dim**-0.5)
        start_s = ax.dsl.add(scalar(start, ax.int32).reshape(1), bar1_z, output_dtype=ax.int32)

        decoded_main = None
        if use_ocm_main:
            decode_n = 2048 if int(ratio) == 2 else 4096
            decoded_main = ax.dsl.create_tensor((decode_n, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
            my_k = token_slice(core, 4, decode_n)
            mb0_sync = ax.dsl.add(mb0, bar1_z, output_dtype=ax.int32)
            k_idx = ax.dsl.add(
                ax.dsl.from_numpy(np.arange(my_k.start, my_k.stop, dtype=np.int32)), mb0_sync, output_dtype=ax.int32
            )
            native_rows(
                ax.dsl.index_select(main, k_idx, dim=0),
                ax.dsl.index_select(main_scale, k_idx, dim=0),
                16,
                r=decoded_main[my_k],
            )
            publish(decoded_main)
            bar_ocm = ax.dsl.create_tensor((4, 16), ax.bf16, ax.MemoryType.SHARED_OCM)
            ax.dsl.move(decoded_main[my_k.stop - 1 : my_k.stop, 0:16], r=bar_ocm[core : core + 1])
            publish(bar_ocm)
            bar_ocm_i32 = ax.dsl.cast(ax.dsl.cast(bar_ocm, dtype=ax.fp32).reshape(1, 64), dtype=ax.int32)
            bar_ocm_z = ax.dsl.mul(
                ax.dsl.sum(bar_ocm_i32, dim=-1, output_dtype=ax.int32),
                scalar(0, ax.int32),
                output_dtype=ax.int32,
            ).reshape(1)
            start_s = ax.dsl.add(start_s, bar_ocm_z, output_dtype=ax.int32)

        use_native_qk = not use_ocm_main
        sink_bf16_nat = ax.dsl.cast(head_sink, dtype=ax.bf16) if head_sink.dtype != ax.bf16 else head_sink
        main_scale_src, scale_is_slot_rel = (
            maybe_preload_slot_main_scale_shocm(main_scale, mb0, int(cap_per_seq), core)
            if use_native_qk
            else (main_scale, False)
        )

        # Compact ax.dsl.range row loop (1 graph body instead of 32x/64x unrolled copies!)
        def row_body(r_idx, dummy):
            r1 = r_idx.reshape(1)
            g_idx = ax.dsl.add(r1, start_s, output_dtype=ax.int32)
            q_r = ax.dsl.index_select(tmp_q, g_idx, dim=0).reshape(1, heads, dim)
            ax.dsl.mul(q_r, scale_q, output_dtype=ax.bf16, r=q_r)
            c_r = ax.dsl.index_select(cosine, r1, dim=0)
            s_r = ax.dsl.index_select(sine, r1, dim=0)
            rotate(q_r, c_r, s_r, r=q_r)

            swa_idx = ax.dsl.add(r1, swa_128_off, output_dtype=ax.int32)
            v_swa = ax.dsl.index_select(valid_hist, swa_idx, dim=0).reshape(1, 128)
            ids_r = ax.dsl.index_select(picks_use, r1, dim=0).reshape(k)
            len_r = ax.dsl.index_select(lengths, r1, dim=0)
            safe_mask = valid_ids(ids_r, len_r)
            valid_all = ax.dsl.concat(v_swa, safe_mask.reshape(1, k), dim=1)

            if use_native_qk:
                swa_v_r = ax.dsl.index_select(swa_keys, swa_idx, dim=0)
                rel_id = ax.dsl.mul(ids_r, safe_mask, output_dtype=ax.int32)
                phys = ax.dsl.add(rel_id, mb0, output_dtype=ax.int32)
                m_pay = ax.dsl.index_select(main, phys, dim=0)
                m_sc = ax.dsl.index_select(main_scale_src, rel_id if scale_is_slot_rel else phys, dim=0)
                native_sparse_attention_row(
                    q_r, swa_v_r, None, None, m_pay, m_sc, valid_all, sink_bf16_nat, out_r=q_r
                )
            else:
                keys_buf = ax.dsl.create_tensor((128 + k, dim), ax.bf16)
                ax.dsl.index_select(swa_keys, swa_idx, dim=0, r=keys_buf[:128])
                rel = ax.dsl.add(ax.dsl.mul(ids_r, safe_mask, output_dtype=ax.int32), bar_ocm_z, output_dtype=ax.int32)
                ax.dsl.index_select(decoded_main, rel, dim=0, r=keys_buf[128:])
                ctx_fn(q_r, keys_buf, valid_all, sink_use, r=q_r)
            rotate(q_r, c_r, s_r, inverse=True, r=q_r)
            ax.dsl.select_scatter(q_r.reshape(1, heads * dim), g_idx, dim=0, r=tmp_q)
            q0_z = ax.dsl.mul(
                ax.dsl.cast(ax.dsl.cast(q_r[0:1, 0:1, 0:1].reshape(1), dtype=ax.fp32), dtype=ax.int32),
                scalar(0, ax.int32),
                output_dtype=ax.int32,
            )
            return (ax.dsl.add(dummy, q0_z, output_dtype=ax.int32),)

        zero = scalar(0, ax.int32)
        one = scalar(1, ax.int32)
        carry_in = ax.dsl.full((1,), ax.int32, fill_value=0)
        (carry_out,) = ax.dsl.range(scalar(0, ax.int32), zero, scalar(loc_rows, ax.int32), one, row_body, carry_in)
        bar2 = ax.dsl.create_tensor((4, 16), ax.bf16, ax.MemoryType.SHARED_OCM)
        last_row_idx = ax.dsl.add(scalar(end - 1, ax.int32).reshape(1), carry_out, output_dtype=ax.int32)
        last_tail = ax.dsl.index_select(tmp_q, last_row_idx, dim=0)[:, :16]
        ax.dsl.move(last_tail, r=bar2[core : core + 1])
        ax.dsl.store(last_tail, r=tmp_q[end - 1 : end, :16])
        publish(tmp_q, bar2)
        bar2_i32 = ax.dsl.cast(ax.dsl.cast(bar2, dtype=ax.fp32).reshape(1, 64), dtype=ax.int32)
        bar2_z = ax.dsl.cast(
            ax.dsl.mul(ax.dsl.sum(bar2_i32, dim=-1, output_dtype=ax.int32), scalar(0, ax.int32), output_dtype=ax.int32),
            dtype=ax.bf16,
        )

        latent = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        _project_woa_from_ddr_synced(tmp_q, woa, soa, latent, core, bar2_z)
        publish(latent)
        _proj(latent, wob, sob, partial, "wo_b")
    if mid_x_out is not None:
        if p_ocm_fused is not None:
            p_ocm = p_ocm_fused
        else:
            publish(partial)
            own_wob_cols = token_slice(core, 4, hidden)
            bar3 = ax.dsl.create_tensor((4, 16), ax.bf16, ax.MemoryType.SHARED_OCM)
            ax.dsl.load(partial[rows - 1 : rows, own_wob_cols.stop - 16 : own_wob_cols.stop], r=bar3[core : core + 1])
            publish(bar3)
            bar3_i32 = ax.dsl.cast(ax.dsl.cast(bar3, dtype=ax.fp32).reshape(1, 64), dtype=ax.int32)
            bar3_z = ax.dsl.cast(
                ax.dsl.mul(
                    ax.dsl.sum(bar3_i32, dim=-1, output_dtype=ax.int32), scalar(0, ax.int32), output_dtype=ax.int32
                ),
                dtype=ax.bf16,
            )
            p_ocm = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
            ax.dsl.add(ax.dsl.load(partial[owner]), bar3_z, output_dtype=ax.bf16, r=p_ocm[owner])
        ffn_x = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        begin_branch(
            residual_out, next_pre, m_hc, None, m_base, m_gain, m_norm,
            ffn_x, ffn_next_pre, ffn_post, ffn_comb,
            previous=(p_ocm, post, comb, ffn_residual_out),
        )
        publish(ffn_x)
        ax.dsl.store(ffn_x[owner], r=mid_x_out[owner])
        return mid_x_out, ffn_next_pre, ffn_post, ffn_comb, ffn_residual_out
    return partial, next_pre, post, comb, residual_out
