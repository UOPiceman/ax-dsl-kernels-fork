"""SWA attention kernels for Prefill and speculative verification."""

import numpy as np

import axnn.dsl as ax

from .common_nvfp4 import (
    make_kv_descriptor,
    load_mhc_scale_shard,
    load_sink_bf16,
    preload_mhc_finish_weights,
    project_mhc_finish_streams,
    ROPE_FORWARD_SIGNS,
    ROPE_INVERSE_SIGNS,
    exp_and_sum,
    fold_streams,
    linear,
    mhc_controls,
    mhc_from_logits,
    mhc_from_partials,
    mix_streams,
    normalize_sum,
    publish,
    rmsnorm,
    rope,
    sqrt_softplus,
    subtract_row_max,
)
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN


@ax.builder(run_mode=ax.RunMode.CRUN)
def swa_prepare_prefill(
    residual,
    incoming_pre,
    prev_branch,
    prev_post,
    prev_comb,
    residual_out,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wqa,
    sqa,
    nq,
    wkv,
    skv,
    nkv,
    cos,
    sin,
    latent,
    next_pre,
    post,
    comb,
    sw,
    ss,
    rank,
):
    """Project query latents and the SWA cache packet for 256 local Prefill rows."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    owned = slice(core * 64, (core + 1) * 64)
    logical = slice(rank * m + owned.start, rank * m + owned.stop)
    t = owned.stop - owned.start
    dim = wkv.shape[0]
    rope_pairs = cos.shape[-1]

    RMS_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    TWO = ax.dsl.full((1,), ax.fp32, fill_value=2)
    INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
    INV_QUERY_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wqa.shape[0])
    MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
    MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    INV_KV_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / dim)
    ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)

    streams = ax.dsl.create_tensor((t, 4, hidden), ax.bf16)

    if incoming_pre is None:
        q_width = wqa.shape[0] // 4
        qa_cols = slice(core * q_width, wqa.shape[0] if core == 3 else (core + 1) * q_width)
        x = ax.dsl.create_tensor((m, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        q = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        kv_w_shared = ax.dsl.create_tensor(wkv.shape, wkv.dtype, ax.MemoryType.SHARED_OCM)
        kv_s_shared = ax.dsl.create_tensor(skv.shape, skv.dtype, ax.MemoryType.SHARED_OCM)
        batch_rows = [(slice(0, t), owned)]
        # BF16[64,1,D] stream-0 residual activations.
        ax.dsl.load(residual[owned, :1], r=streams[:, :1])
        # BF16[D] input RMSNorm weight loaded with stream 0.
        norm_weight = ax.dsl.load(norm)
        rmsnorm(streams[:, :1].reshape(t, hidden), norm_weight, INV_HIDDEN_WIDTH, RMS_EPSILON, r=x[owned])
        kv_quarter = dim // 4
        kv_panel = slice(core * kv_quarter, (core + 1) * kv_quarter)
        # MXFP4[V/4,D] SWA KV weight quarter loaded into SHARED_OCM.
        ax.dsl.load(wkv[kv_panel], r=kv_w_shared[kv_panel])
        # E8M0[V/4,D/32] SWA KV scale quarter loaded into SHARED_OCM.
        ax.dsl.load(skv[kv_panel], r=kv_s_shared[kv_panel])
        w_qa_panels = []
        for left in range(qa_cols.start, qa_cols.stop, 256):
            oc = slice(left, min(left + 256, qa_cols.stop))
            w_buf = ax.dsl.create_tensor(wqa[oc].shape, wqa.dtype)
            s_buf = ax.dsl.create_tensor(sqa[oc].shape, sqa.dtype)
            # MXFP4[OC,D] query projection weight panel preloaded during stream-0 RMSNorm.
            ax.dsl.load(wqa[oc], r=w_buf)
            # E8M0[OC,D/32] query projection scale panel preloaded during stream-0 RMSNorm.
            ax.dsl.load(sqa[oc], r=s_buf)
            w_qa_panels.append((oc, w_buf, s_buf))
        publish(x, kv_w_shared, kv_s_shared)

        kv_local = linear(
            x[owned],
            kv_w_shared,
            kv_s_shared,
            oc_tile=256,
            k_tile=512,
            output_dtype=ax.bf16,
        )
        kv = rmsnorm(kv_local, nkv, INV_KV_WIDTH, RMS_EPSILON)

        for oc, w_qa, s_qa in w_qa_panels:
            linear(
                x,
                w_qa,
                s_qa,
                k_tile=512,
                m_tile=128,
                output_dtype=ax.bf16,
                r=q[:, oc],
            )
        publish(q, wait_for=())

        # BF16[64,3,D] remaining three residual streams fetched while Q/K projections run.
        ax.dsl.load(residual[owned, 1:4], r=streams[:, 1:4])
        pre, post_scale, mixing = mhc_controls(
            streams,
            hc,
            hc_scale,
            base,
            gain,
            MHC_MEAN_SCALE,
            RMS_EPSILON,
            MHC_EPSILON,
            TWO,
            logits_dtype=ax.bf16,
        )
        publish(wait_for=(q,))
        query = rmsnorm(q[owned], nq, INV_QUERY_WIDTH, RMS_EPSILON)
    else:
        num_quarters = 4
        q_local = t // num_quarters
        q_global = m // num_quarters
        x_quarters = [
            ax.dsl.create_tensor((q_global, hidden), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(num_quarters)
        ]
        q_tiles = [
            ax.dsl.create_tensor((q_global, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
            for _ in range(num_quarters)
        ]
        k_tiles = [
            ax.dsl.create_tensor((q_global, dim), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(num_quarters)
        ]
        projections = [
            (w_src, s_src, dest_tiles, slice(first, min(first + 256, w_src.shape[0])))
            for w_src, s_src, dest_tiles in ((wqa, sqa, q_tiles), (wkv, skv, k_tiles))
            for first in range(0, w_src.shape[0], 256)
        ]
        resident_panels = []
        # BF16[D] input RMSNorm weight.
        norm_weight = ax.dsl.load(norm)
        col_tile = min(1024, hidden)
        raw_slots = [ax.dsl.create_tensor((q_local, 4, hidden), ax.bf16) for _ in range(2)]
        batch_rows = []
        for q_idx in range(num_quarters):
            local_rows = slice(q_idx * q_local, (q_idx + 1) * q_local)
            global_rows = slice(q_idx * q_global + core * q_local, q_idx * q_global + (core + 1) * q_local)
            batch_rows.append((local_rows, global_rows))
            ready_rows = streams[local_rows]
            raw_rows = raw_slots[q_idx % 2]
            # FP32[16,4,4,1] previous post-mHC mixing matrix.
            weights = ax.dsl.load(prev_comb[global_rows]).reshape(q_local, 4, 4, 1)
            # FP32[16,4,1] previous post-mHC branch gains.
            gains = ax.dsl.load(prev_post[global_rows]).reshape(q_local, 4, 1)
            for left in range(0, hidden, col_tile):
                cols = slice(left, min(left + col_tile, hidden))
                # BF16[16,4,Ct] incoming residual tile.
                ax.dsl.load(residual[global_rows, :, cols], r=raw_rows[:, :, cols])
                # BF16[16,Ct] previous MoE branch tile.
                branch = ax.dsl.load(prev_branch[global_rows, cols])
                mix_streams(raw_rows[:, :, cols], branch, gains, weights, mixed_dtype=ax.bf16, r=ready_rows[:, :, cols])
            # BF16[16,4,D] updated residual streams stored immediately across quarters.
            ax.dsl.store(ready_rows, r=residual_out[global_rows])
            # FP32[16,4,1] incoming pre-mHC stream coefficients.
            coefficients = ax.dsl.load(incoming_pre[global_rows]).reshape(q_local, 4, 1)
            folded = fold_streams(ready_rows, coefficients)
            x_part = x_quarters[q_idx]
            rmsnorm(
                folded,
                norm_weight,
                INV_HIDDEN_WIDTH,
                RMS_EPSILON,
                r=x_part[core * q_local : (core + 1) * q_local],
            )
            publish(x_part)
            if q_idx == 0:
                for w_src, s_src, dest_tiles, oc in projections[core::4]:
                    # MXFP4[OC,D] and E8M0[OC,D/32] resident Q or KV projection panel loaded on first use.
                    resident_panels.append((oc, ax.dsl.load(w_src[oc]), ax.dsl.load(s_src[oc]), dest_tiles))
            for oc, w_panel, s_panel, dest_tiles in resident_panels:
                linear(x_part, w_panel, s_panel, k_tile=512, output_dtype=ax.bf16, r=dest_tiles[q_idx][:, oc])
            publish(q_tiles[q_idx], k_tiles[q_idx], wait_for=())

        pre, post_scale, mixing = mhc_controls(
            streams,
            hc,
            hc_scale,
            base,
            gain,
            MHC_MEAN_SCALE,
            RMS_EPSILON,
            MHC_EPSILON,
            TWO,
            logits_dtype=ax.bf16,
        )
        query_tile, kv_tile = q_tiles[core], k_tiles[core]
        publish(wait_for=(query_tile, kv_tile))
        kv = rmsnorm(kv_tile, nkv, INV_KV_WIDTH, RMS_EPSILON, r=kv_tile)
        query = rmsnorm(query_tile, nq, INV_QUERY_WIDTH, RMS_EPSILON, r=query_tile)

    for local_rows, global_rows in batch_rows:
        # FP32[T_b,4] next pre-mHC coefficients.
        ax.dsl.store(pre[local_rows], r=next_pre[global_rows])
        # FP32[T_b,4] attention post-mHC coefficients.
        ax.dsl.store(post_scale[local_rows], r=post[global_rows])
        # FP32[T_b,4,4] balanced Sinkhorn mixing matrix.
        ax.dsl.store(mixing[local_rows], r=comb[global_rows])

    # FP32[64,1,P,1] token rotary cosines.
    cosine = ax.dsl.load(cos[logical]).reshape(t, 1, rope_pairs, 1)
    # FP32[64,1,P,1] token rotary sines.
    raw_sine = ax.dsl.load(sin[logical]).reshape(t, 1, rope_pairs, 1)
    # FP32[64,1,P,2] signed forward rotary sines.
    sine = ax.dsl.mul(raw_sine, ROPE_SIGNS)
    rope(kv, cosine, sine, r=kv)

    # E4M3[64,V] SWA payload and U8[64,V/32] E8M0 scales.
    payload, scale = ax.dsl.quantize(kv, format=ax.mxfp8_e4m3)
    # E4M3[64,V] SWA payload stored to packet.
    ax.dsl.store(payload, r=sw[owned])
    # U8[64,V/32] SWA scales stored to packet.
    ax.dsl.store(scale, r=ss[owned])
    # BF16[64,Q] normalized query latents stored to DDR.
    ax.dsl.store(query, r=latent[owned])

    return latent, next_pre, post, comb, sw, ss, residual_out


@ax.builder(run_mode=ax.RunMode.CRUN)
def swa_finish_prefill(
    residual,
    residual_out,
    attn_pre,
    attn_post,
    attn_comb,
    latent,
    wqb,
    sqb,
    woa,
    soa,
    wob,
    sob,
    sink,
    positions,
    cos,
    sin,
    swa,
    swa_scale,
    cache_u8,
    cache_fp8,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    router,
    bias,
    valid,
    x_out,
    ids_out,
    probs_out,
    next_pre,
    post,
    comb,
    rank,
    swa_write_slots,
    swa_page_indices,
    swa_topk_lengths,
    swa_start_addr,
    swa_scale_start_addr,
):
    """Consume the rank-major SWA AllGather and produce the local MoE packet using paged SWA KV."""
    rank_rows, _, hidden = residual.shape
    core = ax.program_id(0)
    core_sl = slice(core, core + 1)
    head_dim = swa.shape[1]
    heads = sink.shape[0]
    scale_width = swa_scale.shape[1]
    core_rows = rank_rows // 4
    owned = slice(core * core_rows, (core + 1) * core_rows)
    query_rows = slice(rank * rank_rows + owned.start, rank * rank_rows + owned.stop)
    rope_pairs = cos.shape[-1]
    rotary_width = 2 * rope_pairs
    rotary_start = head_dim - rotary_width
    heads_per_group = woa.shape[-1] // head_dim
    group_count = heads // heads_per_group
    group_width = woa.shape[0] // group_count
    groups_per_core = (group_count + 3) // 4
    group_begin = min(core * groups_per_core, group_count)
    group_end = min(group_begin + groups_per_core, group_count)
    q_heads = slice(group_begin * heads_per_group, group_end * heads_per_group)
    local_heads = q_heads.stop - q_heads.start
    window_size = 128
    history_size = window_size - 1
    history_rows = slice(core * 32, min((core + 1) * 32, history_size))
    score_width = window_size + 1
    score_stride = (score_width + 15) // 16 * 16
    wave_rows = 4

    ZERO_F32 = ax.dsl.zeros((1,), ax.fp32)
    ONE_F32 = ax.dsl.ones((1,), ax.fp32)
    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    ONE_I32 = ax.dsl.ones((1,), ax.int32)
    ONE_U8 = ax.dsl.ones((1,), ax.uint8)
    ONE_BF16 = ax.dsl.ones((1,), ax.bf16)
    MASKED_LOGIT = ax.dsl.full((1,), ax.bf16, fill_value=-3e38)
    WINDOW_OFFSETS = ax.dsl.from_numpy(np.arange(window_size, dtype=np.int32))
    REV_WIN_ORDER = ax.dsl.from_numpy(np.arange(history_size, -1, -1, dtype=np.int32))
    if rank == 0:
        REV_HIST_SLICE = ax.dsl.from_numpy(
            np.arange(history_size - 1 - history_rows.start, history_size - 1 - history_rows.stop, -1, dtype=np.int32)
        )
    QUERY_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=head_dim**-0.5)
    ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)
    ROPE_INV_SIGNS = ax.dsl.from_numpy(ROPE_INVERSE_SIGNS)
    NEG_ONE_I32 = ax.dsl.full((1,), ax.int32, fill_value=-1)
    EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
    INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
    MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    TWO_F32 = ax.dsl.full((1,), ax.fp32, fill_value=2)
    ROUTE_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1.5)

    window_fp8 = ax.dsl.create_tensor((history_size + rank_rows, head_dim), swa.dtype, ax.MemoryType.SHARED_OCM)
    window_sc = ax.dsl.create_tensor((history_size + rank_rows, scale_width), swa_scale.dtype, ax.MemoryType.SHARED_OCM)
    if rank == 0:
        # E4M3[1,D] SWA payload cache tensor descriptor.
        swa_desc = make_kv_descriptor(
            swa,
            shape=swa.shape,
            strides=(head_dim, 1),
            block_shape=(1, head_dim),
            start_addr=swa_start_addr,
        )
        # U8[1,D/32] SWA scale cache tensor descriptor.
        swa_scale_desc = make_kv_descriptor(
            swa_scale,
            shape=swa_scale.shape,
            strides=(scale_width, 1),
            block_shape=(1, scale_width),
            start_addr=swa_scale_start_addr,
        )
        # I32[127] newest-first historical paged SWA slots before rank 0 token 0.
        hist_rev = ax.dsl.load(swa_page_indices[:1, 1:window_size]).reshape(history_size)
        # I32[H] chronological historical SWA slots owned by this core.
        hist_slots = ax.dsl.index_select(hist_rev, REV_HIST_SLICE, dim=0)
        # I32[H] nonnegative address-safe historical SWA slots.
        safe_hist = ax.dsl.maximum(hist_slots, ZERO_I32)
        # I32[H] negative-slot indicator for historical prefix.
        hist_clip = ax.dsl.clip(hist_slots, min=-1, max=0)
        # U8[H,1] valid historical slot mask clearing negative sentinel rows.
        hist_mask = ax.dsl.add(hist_clip, ONE_I32, output_dtype=ax.uint8).reshape(-1, 1)
        publish(swa, swa_scale)
        # E4M3[H,D] historical SWA payload gathered via 1D vector tensor descriptor.
        hist_kv = swa_desc.load((safe_hist, 0))
        # U8[H,D/32] historical SWA scales gathered via 1D vector tensor descriptor.
        hist_sc = swa_scale_desc.load((safe_hist, 0))
        publish(swa, swa_scale, wait_for=())
        # U8[H,D] masked historical SWA payload written into SHARED_OCM.
        ax.dsl.mul(hist_kv.view(ax.uint8), hist_mask, output_dtype=ax.uint8, r=window_fp8.view(ax.uint8)[history_rows])
        # U8[H,D/32] masked historical SWA scales written into SHARED_OCM.
        ax.dsl.mul(hist_sc, hist_mask, output_dtype=ax.uint8, r=window_sc[history_rows])

    packet_rows = slice(core * rank_rows, (core + 1) * rank_rows)
    packet_row = slice(core, core + 1)
    values_end = rank_rows * head_dim
    swa_payload = slice(0, values_end)
    swa_exponents = slice(values_end, values_end + rank_rows * scale_width)
    # E4M3[M,D] gathered SWA payload packet for peer core.
    packet_kv = ax.dsl.load(cache_fp8[packet_row, swa_payload].reshape(rank_rows, head_dim))
    # U8[M,D/32] gathered SWA scale packet for peer core.
    packet_scale = ax.dsl.load(cache_u8[packet_row, swa_exponents].reshape(rank_rows, scale_width))
    window_start = rank * rank_rows - history_size
    begin = max(packet_rows.start, window_start)
    end = min(packet_rows.stop, (rank + 1) * rank_rows)
    if begin < end:
        packet_slice = slice(begin - packet_rows.start, end - packet_rows.start)
        dest_rows = slice(begin - window_start, end - window_start)
        # E4M3[L,D] live SWA payload slice moved into SHARED_OCM.
        ax.dsl.move(packet_kv[packet_slice], r=window_fp8[dest_rows])
        # U8[L,D/32] live SWA scale slice moved into SHARED_OCM.
        ax.dsl.move(packet_scale[packet_slice], r=window_sc[dest_rows])

    q_latent = ax.dsl.create_tensor(latent.shape, ax.bf16, ax.MemoryType.SHARED_OCM)
    query_cos = ax.dsl.create_tensor((rank_rows, 1, rope_pairs, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    query_sin = ax.dsl.create_tensor((rank_rows, 1, rope_pairs, 2), ax.fp32, ax.MemoryType.SHARED_OCM)
    # BF16[T,Q] owned query latents loaded into SHARED_OCM.
    ax.dsl.load(latent[owned], r=q_latent[owned])
    # FP32[T,1,P,1] owned query cosines.
    local_cos = ax.dsl.load(cos[query_rows]).reshape(core_rows, 1, rope_pairs, 1)
    # FP32[T,1,P,1] owned query cosines loaded into SHARED_OCM.
    ax.dsl.load(cos[query_rows].reshape(core_rows, 1, rope_pairs, 1), r=query_cos[owned])
    # FP32[T,1,P,1] owned query sines.
    sine = ax.dsl.load(sin[query_rows]).reshape(core_rows, 1, rope_pairs, 1)
    # FP32[T,1,P,2] forward rotary sines in SHARED_OCM.
    ax.dsl.mul(sine, ROPE_SIGNS, output_dtype=ax.fp32, r=query_sin[owned])
    # FP32[T,1,P,2] owned inverse rotary sines.
    local_inv_sin = ax.dsl.mul(sine, ROPE_INV_SIGNS, output_dtype=ax.fp32)
    publish(window_fp8, window_sc, q_latent, query_cos, query_sin)

    # I32[M] destination SWA ring slots for peer core.
    slots_to_write = ax.dsl.load(swa_write_slots[packet_rows])
    # E4M3[SW,D] updated SWA payload ring.
    ax.dsl.select_scatter(packet_kv, slots_to_write, dim=0, r=swa)
    # U8[SW,D/32] updated SWA scale ring.
    ax.dsl.select_scatter(packet_scale, slots_to_write, dim=0, r=swa_scale)

    num_local_groups = group_end - group_begin
    group_shards = [
        ax.dsl.create_tensor((rank_rows, heads_per_group, head_dim), ax.bf16) for _ in range(num_local_groups)
    ]
    if local_heads:
        q_latent_local = ax.dsl.create_tensor(latent.shape, ax.bf16)
        q_cos_local = ax.dsl.create_tensor((rank_rows, 1, rope_pairs, 1), ax.fp32)
        q_sin_local = ax.dsl.create_tensor((rank_rows, 1, rope_pairs, 2), ax.fp32)
        # BF16[M,Q] local copy of query latents to avoid 4-core SHARED_OCM contention during WqB.
        ax.dsl.move(q_latent, r=q_latent_local)
        # FP32[M,1,P,1] local copy of forward rotary cosines.
        ax.dsl.move(query_cos, r=q_cos_local)
        # FP32[M,1,P,2] local copy of forward rotary sines.
        ax.dsl.move(query_sin, r=q_sin_local)
        first_oc = slice(q_heads.start * head_dim, (q_heads.start + 1) * head_dim)
        # MXFP4[D,Q] and E8M0[D,Q/32] initial single-head WqB weights.
        next_qb_w, next_qb_s = ax.dsl.load(wqb[first_oc]), ax.dsl.load(sqb[first_oc])
        for h_idx in range(local_heads):
            w_qb, s_qb = next_qb_w, next_qb_s
            if h_idx + 1 < local_heads:
                n_oc = slice((q_heads.start + h_idx + 1) * head_dim, (q_heads.start + h_idx + 2) * head_dim)
                # MXFP4[D,Q] and E8M0[D,Q/32] prefetched single-head WqB weights.
                next_qb_w, next_qb_s = ax.dsl.load(wqb[n_oc]), ax.dsl.load(sqb[n_oc])
            proj = linear(
                q_latent_local,
                w_qb,
                s_qb,
                k_tile=640,
                m_tile=rank_rows // 2,
                output_dtype=ax.bf16,
            ).reshape(rank_rows, 1, head_dim)
            g_idx = h_idx // heads_per_group
            g_off = h_idx - g_idx * heads_per_group
            for first in (0, rank_rows // 2):
                m_rows = slice(first, first + rank_rows // 2)
                dst = group_shards[g_idx][m_rows, g_off : g_off + 1]
                # BF16[128,1,D-2P] scaled non-rotary query channels.
                ax.dsl.mul(
                    proj[m_rows, :, :rotary_start],
                    QUERY_SCALE,
                    output_dtype=ax.bf16,
                    r=dst[..., :rotary_start],
                )
                # BF16[128,1,2P] contiguous scaled rotary query channels freeing proj before RoPE.
                rot_q = ax.dsl.mul(proj[m_rows, :, rotary_start:], QUERY_SCALE, output_dtype=ax.bf16)
                rope(
                    rot_q,
                    q_cos_local[m_rows],
                    q_sin_local[m_rows],
                    r=dst[..., rotary_start:],
                )

    # BF16[H] per-head attention sink logits.
    sinks = load_sink_bf16(sink)
    # I32[T,128] newest-first paged SWA slot IDs for owned queries.
    swa_ids = ax.dsl.load(swa_page_indices[query_rows, :window_size])
    # I32[T,1] allowed SWA window lengths for owned queries.
    swa_lengths = ax.dsl.load(swa_topk_lengths[query_rows]).reshape(core_rows, 1)
    # U8[T,128] positive remaining length per SWA lane.
    swa_rem = ax.dsl.sub(swa_lengths, WINDOW_OFFSETS, output_dtype=ax.uint8)
    # U8[T,128] host-allowed SWA window mask.
    usable = ax.dsl.minimum(swa_rem, ONE_U8)
    # I32[T,128] negative-slot indicator.
    swa_clip = ax.dsl.clip(swa_ids, min=-1, max=0)
    # U8[T,128] nonnegative SWA slot mask.
    present = ax.dsl.add(swa_clip, ONE_I32, output_dtype=ax.uint8)
    # U8[T,128] newest-first valid SWA mask.
    valid_rev = ax.dsl.minimum(present, usable)
    # U8[T,128] chronological oldest-first valid SWA mask aligned with local_w_fp8.
    ring_mask = ax.dsl.index_select(valid_rev, REV_WIN_ORDER, dim=1)
    # BF16[T,1,128] invalid window lane indicators.
    window_drop = ax.dsl.sub(ONE_BF16, ring_mask.reshape(core_rows, 1, window_size), output_dtype=ax.bf16)
    # BF16[T,1,128] additive SWA mask bias.
    key_bias = ax.dsl.mul(window_drop, MASKED_LOGIT)

    local_w_fp8 = ax.dsl.create_tensor((core_rows + history_size, head_dim), swa.dtype)
    local_w_sc = ax.dsl.create_tensor((core_rows + history_size, scale_width), swa_scale.dtype)
    # E4M3[T+127,D] local MXFP8 SWA payload window for native-precision QK.
    ax.dsl.move(window_fp8[owned.start : owned.stop + history_size], r=local_w_fp8)
    # U8[T+127,D/32] local E8M0 SWA scale window for native-precision QK.
    ax.dsl.move(window_sc[owned.start : owned.stop + history_size], r=local_w_sc)
    # BF16[T+127,D] decoded SWA values transposed once for all queries on this core.
    local_w_bf16 = ax.dsl.dequantize(local_w_fp8, local_w_sc, format=ax.mxfp8_e4m3)
    # BF16[D,T+127] shared SWA value matrix transposed once for all queries on this core.
    window_values = ax.dsl.transpose(local_w_bf16, perm=(1, 0))
    group_shards_4d = [gs.reshape(4, core_rows, heads_per_group, head_dim) for gs in group_shards]
    for offset in range(0, core_rows, wave_rows):
        wave = slice(offset, offset + wave_rows)
        exchange = ax.dsl.create_tensor((4, wave_rows, heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        for g_idx, gs_4d in enumerate(group_shards_4d):
            g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
            # BF16[4,4,Hg,D] query heads transferred to token owners.
            ax.dsl.move(gs_4d[:, wave], r=exchange[:, :, g_heads])
        publish(exchange)

        query_context = exchange[core_sl].reshape(wave_rows, heads, head_dim)
        q_local_wave = ax.dsl.create_tensor((wave_rows, heads, head_dim), ax.bf16)
        # BF16[4,H,D] local copy of wave queries to avoid SHARED_OCM read contention during QK.
        ax.dsl.move(query_context, r=q_local_wave)
        numerator = ax.dsl.create_tensor((wave_rows, heads, head_dim), ax.bf16)
        den = ax.dsl.create_tensor((wave_rows, heads, 1), ax.fp32)
        sc_bufs = []
        for token in range(wave_rows):
            local_token = offset + token
            keys_fp8 = local_w_fp8[local_token : local_token + window_size]
            keys_sc = local_w_sc[local_token : local_token + window_size].view(ax.mxe8m0)
            q_part = q_local_wave[token : token + 1].reshape(heads, head_dim)
            sc_buf = ax.dsl.create_tensor((heads, score_stride), ax.bf16)
            # BF16[H,128] additive SWA mask bias for this query.
            ax.dsl.expand(
                key_bias[local_token : local_token + 1].reshape(1, window_size),
                shape=(heads, window_size),
                r=sc_buf[:, :window_size],
            )
            # BF16[H,1] attention sink column.
            ax.dsl.expand(sinks.reshape(heads, 1), shape=(heads, 1), r=sc_buf[:, window_size:score_width])
            # BF16[H,15] masked 32-byte alignment padding lanes.
            ax.dsl.expand(
                MASKED_LOGIT,
                shape=(heads, score_stride - score_width),
                r=sc_buf[:, score_width:score_stride],
            )
            linear(q_part, keys_fp8, keys_sc, output_dtype=ax.bf16, output_add_assign=True, r=sc_buf[:, :window_size])
            sc_bufs.append(sc_buf)

        for token in range(wave_rows):
            local_token = offset + token
            sc_buf = sc_bufs[token]
            subtract_row_max(sc_buf, max_width=score_width)
            weights_bf16, _ = exp_and_sum(sc_buf[:, :score_width], sum_r=den[token : token + 1].reshape(heads))

            values = window_values[:, local_token : local_token + window_size]
            result = numerator[token : token + 1].reshape(heads, head_dim)
            linear(weights_bf16[:, :window_size], values, output_dtype=ax.bf16, r=result)

        # FP32[4,H,1] reciprocal denominators across the wave.
        reciprocal = ax.dsl.div(ONE_F32, den, output_dtype=ax.fp32)

        # BF16[4,H,D-2P] normalized non-rotary context in SHARED_OCM.
        ax.dsl.mul(
            numerator[..., :rotary_start],
            reciprocal,
            output_dtype=ax.bf16,
            r=query_context[..., :rotary_start],
        )
        # BF16[4,H,2P] normalized rotary context channels.
        rotary = ax.dsl.mul(numerator[..., rotary_start:], reciprocal, output_dtype=ax.bf16)
        rope(
            rotary,
            local_cos[wave],
            local_inv_sin[wave],
            r=query_context[..., rotary_start:],
        )
        publish(exchange)
        for g_idx, gs_4d in enumerate(group_shards_4d):
            g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
            # BF16[4,4,Hg,D] context returned to WoA head owners.
            ax.dsl.move(exchange[:, :, g_heads], r=gs_4d[:, wave])

    grouped = ax.dsl.create_tensor((rank_rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    woa_width = woa.shape[-1]
    for g_idx in range(num_local_groups):
        group = group_begin + g_idx
        group_context = group_shards[g_idx].reshape(rank_rows, woa_width)
        start = group * group_width
        stop = start + group_width
        for left in range(start, stop, 256):
            oc = slice(left, min(left + 256, stop))
            # E8M0[OCt,K/32] contiguous WoA panel scales loaded once to avoid 2D-strided 16B DDR reads.
            s_oa = ax.dsl.load(soa[oc])
            group_tile = linear(
                group_context,
                woa[oc],
                s_oa,
                k_tile=512,
                output_dtype=ax.bf16,
            )
            # BF16[M,OCt] completed WoA panel moved once to SHARED_OCM after local IC accumulation.
            ax.dsl.move(group_tile, r=grouped[:, oc])
    publish(grouped)

    hidden_shard = hidden // 4
    wob_starts = list(range(0, hidden_shard, 256))
    first_wob_oc = slice(core * hidden_shard, core * hidden_shard + min(256, hidden_shard))
    # MXFP4[OC,K] and E8M0[OC,K/32] initial WoB weight panel loaded first so WoB starts immediately.
    next_wob_w, next_wob_s = ax.dsl.load(wob[first_wob_oc]), ax.dsl.load(sob[first_wob_oc])
    # BF16[T,4,D] owned residual streams loaded in parallel with WoB Tile 0 after group_shards free LOCAL_OCM.
    streams = ax.dsl.load(residual[owned])
    # FP32[T,4,4,1] attention post-mHC mixing matrix.
    mix_coefficients = ax.dsl.load(attn_comb[owned]).reshape(core_rows, 4, 4, 1)
    # FP32[T,4,1] attention post-mHC branch scales.
    post_scale = ax.dsl.load(attn_post[owned]).reshape(core_rows, 4, 1)
    # FP32[T,4,1] MoE pre-mHC fold coefficients.
    pre_mix = ax.dsl.load(attn_pre[owned]).reshape(core_rows, 4, 1)

    experts = router.shape[0] // 4
    expert_rows = slice(core * experts, (core + 1) * experts)
    norm_ocm = None
    hc_ocm, hc_scale_ocm = None, None
    base_ocm, gain_ocm, bias_ocm, valid_ocm = None, None, None, None

    branch_tiles = []
    for tile_idx, start in enumerate(wob_starts):
        stop = min(start + 256, hidden_shard)
        tile_width = stop - start
        w_ob, s_ob = next_wob_w, next_wob_s
        if tile_idx + 1 < len(wob_starts):
            n_start = wob_starts[tile_idx + 1]
            n_stop = min(n_start + 256, hidden_shard)
            n_oc = slice(core * hidden_shard + n_start, core * hidden_shard + n_stop)
            # MXFP4[OC,K] and E8M0[OC,K/32] next WoB weight panel.
            next_wob_w, next_wob_s = ax.dsl.load(wob[n_oc]), ax.dsl.load(sob[n_oc])
        else:
            # BF16[D] MoE RMSNorm weight preloaded during final WoB tile.
            norm_ocm = ax.dsl.load(norm)
            # MXFP4[24,4D] and E8M0[24,4D/32] mHC projection weights.
            hc_ocm, hc_scale_ocm = preload_mhc_finish_weights(hc, hc_scale)
            # FP32[24] mHC bias, FP32[3] mHC gain, and FP32[E] router selection bias.
            base_ocm, gain_ocm, bias_ocm = ax.dsl.load(base), ax.dsl.load(gain), ax.dsl.load(bias)
            # U8[T,1] token validity flags.
            valid_ocm = ax.dsl.load(valid[query_rows]).reshape(core_rows, 1)

        branch_tile = ax.dsl.create_tensor((4, rank_rows, tile_width), ax.bf16, ax.MemoryType.SHARED_OCM)
        branch_local = linear(
            grouped,
            w_ob,
            s_ob,
            k_tile=512,
            output_dtype=ax.bf16,
        )
        # BF16[M,OCt] completed WoB panel moved once to SHARED_OCM after local K accumulation.
        ax.dsl.move(branch_local, r=branch_tile[core_sl].reshape(rank_rows, tile_width))
        publish(branch_tile, wait_for=())
        branch_tiles.append((start, stop, tile_width, branch_tile))

        if tile_idx > 0:
            p_start, p_stop, p_width, prev_tile = branch_tiles[tile_idx - 1]
            publish(wait_for=(prev_tile,))
            for peer in range(4):
                columns = slice(peer * hidden_shard + p_start, peer * hidden_shard + p_stop)
                partial = prev_tile[peer : peer + 1, owned].reshape(core_rows, p_width)
                mix_streams(
                    streams[:, :, columns],
                    partial,
                    post_scale,
                    mix_coefficients,
                    mixed_dtype=ax.bf16,
                    r=streams[:, :, columns],
                )

    p_start, p_stop, p_width, last_tile = branch_tiles[-1]
    publish(wait_for=(last_tile,))
    for peer in range(4):
        columns = slice(peer * hidden_shard + p_start, peer * hidden_shard + p_stop)
        partial = last_tile[peer : peer + 1, owned].reshape(core_rows, p_width)
        mix_streams(
            streams[:, :, columns],
            partial,
            post_scale,
            mix_coefficients,
            mixed_dtype=ax.bf16,
            r=streams[:, :, columns],
        )

    # BF16[E/4,D] owned expert shard router weights loaded first so Router starts immediately after sync_all.
    router_weight = ax.dsl.load(router[expert_rows])
    # BF16[T,4,D] updated residual streams stored on idle SDMA during fold, RMSNorm, and Router.
    ax.dsl.store(streams, r=residual_out[owned])

    flat_streams = streams.reshape(core_rows, 4 * hidden)
    hc_parts = project_mhc_finish_streams(flat_streams, hc, hc_ocm, hc_scale_ocm, hidden)
    folded = fold_streams(streams, pre_mix)
    x_shared = ax.dsl.create_tensor((rank_rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    rmsnorm(folded, norm_ocm, INV_HIDDEN_WIDTH, EPSILON, r=x_shared[owned])
    publish(x_shared)
    ax.parallel.sync_all()

    # FP32[M,E/4] pre-zeroed router logits so all K-tiles accumulate concurrently across CONV engines.
    logits = ax.dsl.expand(ZERO_F32, shape=(rank_rows, experts))
    linear(x_shared, router_weight, k_tile=640, output_dtype=ax.fp32, output_add_assign=True, r=logits)
    # FP32[T,24] pairwise mHC projection sum for streams 0 and 1 overlapped with router CONV.
    hc_pair_01 = ax.dsl.add(hc_parts[0], hc_parts[1], output_dtype=ax.fp32)
    # FP32[T,24] pairwise mHC projection sum for streams 2 and 3 overlapped with router CONV.
    hc_pair_23 = ax.dsl.add(hc_parts[2], hc_parts[3], output_dtype=ax.fp32)
    # FP32[T,24] summed four-stream mHC control logits.
    hc_logits = ax.dsl.add(hc_pair_01, hc_pair_23, output_dtype=ax.fp32)
    # FP32[T,4D] squared stream activations kept after sync_all so they overlap router CONV instead of RMSNorm.
    hc_squares = ax.dsl.mul(flat_streams, flat_streams, output_dtype=ax.fp32)
    # FP32[T,1] sum of squares across all four residual streams.
    hc_square_sum = ax.dsl.sum(hc_squares, dim=-1, keepdim=True)
    pre, coef, balanced = mhc_from_logits(
        hc_logits, hc_square_sum, base_ocm, gain_ocm, MHC_MEAN_SCALE, EPSILON, MHC_EPSILON, TWO_F32
    )
    # FP32[T,4] next pre-mHC coefficients stored to DDR.
    ax.dsl.store(pre, r=next_pre[owned])
    scores_shared = ax.dsl.create_tensor((rank_rows, 4 * experts), ax.fp32, ax.MemoryType.SHARED_OCM)
    sqrt_softplus(logits, r=scores_shared[:, core * experts : (core + 1) * experts])
    publish(scores_shared)

    unbiased = scores_shared[owned]
    # FP32[T,E] biased selection scores.
    biased = ax.dsl.add(unbiased, bias_ocm)
    # FP32[T,6] top-6 biased scores and I32[T,6] selected expert IDs.
    _, ids = ax.dsl.topk(biased, k=EXPERTS_PER_TOKEN)
    # FP32[T,6] gathered unbiased weights for selected experts.
    weights = ax.dsl.gather(unbiased, ids, dim=1)
    weights = normalize_sum(weights, EPSILON, dim=1)
    # FP32[T,6] scaled route probabilities.
    weights = ax.dsl.mul(weights, ROUTE_SCALE)
    # I32[T,6] valid expert IDs or -1 sentinel for padded tokens.
    ax.dsl.where(valid_ocm, ids, NEG_ONE_I32, r=ids)

    # BF16[T,D] normalized MoE input stored to DDR.
    ax.dsl.store(x_shared[owned], r=x_out[owned])

    # I32[T,6] expert IDs stored to DDR.
    ax.dsl.store(ids, r=ids_out[owned])
    # FP32[T,6] route probabilities stored to DDR.
    ax.dsl.store(weights, r=probs_out[owned])
    # FP32[T,4] MoE post-mHC coefficients stored to DDR.
    ax.dsl.store(coef, r=post[owned])
    # FP32[T,4,4] MoE Sinkhorn mixing matrix stored to DDR.
    ax.dsl.store(balanced, r=comb[owned])
    return residual_out, x_out, ids_out, probs_out, next_pre, post, comb


@ax.builder(run_mode=ax.RunMode.CRUN)
def swa_prepare_tp_verify(
    residual,
    incoming_pre,
    prev_branch,
    prev_post,
    prev_comb,
    residual_out,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    wqa,
    sqa,
    nq,
    wkv,
    skv,
    nkv,
    cos,
    sin,
    q_latent,
    next_pre,
    post,
    comb,
    sw,
    ss,
    rank,
):
    """Prepare owner tokens and write SWA KV plus normalized q_latent directly into attn_send."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    if m == 1:
        owns_rows = core == 0
        owns_kv = core == 1
        owns_mhc = core == 2
        mhc_rows = slice(0, 1)
    elif m == 2:
        owns_rows = core == 0
        owns_kv = core == 1
        owns_mhc = core in (2, 3)
        mhc_rows = slice(core - 2, core - 1)
    else:
        mhc_start = core * m // 4
        mhc_stop = (core + 1) * m // 4
        owns_mhc = mhc_stop > mhc_start
        owns_rows = owns_mhc
        owns_kv = owns_mhc
        mhc_rows = slice(mhc_start, mhc_stop)
    owned = slice(0, m) if m <= 2 else mhc_rows
    logical = slice(rank * m + owned.start, rank * m + owned.stop)
    owned_len = owned.stop - owned.start
    packet_row = slice(core, core + 1)
    dim = wkv.shape[0]
    rope_pairs = cos.shape[-1]
    cols = slice(core * (hidden // 4), (core + 1) * (hidden // 4))
    ic = slice(core * hidden, (core + 1) * hidden)
    q_width = wqa.shape[0] // 4
    q_cols = slice(core * q_width, (core + 1) * q_width)
    kv_width = dim // 4
    kv_cols = slice(core * kv_width, (core + 1) * kv_width)

    RMS_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    if owns_rows:
        INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
        INV_QUERY_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wqa.shape[0])
    if owns_mhc:
        TWO = ax.dsl.full((1,), ax.fp32, fill_value=2)
        MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
        MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    if owns_kv:
        INV_KV_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / dim)
        ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)

    streams = ax.dsl.create_tensor(residual.shape, ax.bf16, ax.MemoryType.SHARED_OCM)
    x = ax.dsl.create_tensor((m, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    if incoming_pre is None:
        # BF16[M,4,D/4] initial residual shard loaded into SHARED_OCM.
        ax.dsl.load(residual[:, :, cols], r=streams[:, :, cols])
        if owns_rows and m == 2:
            # BF16[M,D] stream-0 input rows loaded into compact OCM.
            folded = ax.dsl.load(residual[:, :1, :]).reshape(m, hidden)
    else:
        # BF16[M,4,D/4] incoming residual shard.
        old = ax.dsl.load(residual[:, :, cols])
        # BF16[M,D/4] previous MoE branch shard.
        branch = ax.dsl.load(prev_branch[:, cols])
        # FP32[M,4,4,1] previous post-mHC Sinkhorn matrix.
        weights = ax.dsl.load(prev_comb).reshape(m, 4, 4, 1)
        # FP32[M,4,1] previous post-mHC branch scales.
        gains = ax.dsl.load(prev_post).reshape(m, 4, 1)
    if owns_rows:
        # BF16[D] attention RMSNorm weights preloaded before heavy projection weights.
        norm_ocm = ax.dsl.load(norm)
        if incoming_pre is not None:
            # FP32[Mo,4,1] incoming pre-mHC stream coefficients.
            coefficients = ax.dsl.load(incoming_pre[owned]).reshape(owned_len, 4, 1)
        # BF16[Q] query RMSNorm weights preloaded ahead of WqA.
        nq_ocm = ax.dsl.load(nq)
    if owns_mhc:
        # FP32[24] attention mHC biases.
        base_ocm = ax.dsl.load(base)
        # FP32[3] attention mHC gains.
        gain_ocm = ax.dsl.load(gain)
    if owns_kv:
        # BF16[V] KV RMSNorm weights loaded ahead of Wkv.
        nkv_ocm = ax.dsl.load(nkv)
        # FP32[Mo,1,P,1] token rotary cosines.
        cosine = ax.dsl.load(cos[logical]).reshape(owned_len, 1, rope_pairs, 1)
        # FP32[Mo,1,P,1] token rotary sines.
        raw_sine = ax.dsl.load(sin[logical]).reshape(owned_len, 1, rope_pairs, 1)

    # MXFP4[24,D/2] contiguous single-stream mHC weight shard preloaded ahead of barrier.
    hc_w = ax.dsl.load(hc[:, ic])
    # E8M0[24,D/32] contiguous single-stream mHC scale shard preloaded ahead of barrier.
    hc_s = load_mhc_scale_shard(hc_scale, ic)
    if incoming_pre is not None:
        mix_streams(old, branch, gains, weights, mixed_dtype=ax.bf16, r=streams[:, :, cols])
        # BF16[M,4,D/4] updated residual shard stored on WDMA concurrently with weight RDMA.
        ax.dsl.store(streams[:, :, cols], r=residual_out[:, :, cols])
    publish(streams)

    # MXFP4[V/4,D/2] contiguous SWA KV weight shard preloaded during mHC and RMSNorm.
    wkv_local = ax.dsl.load(wkv[kv_cols])
    # E8M0[V/4,D/32] contiguous SWA KV scale shard preloaded during mHC and RMSNorm.
    skv_local = ax.dsl.load(skv[kv_cols])
    mhc_part = ax.dsl.create_tensor((4, m, 24), ax.bf16, ax.MemoryType.SHARED_OCM)
    square_part = ax.dsl.create_tensor((4, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    stream_rows = streams.reshape(m, 4 * hidden)[:, ic]
    linear(
        stream_rows,
        hc_w,
        hc_s,
        k_tile=1024,
        output_dtype=ax.bf16,
        r=mhc_part[packet_row].reshape(m, 24),
    )
    # FP32[M,D] squared stream activations.
    squares = ax.dsl.mul(stream_rows, stream_rows, output_dtype=ax.fp32)
    # FP32[M,1] sum of squares for this stream.
    ax.dsl.sum(squares, dim=-1, keepdim=True, output_dtype=ax.fp32, r=square_part[packet_row].reshape(m, 1))
    if owns_rows:
        if incoming_pre is None:
            if m == 1:
                folded = streams[:1, :1].reshape(1, hidden)
            elif m > 2:
                folded = ax.dsl.create_tensor((owned_len, hidden), ax.bf16)
                # BF16[Mo,1,D] stream-0 input rows copied from SHARED_OCM for sharded RMSNorm.
                ax.dsl.move(streams[owned, :1], r=folded.reshape(owned_len, 1, hidden))
        else:
            folded = fold_streams(streams[owned], coefficients)
        rmsnorm(folded, norm_ocm, INV_HIDDEN_WIDTH, RMS_EPSILON, r=x[owned])
    publish(x, mhc_part, square_part)

    # E8M0[Q/4,D/32] contiguous WqA scale shard preloaded during Wkv CONV avoiding 24B strided scale loads.
    sqa_local = ax.dsl.load(sqa[q_cols])
    q_half = q_width // 2
    split_wqa = q_width >= 128 and q_half % 32 == 0
    if split_wqa:
        q_a = slice(q_cols.start, q_cols.start + q_half)
        q_b = slice(q_cols.start + q_half, q_cols.stop)
        # MXFP4[Q/8,D/2] leading contiguous WqA weight panel preloaded during Wkv CONV.
        wqa_a = ax.dsl.load(wqa[q_a])
    k = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    linear(x, wkv_local, skv_local, k_tile=1280, output_dtype=ax.bf16, r=k[:, kv_cols])
    publish(k)

    q = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    if split_wqa:
        # MXFP4[Q/8,D/2] trailing contiguous WqA weight panel overlapped with leading WqA compute.
        wqa_b = ax.dsl.load(wqa[q_b])
        linear(x, wqa_a, sqa_local[:q_half], k_tile=1280, output_dtype=ax.bf16, r=q[:, q_a])
        linear(x, wqa_b, sqa_local[q_half:], k_tile=1280, output_dtype=ax.bf16, r=q[:, q_b])
    else:
        linear(x, wqa[q_cols], sqa_local, k_tile=1280, output_dtype=ax.bf16, r=q[:, q_cols])
    if owns_kv:
        # FP32[M,1,P,2] signed forward rotary sines.
        sine = ax.dsl.mul(raw_sine, ROPE_SIGNS)
        kv = rmsnorm(k[owned], nkv_ocm, INV_KV_WIDTH, RMS_EPSILON)
        rope(kv, cosine, sine, r=kv)
        # E4M3[M,V] SWA payload and U8[M,V/32] E8M0 scales overlapped with WqA RDMA.
        payload, scale = ax.dsl.quantize(kv, format=ax.mxfp8_e4m3)
        # E4M3[M,V] SWA payload stored into attn_send packet concurrently with WqA.
        ax.dsl.store(payload, r=sw[owned])
        # U8[M,V/32] SWA scales stored into attn_send packet concurrently with WqA.
        ax.dsl.store(scale, r=ss[owned])
    if owns_mhc:
        pre, post_scale, mixing = mhc_from_partials(
            mhc_part[:, mhc_rows],
            square_part[:, mhc_rows],
            base_ocm,
            gain_ocm,
            MHC_MEAN_SCALE,
            RMS_EPSILON,
            MHC_EPSILON,
            TWO,
        )
        # FP32[Mt,4] next pre-mHC coefficients stored to DDR concurrently with WqA.
        ax.dsl.store(pre, r=next_pre[mhc_rows])
        # FP32[Mt,4] attention post-mHC coefficients stored to DDR concurrently with WqA.
        ax.dsl.store(post_scale, r=post[mhc_rows])
        # FP32[Mt,4,4] attention balanced Sinkhorn matrix stored to DDR concurrently with WqA.
        ax.dsl.store(mixing, r=comb[mhc_rows])
    publish(q)

    if owns_rows:
        query = rmsnorm(q[owned], nq_ocm, INV_QUERY_WIDTH, RMS_EPSILON)
        # BF16[M,Q] normalized query latents stored directly into attn_send packet.
        ax.dsl.store(query, r=q_latent[owned])

    return q_latent, next_pre, post, comb, sw, ss, residual_out


@ax.builder(run_mode=ax.RunMode.CRUN)
def swa_core_tp_verify(
    wqb,
    sqb,
    woa,
    soa,
    wob,
    sob,
    sink,
    positions,
    cos,
    sin,
    swa,
    swa_scale,
    cache_u8,
    cache_fp8,
    cache_bf16,
    attn_partial,
    rank,
    swa_page_indices,
    swa_topk_lengths,
    swa_out_cache_loc,
    swa_start_addr,
    swa_scale_start_addr,
    req_rows=None,
):
    """Run TP4 16-head / 2-group paged SWA attention across all 4*M verification tokens."""
    rows, hidden = attn_partial.shape
    m = rows // 4
    core = ax.program_id(0)
    dim = swa.shape[1]
    heads_r = sink.shape[0]
    local_heads = heads_r // 4
    head = slice(core * local_heads, (core + 1) * local_heads)
    qb_rank_offset = rank * (heads_r * dim) if wqb.shape[-2] > heads_r * dim else 0
    q_cols = slice(qb_rank_offset + head.start * dim, qb_rank_offset + head.stop * dim)
    q_dim = wqb.shape[-1] * (wqb.shape[0] if len(wqb.shape) == 3 else 1)

    heads_per_group = woa.shape[-1] // dim
    local_groups = heads_r // heads_per_group
    group_width = woa.shape[0] // local_groups
    woa_stride = (woa.shape[0] + 3) // 4
    own_start = core * woa_stride
    own_stop = min((core + 1) * woa_stride, woa.shape[0])
    group_begin = own_start // group_width
    group_end = (own_stop + group_width - 1) // group_width

    hidden_shard = hidden // 4
    oc_cols = slice(core * hidden_shard, (core + 1) * hidden_shard)
    window_size = 128
    history_size = window_size - 1
    packet_row = slice(core, core + 1)
    seg = slice(core * m, (core + 1) * m)
    history_rows = slice(core * 32, min((core + 1) * 32, history_size))

    if req_rows is None and rows in (4, 8):
        req_rows = rows
    wob_two_blocks = len(wob.shape) == 3 and wob.shape[0] == 2 and hidden_shard == 1280
    # E4M3[1,D] SWA payload cache tensor descriptor.
    swa_desc = make_kv_descriptor(
        swa,
        shape=swa.shape,
        strides=(dim, 1),
        block_shape=(1, dim),
        start_addr=swa_start_addr,
    )
    # U8[1,D/32] SWA scale cache tensor descriptor.
    swa_scale_desc = make_kv_descriptor(
        swa_scale,
        shape=swa_scale.shape,
        strides=(dim // 32, 1),
        block_shape=(1, dim // 32),
        start_addr=swa_scale_start_addr,
    )

    sw_width = m * dim
    ss_width = m * (dim // 32)
    q_bf16_start = (sw_width + ss_width + 1) // 2
    q_bf16_stop = q_bf16_start + m * q_dim
    m_req = req_rows // 4
    batch = m // m_req
    req_win_live = history_size + req_rows
    req_win_total = (req_win_live + 15) // 16 * 16
    req_score_width = req_win_total + 1
    req_norm_width = (req_score_width + 15) // 16 * 16
    req_score_stride = (req_score_width + 31) // 32 * 32
    req_qk_oc_tile = ((req_win_total + 3) // 4 + 15) // 16 * 16

    off_rev = 56
    off_dist = off_rev + ((history_size + 7) // 8) * 8
    c_i32_len = off_dist + ((history_size + 7) // 8) * 8
    c_i32_np = np.zeros(c_i32_len, dtype=np.int32)
    c_i32_np[0] = 0
    c_i32_np[8] = 1
    c_i32_np[24] = np.array([dim**-0.5], dtype=np.float32).view(np.int32)[0]
    c_i32_np[32:34] = ROPE_FORWARD_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[40:42] = ROPE_INVERSE_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[off_rev : off_rev + history_size] = np.arange(history_size - 1, -1, -1, dtype=np.int32)
    c_i32_np[off_dist : off_dist + history_size] = np.arange(history_size - 1, -1, -1, dtype=np.int32)

    band_np = np.zeros((req_rows, req_win_total), dtype=np.float32)
    for r_i in range(req_rows):
        band_np[r_i, r_i : r_i + window_size] = 1.0
    band_u16 = (band_np.view(np.uint32) >> 16).astype(np.uint16).reshape(-1)
    c_bf16_np = np.zeros(48 + len(band_u16), dtype=np.uint16)
    c_bf16_np[0] = 0x0000
    c_bf16_np[16] = 0x3F80
    c_bf16_np[32] = (np.array([-3e38], dtype=np.float32).view(np.uint32)[0] >> 16) & 0xFFFF
    c_bf16_np[48:] = band_u16

    # I32[C_i32] packed 32B-aligned int32/fp32 constants loaded in one contiguous SDMA burst.
    CONST_I32 = ax.dsl.from_numpy(c_i32_np)
    # I16[C_bf16] packed 32B-aligned bf16 constants and causal band mask loaded in one burst.
    CONST_BF16 = ax.dsl.from_numpy(c_bf16_np.view(np.int16))
    ZERO_U8 = ax.dsl.zeros((1,), ax.uint8)
    ONE_U8 = ax.dsl.ones((1,), ax.uint8)
    ZERO_I32 = CONST_I32[0:1]
    ONE_I32 = CONST_I32[8:9]
    QUERY_SCALE = CONST_I32[24:25].view(ax.fp32)
    ROPE_SIGNS = CONST_I32[32:34].view(ax.fp32).reshape(1, 1, 1, 2)
    ROPE_INV_SIGNS = CONST_I32[40:42].view(ax.fp32).reshape(1, 1, 1, 2)
    REV_HIST_ORDER = CONST_I32[off_rev : off_rev + history_size]
    REV_HIST_DIST = CONST_I32[off_dist : off_dist + history_size]
    ZERO_BF16 = CONST_BF16[0:1].view(ax.bf16)
    ONE_BF16 = CONST_BF16[16:17].view(ax.bf16)
    MASKED_LOGIT = CONST_BF16[32:33].view(ax.bf16)
    BAND_MASK = CONST_BF16[48:].view(ax.bf16).reshape(req_rows, req_win_total)

    q_shared = ax.dsl.create_tensor((rows, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    # BF16[M,Q] peer normalized query latents loaded into SHARED_OCM.
    ax.dsl.load(cache_bf16[packet_row, q_bf16_start:q_bf16_stop].reshape(m, q_dim), r=q_shared[seg])
    sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
    sh_cos = ax.dsl.create_tensor((rows, 1, cos.shape[-1], 1), cos.dtype, ax.MemoryType.SHARED_OCM)
    sh_sin = ax.dsl.create_tensor((rows, 1, sin.shape[-1], 1), sin.dtype, ax.MemoryType.SHARED_OCM)
    page_rows = 1 if batch == 1 else m
    sh_swa_pages = ax.dsl.create_tensor((page_rows, window_size), swa_page_indices.dtype, ax.MemoryType.SHARED_OCM)
    sh_swa_lens = ax.dsl.create_tensor((page_rows,), swa_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
    meta_pub = [q_shared, sh_sinks, sh_cos, sh_sin, sh_swa_pages, sh_swa_lens]
    if batch > 1:
        sh_sw = ax.dsl.create_tensor((rows, dim), swa.dtype, ax.MemoryType.SHARED_OCM)
        sh_ss = ax.dsl.create_tensor((rows, dim // 32), swa_scale.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub.extend((sh_sw, sh_ss))
    if core == 0:
        # BF16[Hr] rank attention sink logits loaded once by Core 0 into SHARED_OCM.
        load_sink_bf16(sink, r=sh_sinks)
    elif core == 1:
        # FP32[T,1,P,1] rotary cosines loaded once by Core 1 into SHARED_OCM.
        ax.dsl.load(cos.reshape(rows, 1, -1, 1), r=sh_cos)
    elif core == 2:
        # FP32[T,1,P,1] rotary sines loaded once by Core 2 into SHARED_OCM.
        ax.dsl.load(sin.reshape(rows, 1, -1, 1), r=sh_sin)
    else:
        # I32[Pr,128] rank-0 first-step paged SWA slot IDs loaded once by Core 3 into SHARED_OCM.
        ax.dsl.load(swa_page_indices[:page_rows, :window_size], r=sh_swa_pages)
        # I32[Pr] rank-0 first-step SWA window lengths loaded once by Core 3 into SHARED_OCM.
        ax.dsl.load(swa_topk_lengths[:page_rows], r=sh_swa_lens)
    # U8[M*(D+D/32)] peer SWA payload and scales unpacked into LOCAL_OCM in one contiguous burst.
    sw_pkt = ax.dsl.load(cache_u8[packet_row, : sw_width + ss_width]).reshape(-1)
    sw = sw_pkt[:sw_width].view(cache_fp8.dtype).reshape(m, dim)
    ss = sw_pkt[sw_width:].reshape(m, dim // 32)
    if batch > 1:
        # U8[M,D] peer SWA payload staged into SHARED_OCM for zero-DDR reuse across T_req queries.
        ax.dsl.add(sw.view(ax.uint8), ZERO_U8, r=sh_sw.view(ax.uint8)[seg])
        # U8[M,D/32] peer SWA scales staged into SHARED_OCM for zero-DDR reuse across T_req queries.
        ax.dsl.add(ss, ZERO_U8, r=sh_ss[seg])
    publish(*meta_pub, wait_for=())

    qb_panels = []
    if len(wqb.shape) == 3:
        ic_tile = q_dim // wqb.shape[0]
        s_blks = []
        for ic_block in range(wqb.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # E8M0[OCc,Kb/32] owned 4-head WqB IC-block scales preloaded ahead of weight streaming.
            s_blks.append(ax.dsl.load(sqb[b_sl, q_cols, :]).reshape(local_heads * dim, sqb.shape[-1]))
        for ic_block in range(wqb.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # MXFP4[OCc,Kb/2] owned 4-head WqB IC-block weights streamed into LOCAL_OCM.
            w_blk = ax.dsl.load(wqb[b_sl, q_cols, :]).reshape(local_heads * dim, wqb.shape[-1])
            qb_panels.append((slice(ic_block * ic_tile, (ic_block + 1) * ic_tile), w_blk, s_blks[ic_block]))
    else:
        # MXFP4[OCc,Q/2] owned 4-head WqB weights streamed into LOCAL_OCM.
        w_blk = ax.dsl.load(wqb[q_cols])
        # E8M0[OCc,Q/32] owned 4-head WqB scales streamed into LOCAL_OCM.
        s_blk = ax.dsl.load(sqb[q_cols])
        qb_panels.append((slice(0, q_dim), w_blk, s_blk))
    publish(wait_for=meta_pub)

    # FP32[T,1,P,2] signed forward rotary sines.
    signed_sine = ax.dsl.mul(sh_sin, ROPE_SIGNS, output_dtype=ax.fp32)
    # FP32[T,1,P,2] signed inverse rotary sines.
    inverse_sine = ax.dsl.mul(sh_sin, ROPE_INV_SIGNS, output_dtype=ax.fp32)
    q_local = ax.dsl.create_tensor((rows, local_heads * dim), ax.bf16)
    qb_oc_tile = 512 if (local_heads * dim) >= 2048 else 256
    for ic_idx, (k_sl, w_blk, s_blk) in enumerate(qb_panels):
        linear(
            q_shared[:, k_sl],
            w_blk,
            s_blk,
            oc_tile=qb_oc_tile,
            k_tile=640 if len(qb_panels) == 1 and q_dim > 640 else None,
            output_dtype=ax.bf16,
            output_add_assign=ic_idx != 0,
            r=q_local,
        )
    if batch == 1:
        q_req = rope(q_local.reshape(rows, local_heads, dim), sh_cos, signed_sine, scale=QUERY_SCALE)
        sh_win_pay = ax.dsl.create_tensor((req_win_total, dim), swa.dtype, ax.MemoryType.SHARED_OCM)
        sh_win_sc = ax.dsl.create_tensor((req_win_total, dim // 32), swa_scale.dtype, ax.MemoryType.SHARED_OCM)
        sh_win_keys = ax.dsl.create_tensor((req_win_total, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        sh_h_mask = ax.dsl.create_tensor((history_size,), ax.uint8, ax.MemoryType.SHARED_OCM)
        hist_rev = sh_swa_pages[:1, 1:window_size].reshape(history_size)
        # I32[H] chronological historical SWA slots owned by this core.
        hist_pages = ax.dsl.index_select(hist_rev, REV_HIST_ORDER[history_rows], dim=0)
        # I32[H] address-safe historical physical SWA slots.
        safe_hist = ax.dsl.maximum(hist_pages, ZERO_I32)
        # I32[H] negative-slot indicator for historical prefix.
        h_clip = ax.dsl.clip(hist_pages, min=-1, max=0)
        # U8[H] nonnegative historical slot mask.
        h_pres = ax.dsl.add(h_clip, ONE_I32, output_dtype=ax.uint8)
        # I32[1] valid prefix history count before token 0.
        h_len_i32 = ax.dsl.sub(sh_swa_lens[:1], ONE_I32)
        # U8[H] saturated distance to prefix history length limit.
        h_rem = ax.dsl.sub(h_len_i32, REV_HIST_DIST[history_rows], output_dtype=ax.uint8)
        # U8[H] in-window prefix history mask.
        h_use = ax.dsl.minimum(h_rem, ONE_U8)
        # U8[H] combined historical validity mask published to SHARED_OCM.
        h_mask_c = ax.dsl.mul(h_pres, h_use, output_dtype=ax.uint8, r=sh_h_mask[history_rows])
        # E4M3[H,D] cooperative 32-row historical SWA payload gathered once via tensor descriptor.
        h_pay = swa_desc.load((safe_hist, 0))
        # U8[H,D/32] cooperative 32-row historical SWA scales gathered once via tensor descriptor.
        h_sc = swa_scale_desc.load((safe_hist, 0))
        h_col = h_mask_c.reshape(-1, 1)
        # U8[H,D] masked historical SWA payload written directly to SHARED_OCM.
        ax.dsl.mul(h_pay.view(ax.uint8), h_col, output_dtype=ax.uint8, r=sh_win_pay.view(ax.uint8)[history_rows])
        # U8[H,D/32] masked historical SWA scales written directly to SHARED_OCM.
        ax.dsl.mul(h_sc, h_col, output_dtype=ax.uint8, r=sh_win_sc[history_rows])
        # BF16[H,D] decoded historical SWA values published to SHARED_OCM.
        ax.dsl.dequantize(
            sh_win_pay[history_rows], sh_win_sc[history_rows], format=ax.mxfp8_e4m3, r=sh_win_keys[history_rows]
        )
        dst_live = slice(history_size + seg.start, history_size + seg.stop)
        # E4M3[M,D] peer speculative SWA payload published directly to SHARED_OCM window.
        ax.dsl.move(sw, r=sh_win_pay[dst_live])
        # U8[M,D/32] peer speculative SWA scales published directly to SHARED_OCM window.
        ax.dsl.move(ss, r=sh_win_sc[dst_live])
        # BF16[M,D] decoded peer speculative SWA values published to SHARED_OCM window.
        ax.dsl.dequantize(sw, ss, format=ax.mxfp8_e4m3, r=sh_win_keys[dst_live])
        if req_win_total > req_win_live and core == 3:
            # U8[Wpad,D] zero-padded tail of aligned SWA window payload.
            ax.dsl.expand(
                ZERO_U8, shape=(req_win_total - req_win_live, dim), r=sh_win_pay.view(ax.uint8)[req_win_live:]
            )
            # U8[Wpad,D/32] zero-padded tail of aligned SWA window scales.
            ax.dsl.expand(ZERO_U8, shape=(req_win_total - req_win_live, dim // 32), r=sh_win_sc[req_win_live:])
            # BF16[Wpad,D] zero-padded tail of aligned decoded SWA values.
            ax.dsl.expand(ZERO_BF16, shape=(req_win_total - req_win_live, dim), r=sh_win_keys[req_win_live:])
        pub_pre_attn = (sh_win_pay, sh_win_sc, sh_win_keys, sh_h_mask)
    else:
        qr_shared = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        rope(q_local.reshape(rows, local_heads, dim), sh_cos, signed_sine, scale=QUERY_SCALE, r=qr_shared[:, head])
        pub_pre_attn = (qr_shared,)
    # Preload WoA and WoB weights uninterrupted before publish(qr_shared) so SDMA has zero barrier gap.
    woa_panels = []
    if own_start < own_stop:
        # E8M0[OCc,Kg/32] owned WoA scale shard preloaded ahead of WoA weights.
        soa_own = ax.dsl.load(soa[own_start:own_stop])
    for group in range(group_begin, group_end):
        start = max(own_start, group * group_width)
        stop = min(own_stop, (group + 1) * group_width)
        for left in range(start, stop, 512):
            block = slice(left, min(left + 512, stop))
            # MXFP4[OCp,Kg/2] 512-row WoA panel preloaded into LOCAL_OCM during WqB/SWA compute.
            woa_w = ax.dsl.load(woa[block])
            woa_s = soa_own[block.start - own_start : block.stop - own_start]
            woa_panels.append((group, block, woa_w, woa_s))
    if wob_two_blocks:
        if rows >= 64:
            oc_a = slice(oc_cols.start, oc_cols.start + 1024)
            oc_b = slice(oc_cols.start + 1024, oc_cols.stop)
            wob_a_rows, wob_b_rows = 1024, 256
        else:
            oc_a = slice(oc_cols.start, oc_cols.start + 640)
            oc_b = slice(oc_cols.start + 640, oc_cols.stop)
            wob_a_rows, wob_b_rows = 640, 640
        # E8M0[D/4,Kb/32] WoB IC-block 0 scales preloaded uninterrupted behind WoA.
        wob_s0 = ax.dsl.load(sob[:1, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
        # E8M0[D/4,Kb/32] WoB IC-block 1 scales preloaded uninterrupted behind WoA.
        wob_s1 = ax.dsl.load(sob[1:2, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
        # MXFP4[OCa,Kb/2] WoB IC-block 0 leading panel preloaded uninterrupted.
        wob_w0_a = ax.dsl.load(wob[:1, oc_a, :].reshape(wob_a_rows, wob.shape[-1]))
        # MXFP4[OCb,Kb/2] WoB IC-block 0 trailing panel preloaded uninterrupted.
        wob_w0_b = ax.dsl.load(wob[:1, oc_b, :].reshape(wob_b_rows, wob.shape[-1]))
        # MXFP4[OCa,Kb/2] WoB IC-block 1 leading panel preloaded uninterrupted.
        wob_w1_a = ax.dsl.load(wob[1:2, oc_a, :].reshape(wob_a_rows, wob.shape[-1]))
        # MXFP4[OCb,Kb/2] WoB IC-block 1 trailing panel preloaded uninterrupted.
        wob_w1_b = ax.dsl.load(wob[1:2, oc_b, :].reshape(wob_b_rows, wob.shape[-1]))
    elif len(wob.shape) == 3 and wob.shape[0] > 1:
        wob_blocks = []
        for ic_block in range(wob.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # MXFP4[D/4,Kb/2] WoB IC-block weights preloaded uninterrupted.
            w_b = ax.dsl.load(wob[b_sl, oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
            # E8M0[D/4,Kb/32] WoB IC-block scales preloaded uninterrupted.
            s_b = ax.dsl.load(sob[b_sl, oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
            wob_blocks.append((w_b, s_b))
    else:
        # MXFP4[D/4,K/2] single-block WoB weights preloaded uninterrupted.
        wob_w0 = ax.dsl.load(wob[..., oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
        # E8M0[D/4,K/32] single-block WoB scales preloaded uninterrupted.
        wob_s0 = ax.dsl.load(sob[..., oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
    publish(*pub_pre_attn)

    contexts = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    if batch == 1:
        sinks_req = sh_sinks[head].reshape(1, local_heads, 1)
        req_valid = ax.dsl.create_tensor((1, req_win_total), ax.bf16)
        # BF16[1,127] valid historical prefix flags.
        ax.dsl.add(sh_h_mask.reshape(1, history_size), ZERO_U8, output_dtype=ax.bf16, r=req_valid[:, :history_size])
        # BF16[1,T_req] active speculative step flags.
        ax.dsl.expand(ONE_BF16, shape=(1, req_rows), r=req_valid[:, history_size:req_win_live])
        if req_win_total > req_win_live:
            # BF16[1,Wpad] zero validity flags for alignment padding.
            ax.dsl.expand(ZERO_BF16, shape=(1, req_win_total - req_win_live), r=req_valid[:, req_win_live:])
        # BF16[T_req,Wtot] exact per-token causal SWA validity mask.
        full_mask = ax.dsl.mul(BAND_MASK, req_valid, output_dtype=ax.bf16)
        # BF16[T_req,Wtot] invalid lane indicator.
        win_drop = ax.dsl.sub(ONE_BF16, full_mask, output_dtype=ax.bf16)
        # BF16[T_req,1,Wtot] additive SWA mask bias.
        key_bias = ax.dsl.mul(win_drop, MASKED_LOGIT).reshape(req_rows, 1, req_win_total)

        scores_3d = ax.dsl.create_tensor((req_rows, local_heads, req_score_stride), ax.bf16)
        # BF16[T_req,Hl,Wtot] batched QK accumulator initialized with causal mask bias.
        ax.dsl.expand(key_bias, shape=(req_rows, local_heads, req_win_total), r=scores_3d[:, :, :req_win_total])
        # BF16[T_req,Hl,1] per-head attention sink column.
        ax.dsl.expand(sinks_req, shape=(req_rows, local_heads, 1), r=scores_3d[:, :, req_win_total:req_score_width])
        if req_score_stride > req_score_width:
            # BF16[T_req,Hl,Spad] masked 32-byte alignment padding lanes.
            ax.dsl.expand(
                MASKED_LOGIT,
                shape=(req_rows, local_heads, req_score_stride - req_score_width),
                r=scores_3d[:, :, req_score_width:req_score_stride],
            )
        scores = scores_3d.reshape(req_rows * local_heads, req_score_stride)
        linear(
            q_req.reshape(req_rows * local_heads, dim),
            sh_win_pay,
            sh_win_sc.view(ax.mxe8m0),
            oc_tile=req_qk_oc_tile,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=scores[:, :req_win_total],
        )
        subtract_row_max(scores[:, :req_norm_width])
        weights, den = exp_and_sum(scores[:, :req_score_width], weight_width=req_win_total)
        den = den.reshape(req_rows * local_heads, 1)
        # BF16[T_req*Hl,D] batched PV context across all T_req tokens.
        num = ax.dsl.matmul(weights, sh_win_keys, output_dtype=ax.bf16)
        # BF16[T_req,Hl,D] normalized context before inverse RoPE.
        ctx_b = ax.dsl.div(num, den, output_dtype=ax.bf16).reshape(req_rows, local_heads, dim)
        rope(ctx_b, sh_cos, inverse_sine, r=contexts[:, head])
    else:
        if batch >= 4:
            b_list = list(range(core * batch // 4, (core + 1) * batch // 4))
            h_sl = slice(0, heads_r)
        else:
            b_list = [core // 2]
            h_half = heads_r // 2
            h_sl = slice((core % 2) * h_half, (core % 2 + 1) * h_half)
        h_len = h_sl.stop - h_sl.start
        sinks_req = sh_sinks[h_sl].reshape(1, h_len, 1)

        for b_i in b_list:
            row0 = b_i * m_req
            hist_rev = sh_swa_pages[row0 : row0 + 1, 1:window_size].reshape(history_size)
            # I32[127] chronological historical physical SWA slots for request b.
            hist_pages = ax.dsl.index_select(hist_rev, REV_HIST_ORDER, dim=0)
            # I32[127] address-safe historical physical SWA slots.
            safe_hist = ax.dsl.maximum(hist_pages, ZERO_I32)
            # I32[127] negative-slot indicator for historical prefix.
            h_clip = ax.dsl.clip(hist_pages, min=-1, max=0)
            # U8[127] nonnegative historical slot mask.
            h_pres = ax.dsl.add(h_clip, ONE_I32, output_dtype=ax.uint8)
            # I32[1] valid prefix history count before token 0 of request b.
            h_len_i32 = ax.dsl.sub(sh_swa_lens[row0 : row0 + 1], ONE_I32)
            # U8[127] saturated distance to prefix history length limit.
            h_rem = ax.dsl.sub(h_len_i32, REV_HIST_DIST, output_dtype=ax.uint8)
            # U8[127] in-window prefix history mask.
            h_use = ax.dsl.minimum(h_rem, ONE_U8)
            # U8[127] combined historical validity mask.
            h_mask = ax.dsl.mul(h_pres, h_use, output_dtype=ax.uint8)

            win_pay = ax.dsl.create_tensor((req_win_total, dim), swa.dtype)
            win_sc = ax.dsl.create_tensor((req_win_total, dim // 32), swa_scale.dtype)
            # E4M3[127,D] unique historical SWA payload gathered via tensor descriptor into window prefix.
            swa_desc.load((safe_hist, 0), r=win_pay[:history_size])
            # U8[127,D/32] unique historical SWA scales gathered via tensor descriptor into window prefix.
            swa_scale_desc.load((safe_hist, 0), r=win_sc[:history_size])
            h_col = h_mask.reshape(history_size, 1)
            h_bytes = win_pay.view(ax.uint8)[:history_size]
            # U8[127,D] masked historical SWA payload clearing invalid slots in-place.
            ax.dsl.mul(h_bytes, h_col, output_dtype=ax.uint8, r=h_bytes)
            # U8[127,D/32] masked historical SWA scales clearing invalid slots in-place.
            ax.dsl.mul(win_sc[:history_size], h_col, output_dtype=ax.uint8, r=win_sc[:history_size])
            for p in range(4):
                src_sl = slice(p * m + b_i * m_req, p * m + (b_i + 1) * m_req)
                dst_sl = slice(history_size + p * m_req, history_size + (p + 1) * m_req)
                # U8[m_req,D] new speculative SWA payload reused directly from SHARED_OCM.
                ax.dsl.add(sh_sw.view(ax.uint8)[src_sl], ZERO_U8, r=win_pay.view(ax.uint8)[dst_sl])
                # U8[m_req,D/32] new speculative SWA scales reused directly from SHARED_OCM.
                ax.dsl.add(sh_ss[src_sl], ZERO_U8, r=win_sc[dst_sl])
            if req_win_total > req_win_live:
                # U8[Wpad,D] zero-padded tail of aligned SWA window payload.
                ax.dsl.expand(
                    ZERO_U8, shape=(req_win_total - req_win_live, dim), r=win_pay.view(ax.uint8)[req_win_live:]
                )
                # U8[Wpad,D/32] zero-padded tail of aligned SWA window scales.
                ax.dsl.expand(ZERO_U8, shape=(req_win_total - req_win_live, dim // 32), r=win_sc[req_win_live:])

            q_req = ax.dsl.create_tensor((req_rows, h_len, dim), ax.bf16)
            cos_req = ax.dsl.create_tensor((req_rows, 1, cos.shape[-1], 1), cos.dtype)
            inv_sin_req = ax.dsl.create_tensor((req_rows, 1, sin.shape[-1], 2), ax.fp32)
            for p in range(4):
                src_sl = slice(p * m + b_i * m_req, p * m + (b_i + 1) * m_req)
                dst_sl = slice(p * m_req, (p + 1) * m_req)
                # BF16[m_req,Hl,D] query rows packed contiguously for batched request QK.
                ax.dsl.add(qr_shared[src_sl, h_sl], ZERO_BF16, r=q_req[dst_sl])
                # FP32[m_req,1,P,1] rotary cosines packed for batched inverse RoPE.
                ax.dsl.add(sh_cos[src_sl], ZERO_I32.view(ax.fp32), r=cos_req[dst_sl])
                # FP32[m_req,1,P,2] inverse rotary sines packed for batched inverse RoPE.
                ax.dsl.add(inverse_sine[src_sl], ZERO_I32.view(ax.fp32), r=inv_sin_req[dst_sl])

            req_valid = ax.dsl.create_tensor((1, req_win_total), ax.bf16)
            # BF16[1,127] valid historical prefix flags.
            ax.dsl.add(h_mask.reshape(1, history_size), ZERO_U8, output_dtype=ax.bf16, r=req_valid[:, :history_size])
            # BF16[1,T_req] active speculative step flags.
            ax.dsl.expand(ONE_BF16, shape=(1, req_rows), r=req_valid[:, history_size:req_win_live])
            if req_win_total > req_win_live:
                # BF16[1,Wpad] zero validity flags for alignment padding.
                ax.dsl.expand(ZERO_BF16, shape=(1, req_win_total - req_win_live), r=req_valid[:, req_win_live:])
            # BF16[T_req,Wtot] exact per-token causal SWA validity mask.
            full_mask = ax.dsl.mul(BAND_MASK, req_valid, output_dtype=ax.bf16)
            # BF16[T_req,Wtot] invalid lane indicator.
            win_drop = ax.dsl.sub(ONE_BF16, full_mask, output_dtype=ax.bf16)
            # BF16[T_req,1,Wtot] additive SWA mask bias.
            key_bias = ax.dsl.mul(win_drop, MASKED_LOGIT).reshape(req_rows, 1, req_win_total)

            scores_3d = ax.dsl.create_tensor((req_rows, h_len, req_score_stride), ax.bf16)
            # BF16[T_req,Hl,Wtot] batched QK accumulator initialized with causal mask bias.
            ax.dsl.expand(key_bias, shape=(req_rows, h_len, req_win_total), r=scores_3d[:, :, :req_win_total])
            # BF16[T_req,Hl,1] per-head attention sink column.
            ax.dsl.expand(sinks_req, shape=(req_rows, h_len, 1), r=scores_3d[:, :, req_win_total:req_score_width])
            if req_score_stride > req_score_width:
                # BF16[T_req,Hl,Spad] masked 32-byte alignment padding lanes.
                ax.dsl.expand(
                    MASKED_LOGIT,
                    shape=(req_rows, h_len, req_score_stride - req_score_width),
                    r=scores_3d[:, :, req_score_width:req_score_stride],
                )
            scores = scores_3d.reshape(req_rows * h_len, req_score_stride)
            linear(
                q_req.reshape(req_rows * h_len, dim),
                win_pay,
                win_sc.view(ax.mxe8m0),
                oc_tile=req_qk_oc_tile,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=scores[:, :req_win_total],
            )
            # BF16[Wtot,D] shared request SWA values dequantized on TENG in parallel with native MXFP8 QK.
            win_keys = ax.dsl.dequantize(win_pay, win_sc, format=ax.mxfp8_e4m3)
            subtract_row_max(scores[:, :req_norm_width])
            weights, den = exp_and_sum(scores[:, :req_score_width], weight_width=req_win_total)
            den = den.reshape(req_rows * h_len, 1)
            # BF16[T_req*Hl,D] batched PV context across all T_req tokens of request b.
            num = ax.dsl.matmul(weights, win_keys, output_dtype=ax.bf16)
            # BF16[T_req,Hl,D] normalized context before inverse RoPE.
            ctx_b = ax.dsl.div(num, den, output_dtype=ax.bf16).reshape(req_rows, h_len, dim)
            ctx_rot = rope(ctx_b, cos_req, inv_sin_req)
            for p in range(4):
                dst_sl = slice(p * m + b_i * m_req, p * m + (b_i + 1) * m_req)
                src_sl = slice(p * m_req, (p + 1) * m_req)
                # BF16[m_req,Hl,D] owned request context rows published to SHARED_OCM.
                ax.dsl.add(ctx_rot[src_sl], ZERO_BF16, r=contexts[dst_sl, h_sl])

    publish(contexts)
    # I32[M] destination SWA physical slots loaded for direct pool commit.
    dest_swa = ax.dsl.load(swa_out_cache_loc[seg])
    # E4M3[SW,D] updated SWA payload cache written via select_scatter overlapped with WoA CONV.
    ax.dsl.select_scatter(sw, dest_swa, dim=0, r=swa)
    # U8[SW,D/32] updated SWA scale cache written via select_scatter overlapped with WoA CONV.
    ax.dsl.select_scatter(ss, dest_swa, dim=0, r=swa_scale)

    grouped = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    group_ic = woa.shape[-1]
    flat_contexts = contexts.reshape(rows, heads_r * dim)
    woa_m_tile = rows // 2 if rows >= 64 else None
    woa_k_tile = 1024 if rows <= 32 else None
    for group, block, woa_w, woa_s in woa_panels:
        p_rows = block.stop - block.start
        if rows >= 64:
            woa_oc_tile = 256 if (p_rows >= 512 and p_rows % 256 == 0) else None
        else:
            woa_oc_tile = 128 if (p_rows >= 256 and p_rows % 128 == 0) else None
        group_context = flat_contexts[:, group * group_ic : (group + 1) * group_ic]
        linear(
            group_context,
            woa_w,
            woa_s,
            m_tile=woa_m_tile,
            oc_tile=woa_oc_tile,
            k_tile=woa_k_tile,
            output_dtype=ax.bf16,
            r=grouped[:, block],
        )
    publish(grouped)

    sh_branch = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    branch_out = sh_branch[:, oc_cols]
    if wob_two_blocks:
        ic_half = grouped.shape[-1] // 2
        wob_k_tile = 1024 if rows <= 32 else None
        wob_a_oc = 256 if rows >= 64 else None
        wob_b_m = rows // 4 if rows >= 64 else None
        linear(
            grouped[:, :ic_half],
            wob_w0_a,
            wob_s0[:wob_a_rows],
            oc_tile=wob_a_oc,
            k_tile=wob_k_tile,
            output_dtype=ax.bf16,
            r=branch_out[:, :wob_a_rows],
        )
        linear(
            grouped[:, :ic_half],
            wob_w0_b,
            wob_s0[wob_a_rows:],
            m_tile=wob_b_m,
            k_tile=wob_k_tile,
            output_dtype=ax.bf16,
            r=branch_out[:, wob_a_rows:],
        )
        linear(
            grouped[:, ic_half:],
            wob_w1_a,
            wob_s1[:wob_a_rows],
            oc_tile=wob_a_oc,
            k_tile=wob_k_tile,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=branch_out[:, :wob_a_rows],
        )
        linear(
            grouped[:, ic_half:],
            wob_w1_b,
            wob_s1[wob_a_rows:],
            m_tile=wob_b_m,
            k_tile=wob_k_tile,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=branch_out[:, wob_a_rows:],
        )
    elif len(wob.shape) == 3 and wob.shape[0] > 1:
        ic_step = grouped.shape[-1] // wob.shape[0]
        for ic_idx, (w_b, s_b) in enumerate(wob_blocks):
            g_sl = slice(ic_idx * ic_step, (ic_idx + 1) * ic_step)
            linear(
                grouped[:, g_sl],
                w_b,
                s_b,
                oc_tile=256,
                output_dtype=ax.bf16,
                output_add_assign=ic_idx != 0,
                r=branch_out,
            )
    else:
        linear(grouped, wob_w0, wob_s0, oc_tile=256, k_tile=512, output_dtype=ax.bf16, r=branch_out)
    publish(sh_branch)
    # BF16[M,D] contiguous owned rows of TP4 partial WoB output stored in one burst per core.
    ax.dsl.store(sh_branch[seg], r=attn_partial[seg])
    return attn_partial
