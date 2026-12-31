"""CSA-1 and CSA-2 Reuse attention kernels for Prefill and speculative verification."""

import numpy as np

import axnn.dsl as ax
from axnn.opset import datatype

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
def csa_reuse_prepare_prefill(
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
    """Project query latents and the SWA packet while reusing the source layer's CSA selection."""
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

    num_quarters = 4
    q_local = t // num_quarters
    q_global = m // num_quarters
    x_quarters = [
        ax.dsl.create_tensor((q_global, hidden), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(num_quarters)
    ]
    streams = ax.dsl.create_tensor((t, 4, hidden), ax.bf16)
    q_tiles = [
        ax.dsl.create_tensor((q_global, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(num_quarters)
    ]
    k_tiles = [ax.dsl.create_tensor((q_global, dim), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(num_quarters)]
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
        rmsnorm(folded, norm_weight, INV_HIDDEN_WIDTH, RMS_EPSILON, r=x_part[core * q_local : (core + 1) * q_local])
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
        # FP32[16,4] next pre-mHC coefficients.
        ax.dsl.store(pre[local_rows], r=next_pre[global_rows])
        # FP32[16,4] attention post-mHC coefficients.
        ax.dsl.store(post_scale[local_rows], r=post[global_rows])
        # FP32[16,4,4] balanced Sinkhorn mixing matrix.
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
def csa_reuse_finish_prefill(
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
    slots,
    swa,
    swa_scale,
    main,
    main_scale,
    selected,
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
    main_start_addr,
    main_scale_start_addr,
    valid_lengths=None,
    selected_slots=None,
    extra_topk_lengths=None,
    ratio=2,
):
    """Attend to the logical or physical selection published by the preceding layer using paged SWA KV."""
    rank_rows, _, hidden = residual.shape
    core = ax.program_id(0)
    core_sl = slice(core, core + 1)
    core_rows = rank_rows // 4
    owned = slice(core * core_rows, (core + 1) * core_rows)
    query_rows = slice(rank * rank_rows + owned.start, rank * rank_rows + owned.stop)
    head_dim, heads = swa.shape[1], sink.shape[0]
    rope_pairs = cos.shape[-1]
    rotary_width = 2 * rope_pairs
    rotary_start = head_dim - rotary_width
    heads_per_group = woa.shape[-1] // head_dim
    group_count = heads // heads_per_group
    groups_per_core = (group_count + 3) // 4
    group_begin = min(core * groups_per_core, group_count)
    group_end = min((core + 1) * groups_per_core, group_count)
    num_local_groups = group_end - group_begin
    group_width = woa.shape[0] // group_count
    q_heads = slice(group_begin * heads_per_group, group_end * heads_per_group)
    local_head_count = q_heads.stop - q_heads.start
    window_size = 128
    history_size = window_size - 1
    top_k = (selected_slots if selected_slots is not None else selected).shape[1]
    key_count = window_size + top_k
    accumulate_key_bias = key_count % 16 == 0
    score_width = key_count + 1
    normalization_width = (score_width + 15) // 16 * 16
    score_stride = (score_width + 31) // 32 * 32

    packet_rows = slice(core * rank_rows, (core + 1) * rank_rows)
    history_rows = slice(core * 32, min((core + 1) * 32, history_size))
    rank_start = rank * rank_rows
    packet_row = slice(core, core + 1)
    swa_payload = slice(0, rank_rows * head_dim)
    swa_exponents = slice(swa_payload.stop, swa_payload.stop + rank_rows * (head_dim // 32))

    ONE_I32 = ax.dsl.ones((1,), ax.int32)
    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    NEG_ONE_I32 = ax.dsl.full((1,), ax.int32, fill_value=-1)
    ONE_BF16 = ax.dsl.ones((1,), ax.bf16)
    MASKED_LOGIT = ax.dsl.full((1,), ax.bf16, fill_value=-3e38)
    ZERO_F32 = ax.dsl.zeros((1,), ax.fp32)
    ONE_F32 = ax.dsl.ones((1,), ax.fp32)
    TWO_F32 = ax.dsl.full((1,), ax.fp32, fill_value=2)
    ONE_U8 = ax.dsl.ones((1,), ax.uint8)
    ZERO_U8 = ax.dsl.zeros((1,), ax.uint8)
    EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
    INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
    MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    ROUTE_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1.5)
    QUERY_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=head_dim**-0.5)
    ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)
    ROPE_INV_SIGNS = ax.dsl.from_numpy(ROPE_INVERSE_SIGNS)
    if extra_topk_lengths is not None:
        TOPK_OFFSETS = ax.dsl.from_numpy(np.arange(top_k, dtype=np.int32))
    WINDOW_OFFSETS = ax.dsl.from_numpy(np.arange(window_size, dtype=np.int32))
    REV_WIN_ORDER = ax.dsl.from_numpy(np.arange(history_size, -1, -1, dtype=np.int32))
    if rank == 0:
        REV_HIST_SLICE = ax.dsl.from_numpy(
            np.arange(history_size - 1 - history_rows.start, history_size - 1 - history_rows.stop, -1, dtype=np.int32)
        )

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
            strides=(head_dim // 32, 1),
            block_shape=(1, head_dim // 32),
            start_addr=swa_scale_start_addr,
        )
    # U8[1,D/2] NVFP4 main KV payload tensor descriptor.
    main_desc = make_kv_descriptor(
        main,
        shape=main.shape,
        strides=(main.shape[1], 1),
        block_shape=(1, main.shape[1]),
        start_addr=main_start_addr,
    )
    # E4M3[1,D/16] NVFP4 main KV scale tensor descriptor.
    main_scale_desc = make_kv_descriptor(
        main_scale,
        shape=main_scale.shape,
        strides=(main_scale.shape[1], 1),
        block_shape=(1, main_scale.shape[1]),
        start_addr=main_scale_start_addr,
    )

    packet_kv = cache_fp8[packet_row, swa_payload].reshape(rank_rows, head_dim)
    packet_scale = cache_u8[packet_row, swa_exponents].reshape(rank_rows, head_dim // 32)
    window_fp8 = ax.dsl.create_tensor((history_size + rank_rows, head_dim), swa.dtype, ax.MemoryType.SHARED_OCM)
    window_sc = ax.dsl.create_tensor(
        (history_size + rank_rows, head_dim // 32), swa_scale.dtype, ax.MemoryType.SHARED_OCM
    )
    if rank == 0:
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
    window_start = rank_start - history_size
    begin = max(packet_rows.start, window_start)
    end = min(packet_rows.stop, rank_start + rank_rows)
    if begin < end:
        packet_slice = slice(begin - packet_rows.start, end - packet_rows.start)
        dest = slice(begin - window_start, end - window_start)
        # E4M3[L,D] live SWA payload slice loaded into SHARED_OCM.
        ax.dsl.load(packet_kv[packet_slice], r=window_fp8[dest])
        # U8[L,D/32] live SWA scale slice loaded into SHARED_OCM.
        ax.dsl.load(packet_scale[packet_slice], r=window_sc[dest])
    publish(window_fp8, window_sc)
    # I32[M] destination SWA pool slots.
    swa_dest = ax.dsl.load(swa_write_slots[packet_rows])
    # E4M3[SW,D] updated SWA payload cache.
    ax.dsl.select_scatter(packet_kv, swa_dest, dim=0, r=swa)
    # U8[SW,D/32] updated SWA scale cache.
    ax.dsl.select_scatter(packet_scale, swa_dest, dim=0, r=swa_scale)

    if selected_slots is None:
        # I32[T] owned query token positions.
        query_positions = ax.dsl.load(positions[query_rows])
    if selected_slots is not None:
        # I32[T,K] preselected physical slots.
        picks = ax.dsl.load(selected_slots[owned])
        # I32[T,K] negative-slot indicators.
        pick_clip = ax.dsl.clip(picks, min=-1, max=0)
        # U8[T,K] valid preselected slot mask.
        main_mask = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
        if slots is None:
            # I32[T,K] address-safe physical slots.
            physical_slots = ax.dsl.maximum(picks, ZERO_I32)
        else:
            # I32[T,K] physical slots with safe fallback on padded lanes.
            physical_slots = ax.dsl.where(main_mask, picks, ax.dsl.load(slots[:1]))
    else:
        # I32[T] uncompressed causal lengths.
        live = ax.dsl.add(query_positions, ONE_I32)
        if ratio == 2:
            # I32[T] causal compressed pair counts.
            live = ax.dsl.div(live, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        if valid_lengths is not None:
            # I32[T] host-bounded causal lengths.
            live = ax.dsl.minimum(live, ax.dsl.load(valid_lengths[query_rows]))
        # I32[T,K] reused logical Top-K IDs.
        picks = ax.dsl.load(selected[owned])
        # I32[T,K] shifted lower-bound check.
        lower = ax.dsl.add(picks, ONE_I32)
        # I32[T,K] upper-bound distance from causal limit.
        upper = ax.dsl.sub(live.reshape(core_rows, 1), picks)
        # I32[T,K] nonnegative ID flags.
        lower_ok = ax.dsl.clip(lower, min=0, max=1)
        # I32[T,K] causal upper-bound flags.
        upper_ok = ax.dsl.clip(upper, min=0, max=1)
        # U8[T,K] combined causal validity mask.
        main_mask = ax.dsl.mul(lower_ok, upper_ok, output_dtype=ax.uint8)
        # I32[T,K] address-safe logical IDs.
        safe_picks = ax.dsl.mul(picks, main_mask, output_dtype=ax.int32)
        # I32[S] slot table preloaded into LOCAL_OCM when small to avoid 32K random 4B DDR gathers.
        slots_src = ax.dsl.load(slots) if slots.shape[0] <= 16384 else slots
        # I32[T,K] physical main KV slots.
        physical_slots = ax.dsl.index_select(slots_src, safe_picks, dim=0)

    outer_halves = 2
    chunk_rows = rank_rows // outer_halves
    half_core_rows = core_rows // outer_halves
    q_latent_4d = ax.dsl.create_tensor(
        (outer_halves, 4, half_core_rows, latent.shape[-1]), ax.bf16, ax.MemoryType.SHARED_OCM
    )
    query_cos_4d = ax.dsl.create_tensor(
        (outer_halves, 4, half_core_rows, 1, rope_pairs, 1), ax.fp32, ax.MemoryType.SHARED_OCM
    )
    query_sin_4d = ax.dsl.create_tensor(
        (outer_halves, 4, half_core_rows, 1, rope_pairs, 2), ax.fp32, ax.MemoryType.SHARED_OCM
    )
    # FP32[T,1,P,1] owned query cosines.
    local_cos = ax.dsl.load(cos[query_rows]).reshape(core_rows, 1, rope_pairs, 1)
    # FP32[T,1,P,1] owned query sines.
    sine = ax.dsl.load(sin[query_rows]).reshape(core_rows, 1, rope_pairs, 1)
    # FP32[T,1,P,2] owned inverse rotary sines.
    local_inv_sin = ax.dsl.mul(sine, ROPE_INV_SIGNS, output_dtype=ax.fp32)
    for h_idx in range(outer_halves):
        h_sl = slice(h_idx, h_idx + 1)
        h_local = slice(h_idx * half_core_rows, (h_idx + 1) * half_core_rows)
        h_owned = slice(owned.start + h_local.start, owned.start + h_local.stop)
        h_query = slice(query_rows.start + h_local.start, query_rows.start + h_local.stop)
        # BF16[Tb,Q] query latents loaded into SHARED_OCM.
        ax.dsl.load(latent[h_owned], r=q_latent_4d[h_sl, core_sl].reshape(half_core_rows, latent.shape[-1]))
        # FP32[Tb,1,P,1] query cosines loaded into SHARED_OCM.
        ax.dsl.load(
            cos[h_query].reshape(half_core_rows, 1, rope_pairs, 1),
            r=query_cos_4d[h_sl, core_sl].reshape(half_core_rows, 1, rope_pairs, 1),
        )
        # FP32[Tb,1,P,2] forward rotary sines in SHARED_OCM.
        ax.dsl.mul(
            sine[h_local],
            ROPE_SIGNS,
            output_dtype=ax.fp32,
            r=query_sin_4d[h_sl, core_sl].reshape(half_core_rows, 1, rope_pairs, 2),
        )
    q_latent = q_latent_4d.reshape(rank_rows, latent.shape[-1])
    query_cos = query_cos_4d.reshape(rank_rows, 1, rope_pairs, 1)
    query_sin = query_sin_4d.reshape(rank_rows, 1, rope_pairs, 2)
    publish(q_latent_4d, query_cos_4d, query_sin_4d)

    # BF16[H] attention sink logits.
    sinks = load_sink_bf16(sink)
    # I32[T,128] newest-first paged SWA slot table.
    swa_ids = ax.dsl.load(swa_page_indices[query_rows, :window_size])
    # I32[T,1] allowed SWA window lengths.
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

    if extra_topk_lengths is not None:
        # I32[T,1] host-restricted compressed Top-K lengths.
        extra_lengths = ax.dsl.load(extra_topk_lengths[query_rows]).reshape(core_rows, 1)
        # U8[T,K] positive remaining Top-K count per lane.
        remaining = ax.dsl.sub(extra_lengths, TOPK_OFFSETS, output_dtype=ax.uint8)
        # U8[T,K] combined compressed-key validity mask.
        ax.dsl.minimum(main_mask, remaining, r=main_mask)
        if slots is not None:
            # I32[T,K] physical slots with safe fallback on disabled lanes.
            physical_slots = ax.dsl.where(main_mask, physical_slots, ax.dsl.load(slots[:1]))

    key_bias = ax.dsl.create_tensor((core_rows, key_count), ax.bf16)
    # BF16[T,128] invalid SWA lane indicators.
    ring_drop = ax.dsl.sub(ONE_BF16, ring_mask, output_dtype=ax.bf16)
    # BF16[T,128] additive SWA mask bias.
    ax.dsl.mul(ring_drop, MASKED_LOGIT, r=key_bias[:, :window_size])
    # BF16[T,K] invalid compressed lane indicators.
    main_drop = ax.dsl.sub(ONE_U8, main_mask, output_dtype=ax.bf16)
    # BF16[T,K] additive compressed-key mask bias.
    ax.dsl.mul(main_drop, MASKED_LOGIT, r=key_bias[:, window_size:key_count])

    local_w_fp8 = ax.dsl.create_tensor((core_rows + history_size, head_dim), swa.dtype)
    local_w_sc = ax.dsl.create_tensor((core_rows + history_size, head_dim // 32), swa_scale.dtype)
    # E4M3[T+127,D] local MXFP8 SWA payload window for native-precision QK.
    ax.dsl.move(window_fp8[owned.start : owned.stop + history_size], r=local_w_fp8)
    # U8[T+127,D/32] local E8M0 SWA scale window for native-precision QK.
    ax.dsl.move(window_sc[owned.start : owned.stop + history_size], r=local_w_sc)
    # BF16[T+127,D] decoded SWA values transposed once for all 64 queries on this core.
    local_w_bf16 = ax.dsl.dequantize(local_w_fp8, local_w_sc, format=ax.mxfp8_e4m3)
    # BF16[D,T+127] shared SWA value matrix transposed once for all 64 queries on this core.
    window_values = ax.dsl.transpose(local_w_bf16, perm=(1, 0))

    woa_width = woa.shape[-1]
    grouped = None
    hidden_shard = hidden // 4
    wob_starts = list(range(0, hidden_shard, 256))
    first_wob_oc = slice(core * hidden_shard, core * hidden_shard + min(256, hidden_shard))
    m_step = min(128, chunk_rows)

    for half in range(outer_halves):
        wave_rows = min(16 if half == 0 else 8, half_core_rows)
        half_rows = slice(half * chunk_rows, (half + 1) * chunk_rows)
        group_shards = [
            ax.dsl.create_tensor((chunk_rows, heads_per_group, head_dim), ax.bf16) for _ in range(num_local_groups)
        ]
        if local_head_count:
            q_latent_local = ax.dsl.create_tensor((chunk_rows, latent.shape[-1]), ax.bf16)
            q_cos_local = ax.dsl.create_tensor((chunk_rows, 1, rope_pairs, 1), ax.fp32)
            q_sin_local = ax.dsl.create_tensor((chunk_rows, 1, rope_pairs, 2), ax.fp32)
            # BF16[Mt,Q] local copy of half-batch query latents to avoid 4-core SHARED_OCM contention.
            ax.dsl.move(q_latent[half_rows], r=q_latent_local)
            # FP32[Mt,1,P,1] local copy of half-batch rotary cosines.
            ax.dsl.move(query_cos[half_rows], r=q_cos_local)
            # FP32[Mt,1,P,2] local copy of half-batch forward rotary sines.
            ax.dsl.move(query_sin[half_rows], r=q_sin_local)
            first_oc = slice(q_heads.start * head_dim, (q_heads.start + 1) * head_dim)
            # MXFP4[D,Q] and E8M0[D,Q/32] initial single-head WqB weights.
            next_qb_w, next_qb_s = ax.dsl.load(wqb[first_oc]), ax.dsl.load(sqb[first_oc])
            for h_idx in range(local_head_count):
                w_qb, s_qb = next_qb_w, next_qb_s
                if h_idx + 1 < local_head_count:
                    n_oc = slice((q_heads.start + h_idx + 1) * head_dim, (q_heads.start + h_idx + 2) * head_dim)
                    # MXFP4[D,Q] and E8M0[D,Q/32] prefetched single-head WqB weights.
                    next_qb_w, next_qb_s = ax.dsl.load(wqb[n_oc]), ax.dsl.load(sqb[n_oc])
                half_proj = linear(
                    q_latent_local,
                    w_qb,
                    s_qb,
                    k_tile=640,
                    m_tile=m_step,
                    output_dtype=ax.bf16,
                ).reshape(chunk_rows, 1, head_dim)
                g_idx = h_idx // heads_per_group
                g_off = h_idx - g_idx * heads_per_group
                for first in range(0, chunk_rows, m_step):
                    m_rows = slice(first, first + m_step)
                    dst = group_shards[g_idx][m_rows, g_off : g_off + 1]
                    # BF16[Mt,1,D-2P] scaled non-rotary query channels.
                    ax.dsl.mul(
                        half_proj[m_rows, :, :rotary_start],
                        QUERY_SCALE,
                        output_dtype=ax.bf16,
                        r=dst[..., :rotary_start],
                    )
                    # BF16[Mt,1,2P] contiguous scaled rotary query channels freeing half_proj before RoPE.
                    half_rot = ax.dsl.mul(half_proj[m_rows, :, rotary_start:], QUERY_SCALE, output_dtype=ax.bf16)
                    rope(
                        half_rot,
                        q_cos_local[m_rows],
                        q_sin_local[m_rows],
                        r=dst[..., rotary_start:],
                    )

        group_shards_4d = [gs.reshape(4, half_core_rows, heads_per_group, head_dim) for gs in group_shards]
        first_q = half * half_core_rows
        ph0 = physical_slots[first_q : first_q + 1].reshape(top_k)
        # U8[K,D/2] prefetched NVFP4 main payload via tensor descriptor for query 0.
        pay0 = main_desc.load((ph0, 0))
        # E4M3[K,D/16] prefetched main scales via tensor descriptor for query 0.
        sc0 = main_scale_desc.load((ph0, 0))
        if slots is None:
            sc_bytes0 = sc0.view(ax.uint8)
            # U8[K,D/16] masked scale bytes for query 0.
            ax.dsl.where(main_mask[first_q : first_q + 1].reshape(top_k, 1), sc_bytes0, ZERO_U8, r=sc_bytes0)

        ph1 = physical_slots[first_q + 1 : first_q + 2].reshape(top_k)
        # U8[K,D/2] prefetched NVFP4 main payload via tensor descriptor for query 1.
        pay1 = main_desc.load((ph1, 0))
        # E4M3[K,D/16] prefetched main scales via tensor descriptor for query 1.
        sc1 = main_scale_desc.load((ph1, 0))
        if slots is None:
            sc_bytes1 = sc1.view(ax.uint8)
            # U8[K,D/16] masked scale bytes for query 1.
            ax.dsl.where(main_mask[first_q + 1 : first_q + 2].reshape(top_k, 1), sc_bytes1, ZERO_U8, r=sc_bytes1)

        for local_off in range(0, half_core_rows, wave_rows):
            local_wave = slice(local_off, local_off + wave_rows)
            query_base = half * half_core_rows + local_off
            exchange = ax.dsl.create_tensor((4, wave_rows, heads, head_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
            for g_idx, gs_4d in enumerate(group_shards_4d):
                g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
                # BF16[4,W,Hg,D] head shard transferred to token owners in SHARED_OCM.
                ax.dsl.move(gs_4d[:, local_wave], r=exchange[:, :, g_heads])
            publish(exchange)
            query_context = exchange[core_sl].reshape(wave_rows, heads, head_dim)

            for pair_start in range(0, wave_rows, 2):
                q0, q1 = query_base + pair_start, query_base + pair_start + 1
                w0_fp8 = local_w_fp8[q0 : q0 + window_size]
                ws0 = local_w_sc[q0 : q0 + window_size].view(ax.mxe8m0)
                w1_fp8 = local_w_fp8[q1 : q1 + window_size]
                ws1 = local_w_sc[q1 : q1 + window_size].view(ax.mxe8m0)

                s0 = ax.dsl.create_tensor((heads, score_stride), ax.bf16)
                s1 = ax.dsl.create_tensor((heads, score_stride), ax.bf16)
                if accumulate_key_bias:
                    # BF16[H,N] additive mask bias for query 0.
                    ax.dsl.expand(key_bias[q0 : q0 + 1], shape=(heads, key_count), r=s0[:, :key_count])
                    # BF16[H,N] additive mask bias for query 1.
                    ax.dsl.expand(key_bias[q1 : q1 + 1], shape=(heads, key_count), r=s1[:, :key_count])

                q_pair_local = ax.dsl.create_tensor((2, heads, head_dim), ax.bf16)
                # BF16[2,H,D] local copy of query pair to avoid 4-core SHARED_OCM contention during QK.
                ax.dsl.move(query_context[pair_start : pair_start + 2], r=q_pair_local)
                q_vec0 = q_pair_local[:1].reshape(heads, head_dim)
                q_vec1 = q_pair_local[1:2].reshape(heads, head_dim)
                pay0_nv = pay0.view(datatype.nvfp4_x2) if pay0.dtype == ax.uint8 else pay0
                pay1_nv = pay1.view(datatype.nvfp4_x2) if pay1.dtype == ax.uint8 else pay1
                linear(
                    q_vec0,
                    w0_fp8,
                    ws0,
                    output_dtype=ax.bf16,
                    output_add_assign=accumulate_key_bias,
                    r=s0[:, :window_size],
                )
                linear(
                    q_vec0,
                    pay0_nv,
                    sc0,
                    weight_scale2=None,  # Dynamic NVFP4 Main-KV has scale2=1.0, NOT weight scale2=1/64
                    output_dtype=ax.bf16,
                    output_add_assign=accumulate_key_bias,
                    r=s0[:, window_size:key_count],
                )
                # BF16[K,D] decoded compressed keys for query 0 overlapped on TENG with native-precision QK.
                tk0 = ax.dsl.dequantize(pay0, sc0, format=ax.nvfp4)

                linear(
                    q_vec1,
                    w1_fp8,
                    ws1,
                    output_dtype=ax.bf16,
                    output_add_assign=accumulate_key_bias,
                    r=s1[:, :window_size],
                )
                linear(
                    q_vec1,
                    pay1_nv,
                    sc1,
                    weight_scale2=None,  # Dynamic NVFP4 Main-KV has scale2=1.0, NOT weight scale2=1/64
                    output_dtype=ax.bf16,
                    output_add_assign=accumulate_key_bias,
                    r=s1[:, window_size:key_count],
                )
                # BF16[K,D] decoded compressed keys for query 1 overlapped on TENG with QK and PV 0.
                tk1 = ax.dsl.dequantize(pay1, sc1, format=ax.nvfp4)

                has_next_pair = local_off + pair_start + 2 < half_core_rows
                if has_next_pair:
                    nq0 = q0 + 2
                    n_ph0 = physical_slots[nq0 : nq0 + 1].reshape(top_k)
                    # U8[K,D/2] 1-ahead gathered NVFP4 main payload via tensor descriptor for next query 0.
                    n_pay0 = main_desc.load((n_ph0, 0))
                    # E4M3[K,D/16] 1-ahead gathered main scales via tensor descriptor for next query 0.
                    n_sc0 = main_scale_desc.load((n_ph0, 0))
                    if slots is None:
                        n_sc_bytes0 = n_sc0.view(ax.uint8)
                        # U8[K,D/16] masked scale bytes for next query 0.
                        ax.dsl.where(main_mask[nq0 : nq0 + 1].reshape(top_k, 1), n_sc_bytes0, ZERO_U8, r=n_sc_bytes0)

                num_pair = ax.dsl.create_tensor((2, heads, head_dim), ax.bf16)
                den_pair = ax.dsl.create_tensor((2, heads, 1), ax.fp32)
                for lane_idx, (sc_buf, q_idx, w_top) in enumerate(((s0, q0, tk0), (s1, q1, tk1))):
                    if lane_idx == 1 and has_next_pair:
                        nq1 = q1 + 2
                        n_ph1 = physical_slots[nq1 : nq1 + 1].reshape(top_k)
                        # U8[K,D/2] 1-ahead gathered NVFP4 main payload via tensor descriptor for next query 1.
                        n_pay1 = main_desc.load((n_ph1, 0))
                        # E4M3[K,D/16] 1-ahead gathered main scales via tensor descriptor for next query 1.
                        n_sc1 = main_scale_desc.load((n_ph1, 0))
                        if slots is None:
                            n_sc_bytes1 = n_sc1.view(ax.uint8)
                            # U8[K,D/16] masked scale bytes for next query 1.
                            ax.dsl.where(
                                main_mask[nq1 : nq1 + 1].reshape(top_k, 1), n_sc_bytes1, ZERO_U8, r=n_sc_bytes1
                            )

                    if not accumulate_key_bias:
                        # BF16[H,N] masked QK logits when N is not 16-aligned.
                        ax.dsl.add(sc_buf[:, :key_count], key_bias[q_idx : q_idx + 1], r=sc_buf[:, :key_count])
                    # BF16[H,1] per-head attention sink column.
                    ax.dsl.expand(sinks.reshape(heads, 1), shape=(heads, 1), r=sc_buf[:, key_count:score_width])
                    pad_view = sc_buf[:, score_width:normalization_width]
                    # BF16[H,S_pad-N-1] masked alignment lanes.
                    ax.dsl.expand(MASKED_LOGIT, shape=pad_view.shape, r=pad_view)
                    subtract_row_max(sc_buf[:, :normalization_width], max_width=score_width)
                    weights_bf16, _ = exp_and_sum(
                        sc_buf[:, :score_width], sum_r=den_pair[lane_idx : lane_idx + 1].reshape(heads)
                    )
                    out_row = num_pair[lane_idx : lane_idx + 1].reshape(heads, head_dim)
                    linear(
                        weights_bf16[:, :window_size],
                        window_values[:, q_idx : q_idx + window_size],
                        output_dtype=ax.bf16,
                        r=out_row,
                    )
                    # BF16[H,D] compressed value aggregation accumulated into out_row.
                    ax.dsl.matmul(
                        weights_bf16[:, window_size:key_count],
                        w_top,
                        transposed=False,
                        output_dtype=ax.bf16,
                        output_add_assign=True,
                        r=out_row,
                    )

                pair_out = query_context[pair_start : pair_start + 2]
                # FP32[2,H,1] reciprocal softmax denominators.
                reciprocal = ax.dsl.div(ONE_F32, den_pair, output_dtype=ax.fp32)
                # BF16[2,H,D-2P] normalized non-rotary context in SHARED_OCM.
                ax.dsl.mul(
                    num_pair[..., :rotary_start],
                    reciprocal,
                    output_dtype=ax.bf16,
                    r=pair_out[..., :rotary_start],
                )
                # BF16[2,H,2P] normalized rotary context channels.
                rotary = ax.dsl.mul(num_pair[..., rotary_start:], reciprocal, output_dtype=ax.bf16)
                rope(
                    rotary,
                    local_cos[q0 : q0 + 2],
                    local_inv_sin[q0 : q0 + 2],
                    r=pair_out[..., rotary_start:],
                )
                if has_next_pair:
                    pay0, sc0, pay1, sc1 = n_pay0, n_sc0, n_pay1, n_sc1

            publish(exchange)
            for g_idx, gs_4d in enumerate(group_shards_4d):
                g_heads = slice((group_begin + g_idx) * heads_per_group, (group_begin + g_idx + 1) * heads_per_group)
                # BF16[4,W,Hg,D] context returned to WoA head owners.
                ax.dsl.move(exchange[:, :, g_heads], r=gs_4d[:, local_wave])

        if grouped is None:
            grouped = ax.dsl.create_tensor((rank_rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        for g_idx in range(num_local_groups):
            group = group_begin + g_idx
            group_context = group_shards[g_idx].reshape(chunk_rows, woa_width)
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
                # BF16[Mt,OCt] completed WoA panel moved once to SHARED_OCM after local IC accumulation.
                ax.dsl.move(group_tile, r=grouped[half_rows, oc])

    publish(grouped)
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

        branch_tile = ax.dsl.create_tensor(
            (4, outer_halves, 4, half_core_rows, tile_width), ax.bf16, ax.MemoryType.SHARED_OCM
        )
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
                for h_idx in range(outer_halves):
                    h_rows = slice(h_idx * half_core_rows, (h_idx + 1) * half_core_rows)
                    partial = prev_tile[peer : peer + 1, h_idx : h_idx + 1, core_sl].reshape(half_core_rows, p_width)
                    mix_streams(
                        streams[h_rows, :, columns],
                        partial,
                        post_scale[h_rows],
                        mix_coefficients[h_rows],
                        mixed_dtype=ax.bf16,
                        r=streams[h_rows, :, columns],
                    )

    p_start, p_stop, p_width, last_tile = branch_tiles[-1]
    publish(wait_for=(last_tile,))
    for peer in range(4):
        columns = slice(peer * hidden_shard + p_start, peer * hidden_shard + p_stop)
        for h_idx in range(outer_halves):
            h_rows = slice(h_idx * half_core_rows, (h_idx + 1) * half_core_rows)
            partial = last_tile[peer : peer + 1, h_idx : h_idx + 1, core_sl].reshape(half_core_rows, p_width)
            mix_streams(
                streams[h_rows, :, columns],
                partial,
                post_scale[h_rows],
                mix_coefficients[h_rows],
                mixed_dtype=ax.bf16,
                r=streams[h_rows, :, columns],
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
def csa_reuse_prepare_tp_verify(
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
    # BF16[M,4,D/4] incoming residual shard.
    old = ax.dsl.load(residual[:, :, cols])
    # BF16[M,D/4] previous MoE branch shard.
    branch = ax.dsl.load(prev_branch[:, cols])
    # FP32[M,4,4,1] previous post-mHC Sinkhorn matrix.
    weights = ax.dsl.load(prev_comb).reshape(m, 4, 4, 1)
    # FP32[M,4,1] previous post-mHC branch scales.
    gains = ax.dsl.load(prev_post).reshape(m, 4, 1)
    if owns_rows:
        # BF16[D] attention RMSNorm weights preloaded before projection weights.
        norm_ocm = ax.dsl.load(norm)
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
def csa_reuse_core_tp_verify(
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
    slots,
    swa,
    swa_scale,
    main,
    main_scale,
    selected,
    valid_lengths,
    selected_slots,
    extra_topk_lengths,
    swa_page_indices,
    swa_topk_lengths,
    swa_out_cache_loc,
    cache_u8,
    cache_fp8,
    cache_bf16,
    attn_partial,
    rank,
    swa_start_addr,
    swa_scale_start_addr,
    main_start_addr,
    main_scale_start_addr,
    req_rows=None,
    ratio=2,
):
    """Run TP4 16-head / 2-group CSA Reuse (ratio 1 or 2) attention across all 4 or 8 verification tokens."""
    rows, hidden = attn_partial.shape
    m = rows // 4
    core = ax.program_id(0)
    dim = swa.shape[1]
    paged_sel = selected_slots is not None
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
    kv_rows = 128
    selection = selected_slots if paged_sel else selected
    top_k = selection.shape[-1]
    key_count = kv_rows + top_k
    accumulate_key_bias = key_count % 16 == 0
    score_width = key_count + 1
    normalization_width = (score_width + 15) // 16 * 16
    score_stride = (score_width + 31) // 32 * 32
    packet_row = slice(core, core + 1)
    seg = slice(core * m, (core + 1) * m)
    h = slice(core * 32, min((core + 1) * 32, 127))

    inferred_batch = slots.shape[0] if (slots is not None and len(slots.shape) == 2) else 1
    if req_rows is None:
        if inferred_batch > 1 and rows % inferred_batch == 0:
            req_rows = rows // inferred_batch
        elif rows in (4, 8):
            req_rows = rows
    batch = slots.shape[0] if (not paged_sel and len(slots.shape) == 2) else 1
    m_req = m // batch
    slot_cap = slots.shape[-1] if not paged_sel else 0
    total_slots = batch * slot_cap
    slots_1d = slots.reshape(total_slots) if (not paged_sel and batch > 1) else slots
    shocm_slots = (not paged_sel) and total_slots <= 65536 and rows <= 32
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
    # U8[1,D/2] NVFP4 main KV payload tensor descriptor.
    main_desc = make_kv_descriptor(
        main,
        shape=main.shape,
        strides=(main.shape[1], 1),
        block_shape=(1, main.shape[1]),
        start_addr=main_start_addr,
    )
    # E4M3[1,D/16] NVFP4 main KV scale tensor descriptor.
    main_scale_desc = make_kv_descriptor(
        main_scale,
        shape=main_scale.shape,
        strides=(main_scale.shape[1], 1),
        block_shape=(1, main_scale.shape[1]),
        start_addr=main_scale_start_addr,
    )

    req_batch = rows // req_rows if (req_rows in (4, 8) and rows % req_rows == 0) else 0
    fast_req_mb = (
        m > 2
        and req_rows in (4, 8)
        and req_batch >= 2
        and (req_batch % 4 == 0 or (req_batch == 2 and req_rows == 8))
        and top_k >= 16
        and top_k % 16 == 0
        and dim >= 64
    )
    if fast_req_mb:
        history_size = kv_rows - 1
        req_m = req_rows // 4
        req_win_live = history_size + req_rows
        req_win_total = (req_win_live + 15) // 16 * 16
        req_qk_oc_tile = 48 if req_win_total == 144 else None
        req_key_count = req_win_total + top_k
        req_score_width = req_key_count + 1
        req_norm_width = (req_score_width + 15) // 16 * 16
        req_score_stride = (req_score_width + 31) // 32 * 32
        shocm_slots_mb = (not paged_sel) and total_slots <= 65536

        off_rev = 64 if (ratio == 2 and not paged_sel) else 56
        off_dist = off_rev + ((history_size + 7) // 8) * 8
        off_e_mb = off_dist + ((history_size + 7) // 8) * 8
        off_req_slot_mb = off_e_mb + (((top_k + 7) // 8) * 8 if extra_topk_lengths is not None else 0)
        c_i32_len_mb = off_req_slot_mb + (((batch + 7) // 8) * 8 if (not paged_sel and batch > 1) else 0)
        c_i32_np_mb = np.zeros(c_i32_len_mb, dtype=np.int32)
        c_i32_np_mb[0] = 0
        c_i32_np_mb[8] = 1
        c_i32_np_mb[16] = np.array([dim**-0.5], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[24:26] = ROPE_FORWARD_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
        c_i32_np_mb[32:34] = ROPE_INVERSE_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
        if ratio == 2 and not paged_sel:
            c_i32_np_mb[48] = np.array([2.0], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[off_rev : off_rev + history_size] = np.arange(history_size - 1, -1, -1, dtype=np.int32)
        c_i32_np_mb[off_dist : off_dist + history_size] = np.arange(history_size - 1, -1, -1, dtype=np.int32)
        if extra_topk_lengths is not None:
            c_i32_np_mb[off_e_mb : off_e_mb + top_k] = np.arange(top_k, dtype=np.int32)
        if not paged_sel and batch > 1:
            c_i32_np_mb[off_req_slot_mb : off_req_slot_mb + batch] = np.arange(batch, dtype=np.int32) * slot_cap
        c_bf16_np_mb = np.zeros(48, dtype=np.uint16)
        c_bf16_np_mb[0] = 0x0000
        c_bf16_np_mb[16] = 0x3F80
        c_bf16_np_mb[32] = (np.array([-3e38], dtype=np.float32).view(np.uint32)[0] >> 16) & 0xFFFF
        if req_batch >= 4:
            b_list = list(range(core * req_batch // 4, (core + 1) * req_batch // 4))
            t_list = list(range(req_rows))
        else:
            b_list = [core // 2]
            t_list = [0, 1, 2, 3] if core % 2 == 0 else [4, 5, 6, 7]
        band_np = np.zeros((len(t_list), req_win_total), dtype=np.float32)
        for ti_l, t_step in enumerate(t_list):
            band_np[ti_l, t_step : t_step + kv_rows] = 1.0
        band_u16 = (band_np.view(np.uint32) >> 16).astype(np.uint16)

        # I32[C_i32] packed 32B-aligned int32/fp32 constants loaded in one contiguous burst.
        CONST_I32 = ax.dsl.from_numpy(c_i32_np_mb)
        # I16[48] packed 32B-aligned bf16 constants loaded in one contiguous burst.
        CONST_BF16 = ax.dsl.from_numpy(c_bf16_np_mb.view(np.int16))
        # BF16[Tl,Wtot] static causal SWA band mask across owned request steps.
        BAND_MASK = ax.dsl.from_numpy(band_u16.view(np.int16)).view(ax.bf16)
        ZERO_U8 = ax.dsl.zeros((1,), ax.uint8)
        ONE_U8 = ax.dsl.ones((1,), ax.uint8)
        ZERO_I32 = CONST_I32[0:1]
        ONE_I32 = CONST_I32[8:9]
        QUERY_SCALE = CONST_I32[16:17].view(ax.fp32)
        ROPE_SIGNS = CONST_I32[24:26].view(ax.fp32).reshape(1, 1, 1, 2)
        ROPE_INV_SIGNS = CONST_I32[32:34].view(ax.fp32).reshape(1, 1, 1, 2)
        if ratio == 2 and not paged_sel:
            TWO_F32 = CONST_I32[48:49].view(ax.fp32)
        REV_HIST_ORDER = CONST_I32[off_rev : off_rev + history_size]
        REV_HIST_DIST = CONST_I32[off_dist : off_dist + history_size]
        if extra_topk_lengths is not None:
            EXTRA_OFFSETS = CONST_I32[off_e_mb : off_e_mb + top_k]
        if not paged_sel and batch > 1:
            REQ_SLOT_BASES = CONST_I32[off_req_slot_mb : off_req_slot_mb + batch]
        ZERO_BF16 = CONST_BF16[0:1].view(ax.bf16)
        ONE_BF16 = CONST_BF16[16:17].view(ax.bf16)
        MASKED_LOGIT = CONST_BF16[32:33].view(ax.bf16)

        sw_width = m * dim
        ss_width = m * (dim // 32)
        q_bf16_start = (sw_width + ss_width + 1) // 2
        q_bf16_stop = q_bf16_start + m * q_dim

        q_shared = ax.dsl.create_tensor((rows, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        # BF16[M,Q] peer normalized query latents loaded into SHARED_OCM first so WqB starts immediately.
        ax.dsl.load(cache_bf16[packet_row, q_bf16_start:q_bf16_stop].reshape(m, q_dim), r=q_shared[seg])
        sh_cos = ax.dsl.create_tensor((rows, 1, cos.shape[-1], 1), cos.dtype, ax.MemoryType.SHARED_OCM)
        sh_sin = ax.dsl.create_tensor((rows, 1, sin.shape[-1], 1), sin.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub = [q_shared, sh_cos, sh_sin]
        if core == 1:
            # FP32[T,1,P,1] rotary cosines loaded once by Core 1 into SHARED_OCM.
            ax.dsl.load(cos.reshape(rows, 1, -1, 1), r=sh_cos)
        elif core == 2:
            # FP32[T,1,P,1] rotary sines loaded once by Core 2 into SHARED_OCM.
            ax.dsl.load(sin.reshape(rows, 1, -1, 1), r=sh_sin)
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
                # MXFP4[OCc,Kb/2] owned 4-head WqB IC-block weights streamed uninterrupted into LOCAL_OCM.
                w_blk = ax.dsl.load(wqb[b_sl, q_cols, :]).reshape(local_heads * dim, wqb.shape[-1])
                qb_panels.append((slice(ic_block * ic_tile, (ic_block + 1) * ic_tile), w_blk, s_blks[ic_block]))
        else:
            # MXFP4[OCc,Q/2] owned 4-head WqB weights streamed into LOCAL_OCM.
            w_blk = ax.dsl.load(wqb[q_cols])
            # E8M0[OCc,Q/32] owned 4-head WqB scales streamed into LOCAL_OCM.
            s_blk = ax.dsl.load(sqb[q_cols])
            qb_panels.append((slice(0, q_dim), w_blk, s_blk))
        publish(wait_for=meta_pub)

        qr_shared = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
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
        rope(q_local.reshape(rows, local_heads, dim), sh_cos, signed_sine, scale=QUERY_SCALE, r=qr_shared[:, head])

        # Load attention metadata & peer SWA packet during WqB CONV so Main KV gathers cannot hoist ahead of WqB.
        sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
        sh_sel = ax.dsl.create_tensor((rows, top_k), selection.dtype, ax.MemoryType.SHARED_OCM)
        sh_swa_pages = ax.dsl.create_tensor((rows, kv_rows), swa_page_indices.dtype, ax.MemoryType.SHARED_OCM)
        sh_swa_lens = ax.dsl.create_tensor((rows,), swa_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
        sh_sw = ax.dsl.create_tensor((rows, dim), cache_fp8.dtype, ax.MemoryType.SHARED_OCM)
        sh_ss = ax.dsl.create_tensor((rows, dim // 32), ax.uint8, ax.MemoryType.SHARED_OCM)
        pub_qr = [qr_shared, sh_sinks, sh_sel, sh_swa_pages, sh_swa_lens, sh_sw, sh_ss]
        if core == 0:
            # BF16[Hr] rank attention sink logits loaded once by Core 0 into SHARED_OCM.
            load_sink_bf16(sink, r=sh_sinks)
        elif core == 2:
            # I32[T,128] paged SWA physical slot IDs loaded in one burst by Core 2.
            ax.dsl.load(swa_page_indices[:, :kv_rows], r=sh_swa_pages)
            # I32[T] valid SWA window lengths loaded once by Core 2.
            ax.dsl.load(swa_topk_lengths, r=sh_swa_lens)
        elif core == 3:
            # I32[T,K] selected compressed IDs or physical slots loaded in one burst by Core 3.
            ax.dsl.load(selection[:, :top_k], r=sh_sel)
        if not paged_sel:
            sh_positions = ax.dsl.create_tensor((rows,), positions.dtype, ax.MemoryType.SHARED_OCM)
            pub_qr.append(sh_positions)
            if core == 0:
                # I32[T] step positions loaded once by Core 0 into SHARED_OCM.
                ax.dsl.load(positions, r=sh_positions)
            if valid_lengths is not None:
                sh_valid_lens = ax.dsl.create_tensor((rows,), valid_lengths.dtype, ax.MemoryType.SHARED_OCM)
                pub_qr.append(sh_valid_lens)
                if core == 0:
                    # I32[T] host-bounded visible compressed lengths loaded once by Core 0.
                    ax.dsl.load(valid_lengths, r=sh_valid_lens)
            if shocm_slots_mb:
                slot_step = (total_slots + 3) // 4
                slot_sl = slice(core * slot_step, min((core + 1) * slot_step, total_slots))
                sh_slots = ax.dsl.create_tensor((total_slots,), ax.int32, ax.MemoryType.SHARED_OCM)
                if slot_sl.start < slot_sl.stop:
                    # I32[Sc] contiguous slot-table shard preloaded into SHARED_OCM.
                    ax.dsl.load(slots_1d[slot_sl], r=sh_slots[slot_sl])
                pub_qr.append(sh_slots)
        if extra_topk_lengths is not None:
            sh_extra_lens = ax.dsl.create_tensor((rows,), extra_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
            pub_qr.append(sh_extra_lens)
            if core == 1:
                # I32[T] active Top-K prefix lengths loaded once by Core 1.
                ax.dsl.load(extra_topk_lengths, r=sh_extra_lens)
        # U8[M*(D+D/32)] peer SWA payload and scales unpacked into LOCAL_OCM in one burst.
        sw_pkt = ax.dsl.load(cache_u8[packet_row, : sw_width + ss_width]).reshape(-1)
        sw = sw_pkt[:sw_width].view(cache_fp8.dtype).reshape(m, dim)
        ss = sw_pkt[sw_width:].reshape(m, dim // 32)
        # U8[M,D] peer SWA payload staged into SHARED_OCM for request-level reuse.
        ax.dsl.add(sw.view(ax.uint8), ZERO_U8, r=sh_sw.view(ax.uint8)[seg])
        # U8[M,D/32] peer SWA scales staged into SHARED_OCM for request-level reuse.
        ax.dsl.add(ss, ZERO_U8, r=sh_ss[seg])

        publish(*pub_qr)
        if req_batch == 2:
            sh_hist_pay = ax.dsl.create_tensor((2, history_size, dim), swa.dtype, ax.MemoryType.SHARED_OCM)
            sh_hist_sc = ax.dsl.create_tensor((2, history_size, dim // 32), swa_scale.dtype, ax.MemoryType.SHARED_OCM)
            sh_hist_mask = ax.dsl.create_tensor((2, history_size), ax.uint8, ax.MemoryType.SHARED_OCM)
            if core in (0, 2):
                hb = core // 2
                row0 = hb * req_m
                hist_rev = sh_swa_pages[row0 : row0 + 1, 1:kv_rows].reshape(history_size)
                # I32[127] chronological historical physical SWA slots for request hb.
                hist_pages = ax.dsl.index_select(hist_rev, REV_HIST_ORDER, dim=0)
                # I32[127] address-safe historical physical SWA slots.
                safe_hist = ax.dsl.maximum(hist_pages, ZERO_I32)
                # I32[127] negative-slot indicator for historical prefix.
                h_clip = ax.dsl.clip(hist_pages, min=-1, max=0)
                # U8[127] nonnegative historical slot mask.
                h_pres = ax.dsl.add(h_clip, ONE_I32, output_dtype=ax.uint8)
                # I32[1] valid prefix history count before token 0 of request hb.
                h_len_i32 = ax.dsl.sub(sh_swa_lens[row0 : row0 + 1], ONE_I32)
                # U8[127] saturated distance to prefix history length limit.
                h_rem = ax.dsl.sub(h_len_i32, REV_HIST_DIST, output_dtype=ax.uint8)
                # U8[127] in-window prefix history mask.
                h_use = ax.dsl.minimum(h_rem, ONE_U8)
                # U8[127] combined historical validity mask published to SHARED_OCM.
                ax.dsl.mul(h_pres, h_use, output_dtype=ax.uint8, r=sh_hist_mask[hb : hb + 1].reshape(history_size))
                # E4M3[127,D] unique historical SWA payload gathered ONCE via tensor descriptor for request hb.
                swa_desc.load((safe_hist, 0), r=sh_hist_pay[hb : hb + 1].reshape(history_size, dim))
                # U8[127,D/32] unique historical SWA scales gathered ONCE via tensor descriptor for request hb.
                swa_scale_desc.load((safe_hist, 0), r=sh_hist_sc[hb : hb + 1].reshape(history_size, dim // 32))
            publish(sh_hist_pay, sh_hist_sc, sh_hist_mask)

        slots_src_mb = sh_slots if (not paged_sel and shocm_slots_mb) else slots_1d
        sinks_col = sh_sinks.reshape(heads_r, 1)
        contexts = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)

        # Build flat owned token schedule [(b_i, ti_l, t_step, g_idx, phys, extra_mask, main_bias)] for 1-ahead prefetch.
        req_tokens = []
        for b_i in b_list:
            b_toks = []
            for ti_l, t_step in enumerate(t_list):
                p_idx = t_step // req_m
                r_idx = t_step % req_m
                g_idx = p_idx * m + b_i * req_m + r_idx
                g_row = slice(g_idx, g_idx + 1)
                sel_ids = sh_sel[g_row].reshape(top_k)
                if paged_sel:
                    # I32[K] address-safe physical main slots for query g_idx.
                    phys = ax.dsl.maximum(sel_ids, ZERO_I32)
                    # I32[K] negative-slot indicator.
                    id_clip = ax.dsl.clip(sel_ids, min=-1, max=0)
                    # U8[K] valid physical selection mask.
                    extra_mask = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8)
                else:
                    # I32[1] causal uncompressed token count.
                    length = ax.dsl.add(sh_positions[g_row], ONE_I32)
                    if ratio == 2:
                        # I32[1] causal compressed pair count.
                        length = ax.dsl.div(
                            length, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1
                        )
                    if valid_lengths is not None:
                        # I32[1] host-bounded visible compressed length.
                        length = ax.dsl.minimum(length, sh_valid_lens[g_row])
                    # I32[K] nonnegative lower-bound check.
                    lower = ax.dsl.add(sel_ids, ONE_I32)
                    # I32[K] causal upper-bound check.
                    upper = ax.dsl.sub(length, sel_ids)
                    # I32[K] binary lower-bound indicator.
                    lower = ax.dsl.clip(lower, min=0, max=1)
                    # I32[K] binary upper-bound indicator.
                    upper = ax.dsl.clip(upper, min=0, max=1)
                    # U8[K] valid logical selection mask.
                    extra_mask = ax.dsl.mul(lower, upper, output_dtype=ax.uint8)
                if extra_topk_lengths is not None:
                    # U8[K] saturated distance to active Top-K prefix end.
                    remaining = ax.dsl.sub(sh_extra_lens[g_row], EXTRA_OFFSETS, output_dtype=ax.uint8)
                    # U8[K] combined compressed-key validity mask.
                    ax.dsl.minimum(extra_mask, remaining, r=extra_mask)
                if not paged_sel:
                    # I32[K] address-safe logical main IDs.
                    safe = ax.dsl.mul(sel_ids, extra_mask, output_dtype=ax.int32)
                    if batch > 1 and b_i > 0:
                        # I32[K] request-shifted flat slot table offsets.
                        safe = ax.dsl.add(safe, REQ_SLOT_BASES[b_i : b_i + 1])
                    # I32[K] mapped physical main KV slots.
                    phys = ax.dsl.index_select(slots_src_mb, safe, dim=0)
                # BF16[1,K] invalid compressed key flags.
                m_drop = ax.dsl.sub(ONE_U8, extra_mask.reshape(1, top_k), output_dtype=ax.bf16)
                # BF16[1,K] additive compressed key mask bias.
                m_bias = ax.dsl.mul(m_drop, MASKED_LOGIT)
                b_toks.append((ti_l, t_step, g_idx, g_row, phys, extra_mask, m_bias))
            req_tokens.append((b_i, b_toks))

        # Fully double-buffered 3-stage pipeline + once-per-request transposed SWA keys (~3.7 MB LOCAL_OCM).
        m_pay_bufs = [ax.dsl.create_tensor((top_k, main.shape[1]), main.dtype) for _ in range(2)]
        m_sc_bufs = [ax.dsl.create_tensor((top_k, dim // 16), main_scale.dtype) for _ in range(2)]
        m_keys_bufs = [ax.dsl.create_tensor((top_k, dim), ax.bf16) for _ in range(2)]
        num_bufs = [ax.dsl.create_tensor((heads_r, dim), ax.bf16) for _ in range(2)]
        win_pay = ax.dsl.create_tensor((req_win_total, dim), swa.dtype)
        win_sc = ax.dsl.create_tensor((req_win_total, dim // 32), swa_scale.dtype)
        win_keys = ax.dsl.create_tensor((req_win_total, dim), ax.bf16)
        win_keys_t = ax.dsl.create_tensor((dim, req_win_total), ax.bf16)
        q_req = ax.dsl.create_tensor((len(t_list), heads_r, dim), ax.bf16)

        # Prefetch first token's Main KV payload & scales into slot 0 before entering the request loop.
        first_phys = req_tokens[0][1][0][4]
        # U8[K,D/2] 1-ahead prefetched NVFP4 main payload via tensor descriptor for initial query.
        main_desc.load((first_phys, 0), r=m_pay_bufs[0])
        # E4M3[K,D/16] 1-ahead prefetched NVFP4 main scales via tensor descriptor for initial query.
        main_scale_desc.load((first_phys, 0), r=m_sc_bufs[0])

        tok_seq = 0
        woa_panels = []
        wob_a_rows, wob_b_rows = (1024, 256) if rows >= 64 else (640, 640)
        for req_idx, (b_i, b_toks) in enumerate(req_tokens):
            n_tok = len(b_toks)
            if req_batch >= 4:
                row0 = b_i * req_m
                hist_rev = sh_swa_pages[row0 : row0 + 1, 1:kv_rows].reshape(history_size)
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
                # E4M3[127,D] unique historical SWA payload gathered ONCE per request via tensor descriptor.
                swa_desc.load((safe_hist, 0), r=win_pay[:history_size])
                # U8[127,D/32] unique historical SWA scales gathered ONCE per request via tensor descriptor.
                swa_scale_desc.load((safe_hist, 0), r=win_sc[:history_size])
            else:
                h_mask = sh_hist_mask[b_i : b_i + 1].reshape(history_size)
                # U8[127,D] shared historical SWA payload copied from SHARED_OCM.
                ax.dsl.add(
                    sh_hist_pay.view(ax.uint8)[b_i : b_i + 1].reshape(history_size, dim),
                    ZERO_U8,
                    r=win_pay.view(ax.uint8)[:history_size],
                )
                # U8[127,D/32] shared historical SWA scales copied from SHARED_OCM.
                ax.dsl.add(sh_hist_sc[b_i : b_i + 1].reshape(history_size, dim // 32), ZERO_U8, r=win_sc[:history_size])
            h_col = h_mask.reshape(history_size, 1)
            h_bytes = win_pay.view(ax.uint8)[:history_size]
            # U8[127,D] masked historical SWA payload clearing invalid slots in-place.
            ax.dsl.mul(h_bytes, h_col, output_dtype=ax.uint8, r=h_bytes)
            # U8[127,D/32] masked historical SWA scales clearing invalid slots in-place.
            ax.dsl.mul(win_sc[:history_size], h_col, output_dtype=ax.uint8, r=win_sc[:history_size])
            for p in range(4):
                src_sl = slice(p * m + b_i * req_m, p * m + (b_i + 1) * req_m)
                dst_sl = slice(history_size + p * req_m, history_size + (p + 1) * req_m)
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

            for ti_l, _, _, g_row, _, _, _ in b_toks:
                # BF16[1,Hr,D] query row packed contiguously for batched SWA QK.
                ax.dsl.add(qr_shared[g_row], ZERO_BF16, r=q_req[ti_l : ti_l + 1])

            req_valid = ax.dsl.create_tensor((1, req_win_total), ax.bf16)
            # BF16[1,127] valid historical prefix flags.
            ax.dsl.add(h_mask.reshape(1, history_size), ZERO_U8, output_dtype=ax.bf16, r=req_valid[:, :history_size])
            # BF16[1,T_req] active speculative step flags.
            ax.dsl.expand(ONE_BF16, shape=(1, req_rows), r=req_valid[:, history_size:req_win_live])
            if req_win_total > req_win_live:
                # BF16[1,Wpad] zero validity flags for alignment padding.
                ax.dsl.expand(ZERO_BF16, shape=(1, req_win_total - req_win_live), r=req_valid[:, req_win_live:])
            # BF16[Tl,Wtot] exact per-token causal SWA validity mask.
            full_mask = ax.dsl.mul(BAND_MASK, req_valid, output_dtype=ax.bf16)
            # BF16[Tl,Wtot] invalid SWA lane indicator.
            win_drop = ax.dsl.sub(ONE_BF16, full_mask, output_dtype=ax.bf16)
            # BF16[Tl,1,Wtot] additive SWA mask bias.
            swa_bias = ax.dsl.mul(win_drop, MASKED_LOGIT).reshape(n_tok, 1, req_win_total)

            swa_scores = linear(
                q_req.reshape(n_tok * heads_r, dim),
                win_pay,
                win_sc.view(ax.mxe8m0),
                oc_tile=req_qk_oc_tile,
                output_dtype=ax.bf16,
            ).reshape(n_tok, heads_r, req_win_total)
            # BF16[Wtot,D] shared request SWA values dequantized on TENG in parallel with native MXFP8 SWA QK.
            ax.dsl.dequantize(win_pay, win_sc, format=ax.mxfp8_e4m3, r=win_keys)
            # BF16[D,Wtot] request SWA values transposed ONCE per request avoiding per-token DAU transpose.
            ax.dsl.transpose(win_keys, perm=(1, 0), r=win_keys_t)

            for ti_l, _, _, g_row, _, extra_mask, m_bias in b_toks:
                slot = tok_seq & 1
                next_slot = slot ^ 1
                tok_seq += 1
                m_pay, m_sc = m_pay_bufs[slot], m_sc_bufs[slot]
                m_keys_cur = m_keys_bufs[slot]
                num_cur = num_bufs[slot]
                # Issue 1-ahead Main KV prefetch into alternating slot (or WoA on final token; WoB overlaps WoA CONV).
                has_next_tok = ti_l + 1 < n_tok
                has_next_req = req_idx + 1 < len(req_tokens)
                if has_next_tok:
                    n_phys = b_toks[ti_l + 1][4]
                    # U8[K,D/2] 1-ahead gathered NVFP4 main payload via tensor descriptor for next query.
                    main_desc.load((n_phys, 0), r=m_pay_bufs[next_slot])
                    # E4M3[K,D/16] 1-ahead gathered NVFP4 main scales via tensor descriptor for next query.
                    main_scale_desc.load((n_phys, 0), r=m_sc_bufs[next_slot])
                elif has_next_req:
                    n_phys = req_tokens[req_idx + 1][1][0][4]
                    # U8[K,D/2] 1-ahead gathered NVFP4 main payload via tensor descriptor for next request's first query.
                    main_desc.load((n_phys, 0), r=m_pay_bufs[next_slot])
                    # E4M3[K,D/16] 1-ahead gathered NVFP4 main scales via tensor descriptor for next request's first query.
                    main_scale_desc.load((n_phys, 0), r=m_sc_bufs[next_slot])
                else:
                    if own_start < own_stop:
                        # E8M0[OCc,Kg/32] owned WoA scale shard streamed behind final Main KV gather.
                        soa_own = ax.dsl.load(soa[own_start:own_stop])
                    for group in range(group_begin, group_end):
                        start = max(own_start, group * group_width)
                        stop = min(own_stop, (group + 1) * group_width)
                        for left in range(start, stop, 512):
                            block = slice(left, min(left + 512, stop))
                            # MXFP4[OCp,Kg/2] 512-row WoA panel streamed behind final Main KV gather.
                            woa_w = ax.dsl.load(woa[block])
                            woa_s = soa_own[block.start - own_start : block.stop - own_start]
                            woa_panels.append((group, block, woa_w, woa_s))

                scale_bytes = m_sc.view(ax.uint8)
                # U8[K,D/16] masked scale bytes clearing padded entries before QK and decode.
                ax.dsl.mul(scale_bytes, extra_mask.reshape(top_k, 1), output_dtype=ax.uint8, r=scale_bytes)
                # Separate per-token SSA scores_t prevents cross-token exp_and_sum Tee-fusion aliasing.
                scores_t = ax.dsl.create_tensor((heads_r, req_score_stride), ax.bf16)
                # BF16[Hr,Wtot] masked SWA QK logits staged into token scores buffer.
                ax.dsl.add(
                    swa_scores[ti_l : ti_l + 1].reshape(heads_r, req_win_total),
                    swa_bias[ti_l : ti_l + 1].reshape(1, req_win_total),
                    output_dtype=ax.bf16,
                    r=scores_t[:, :req_win_total],
                )
                # BF16[Hr,K] Main QK accumulator initialized with compressed key mask bias.
                ax.dsl.expand(m_bias, shape=(heads_r, top_k), r=scores_t[:, req_win_total:req_key_count])
                m_pay_nv = m_pay.view(datatype.nvfp4_x2) if m_pay.dtype == ax.uint8 else m_pay
                linear(
                    q_req[ti_l : ti_l + 1].reshape(heads_r, dim),
                    m_pay_nv,
                    m_sc,
                    weight_scale2=None,  # Dynamic NVFP4 Main-KV has scale2=1.0, NOT weight scale2=1/64
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=scores_t[:, req_win_total:req_key_count],
                )
                # BF16[K,D] decoded compressed keys overlapped on TENG with native NVFP4 Main QK.
                ax.dsl.dequantize(m_pay, m_sc, format=ax.nvfp4, r=m_keys_cur)
                # BF16[Hr,1] per-head attention sink column.
                ax.dsl.expand(sinks_col, shape=(heads_r, 1), r=scores_t[:, req_key_count:req_score_width])
                if req_norm_width > req_score_width:
                    # BF16[Hr,Spad] masked alignment padding lanes.
                    ax.dsl.expand(
                        MASKED_LOGIT,
                        shape=(heads_r, req_norm_width - req_score_width),
                        r=scores_t[:, req_score_width:req_norm_width],
                    )
                subtract_row_max(scores_t[:, :req_norm_width])
                weights_t, den_t = exp_and_sum(scores_t[:, :req_score_width], weight_width=req_key_count)
                den_t = den_t.reshape(heads_r, 1)
                linear(
                    weights_t[:, :req_win_total],
                    win_keys_t,
                    output_dtype=ax.bf16,
                    r=num_cur,
                )
                # BF16[Hr,D] compressed Main value aggregation accumulated into num_cur.
                ax.dsl.matmul(
                    weights_t[:, req_win_total:req_key_count],
                    m_keys_cur,
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=num_cur,
                )
                # BF16[Hr,D] normalized context for owned query g_idx.
                ctx_j = ax.dsl.div(num_cur, den_t, output_dtype=ax.bf16)
                rope(ctx_j.reshape(1, heads_r, dim), sh_cos[g_row], inverse_sine[g_row], r=contexts[g_row])

        publish(contexts)
        # Load WoB uninterrupted right after attention OCM frees, overlapped with WoA CONV and SWA scatter.
        if wob_two_blocks:
            oc_a = slice(oc_cols.start, oc_cols.start + wob_a_rows)
            oc_b = slice(oc_cols.start + wob_a_rows, oc_cols.stop)
            # E8M0[D/4,Kb/32] WoB IC-block 0 scales streamed concurrently with WoA CONV.
            wob_s0 = ax.dsl.load(sob[:1, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
            # E8M0[D/4,Kb/32] WoB IC-block 1 scales streamed concurrently with WoA CONV.
            wob_s1 = ax.dsl.load(sob[1:2, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
            # MXFP4[OCa,Kb/2] WoB IC-block 0 leading panel streamed concurrently with WoA CONV.
            wob_w0_a = ax.dsl.load(wob[:1, oc_a, :].reshape(wob_a_rows, wob.shape[-1]))
            # MXFP4[OCb,Kb/2] WoB IC-block 0 trailing panel streamed concurrently with WoA CONV.
            wob_w0_b = ax.dsl.load(wob[:1, oc_b, :].reshape(wob_b_rows, wob.shape[-1]))
            # MXFP4[OCa,Kb/2] WoB IC-block 1 leading panel streamed concurrently with WoA CONV.
            wob_w1_a = ax.dsl.load(wob[1:2, oc_a, :].reshape(wob_a_rows, wob.shape[-1]))
            # MXFP4[OCb,Kb/2] WoB IC-block 1 trailing panel streamed concurrently with WoA CONV.
            wob_w1_b = ax.dsl.load(wob[1:2, oc_b, :].reshape(wob_b_rows, wob.shape[-1]))
        elif len(wob.shape) == 3 and wob.shape[0] > 1:
            wob_blocks = []
            for ic_block in range(wob.shape[0]):
                b_sl = slice(ic_block, ic_block + 1)
                # MXFP4[D/4,Kb/2] WoB IC-block weights streamed concurrently with WoA CONV.
                w_b = ax.dsl.load(wob[b_sl, oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
                # E8M0[D/4,Kb/32] WoB IC-block scales streamed concurrently with WoA CONV.
                s_b = ax.dsl.load(sob[b_sl, oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
                wob_blocks.append((w_b, s_b))
        else:
            # MXFP4[D/4,K/2] single-block WoB weights streamed concurrently with WoA CONV.
            wob_w0 = ax.dsl.load(wob[..., oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
            # E8M0[D/4,K/32] single-block WoB scales streamed concurrently with WoA CONV.
            wob_s0 = ax.dsl.load(sob[..., oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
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
        local_branch = sh_branch[:, oc_cols]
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
                r=local_branch[:, :wob_a_rows],
            )
            linear(
                grouped[:, :ic_half],
                wob_w0_b,
                wob_s0[wob_a_rows:],
                m_tile=wob_b_m,
                k_tile=wob_k_tile,
                output_dtype=ax.bf16,
                r=local_branch[:, wob_a_rows:],
            )
            linear(
                grouped[:, ic_half:],
                wob_w1_a,
                wob_s1[:wob_a_rows],
                oc_tile=wob_a_oc,
                k_tile=wob_k_tile,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=local_branch[:, :wob_a_rows],
            )
            linear(
                grouped[:, ic_half:],
                wob_w1_b,
                wob_s1[wob_a_rows:],
                m_tile=wob_b_m,
                k_tile=wob_k_tile,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=local_branch[:, wob_a_rows:],
            )
        elif len(wob.shape) == 3 and wob.shape[0] > 1:
            ic_step = grouped.shape[-1] // wob.shape[0]
            for ic_idx, (w_b, s_b) in enumerate(wob_blocks):
                linear(
                    grouped[:, ic_idx * ic_step : (ic_idx + 1) * ic_step],
                    w_b,
                    s_b,
                    output_dtype=ax.bf16,
                    output_add_assign=ic_idx != 0,
                    r=local_branch,
                )
        else:
            linear(grouped, wob_w0, wob_s0, k_tile=512, output_dtype=ax.bf16, r=local_branch)
        publish(sh_branch)
        # BF16[M,D] contiguous owned rows of TP4 partial WoB output stored in one burst per core.
        ax.dsl.store(sh_branch[seg], r=attn_partial[seg])
        return attn_partial

    use_range_loop = m > 2
    single_req_shared = (not use_range_loop) and (req_rows == rows)
    rev_hist_np = np.arange(126 - h.start, 126 - h.stop, -1, dtype=np.int32)
    off_w = 56 if (ratio == 2 and not paged_sel) else 48
    off_rev_h = off_w + ((kv_rows + 7) // 8) * 8
    off_rev_w = off_rev_h + (((len(rev_hist_np) + 7) // 8) * 8 if single_req_shared else 0)
    off_e = off_rev_w + (((kv_rows + 7) // 8) * 8 if single_req_shared else 0)
    off_req_slot = off_e + (((top_k + 7) // 8) * 8 if extra_topk_lengths is not None else 0)
    c_i32_len = off_req_slot + (((m + 7) // 8) * 8 if (not paged_sel and batch > 1) else 0) + 16
    c_i32_np = np.zeros(c_i32_len, dtype=np.int32)
    c_i32_np[0] = 0
    c_i32_np[8] = 1
    c_i32_np[16] = np.array([dim**-0.5], dtype=np.float32).view(np.int32)[0]
    c_i32_np[24:26] = ROPE_FORWARD_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[32:34] = ROPE_INVERSE_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    if ratio == 2 and not paged_sel:
        c_i32_np[40] = np.array([2.0], dtype=np.float32).view(np.int32)[0]
    c_i32_np[off_w : off_w + kv_rows] = np.arange(kv_rows, dtype=np.int32)
    if single_req_shared:
        c_i32_np[off_rev_h : off_rev_h + len(rev_hist_np)] = rev_hist_np
        c_i32_np[off_rev_w : off_rev_w + kv_rows] = np.arange(kv_rows - 1, -1, -1, dtype=np.int32)
    if extra_topk_lengths is not None:
        c_i32_np[off_e : off_e + top_k] = np.arange(top_k, dtype=np.int32)
    if not paged_sel and batch > 1:
        c_i32_np[off_req_slot : off_req_slot + m] = np.repeat(np.arange(batch, dtype=np.int32) * slot_cap, m_req)
    off_loop = c_i32_len - 16
    c_i32_np[off_loop] = m
    c_bf16_np = np.zeros(32, dtype=np.uint16)
    c_bf16_np[0] = 0x0000
    c_bf16_np[16] = (np.array([-3e38], dtype=np.float32).view(np.uint32)[0] >> 16) & 0xFFFF
    # I32[C_i32] packed 32B-aligned int32/fp32 constants loaded in one contiguous SDMA burst.
    CONST_I32 = ax.dsl.from_numpy(c_i32_np)
    # I16[32] packed 32B-aligned bf16 constants loaded in one contiguous SDMA burst.
    CONST_BF16 = ax.dsl.from_numpy(c_bf16_np.view(np.int16))
    ZERO_U8 = ax.dsl.zeros((1,), ax.uint8)
    ONE_U8 = ax.dsl.ones((1,), ax.uint8)
    ZERO_I32 = CONST_I32[0:1]
    ONE_I32 = CONST_I32[8:9]
    QUERY_SCALE = CONST_I32[16:17].view(ax.fp32)
    ROPE_SIGNS = CONST_I32[24:26].view(ax.fp32).reshape(1, 1, 1, 2)
    ROPE_INV_SIGNS = CONST_I32[32:34].view(ax.fp32).reshape(1, 1, 1, 2)
    M_LIMIT = CONST_I32[off_loop : off_loop + 1]
    if ratio == 2 and not paged_sel:
        TWO_F32 = CONST_I32[40:41].view(ax.fp32)
    if single_req_shared:
        ZERO_BF16 = CONST_BF16[0:1].view(ax.bf16)
        REV_HIST_SLICE = CONST_I32[off_rev_h : off_rev_h + len(rev_hist_np)]
        REV_WIN_ORDER = CONST_I32[off_rev_w : off_rev_w + kv_rows]
    if not paged_sel and batch > 1:
        REQ_SLOT_BASE = CONST_I32[off_req_slot : off_req_slot + m]
    MASKED_LOGIT = CONST_BF16[16:17].view(ax.bf16)
    WINDOW_OFFSETS = CONST_I32[off_w : off_w + kv_rows]
    if extra_topk_lengths is not None:
        EXTRA_OFFSETS = CONST_I32[off_e : off_e + top_k]

    sw_width = m * dim
    ss_width = m * (dim // 32)
    q_bf16_start = (sw_width + ss_width + 1) // 2
    q_bf16_stop = q_bf16_start + m * q_dim

    q_shared = ax.dsl.create_tensor((rows, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    # BF16[M,Q] peer normalized query latents loaded into SHARED_OCM first so WqB starts without delay.
    ax.dsl.load(cache_bf16[packet_row, q_bf16_start:q_bf16_stop].reshape(m, q_dim), r=q_shared[seg])
    sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
    sh_cos = ax.dsl.create_tensor((rows, 1, cos.shape[-1], 1), cos.dtype, ax.MemoryType.SHARED_OCM)
    sh_sin = ax.dsl.create_tensor((rows, 1, sin.shape[-1], 1), sin.dtype, ax.MemoryType.SHARED_OCM)
    sh_sel = ax.dsl.create_tensor((rows, top_k), selection.dtype, ax.MemoryType.SHARED_OCM)
    meta_pub = [sh_sinks, sh_cos, sh_sin, sh_sel]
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
        # I32[T,K] selected compressed IDs or physical slots loaded in one contiguous burst by Core 3.
        ax.dsl.load(selection[:, :top_k], r=sh_sel)
    if not paged_sel and valid_lengths is not None:
        sh_valid_lens = ax.dsl.create_tensor((rows,), valid_lengths.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub.append(sh_valid_lens)
        if core == 0:
            # I32[T] host-bounded visible compressed lengths loaded once by Core 0.
            ax.dsl.load(valid_lengths, r=sh_valid_lens)
    if extra_topk_lengths is not None:
        sh_extra_lens = ax.dsl.create_tensor((rows,), extra_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub.append(sh_extra_lens)
        if core == 1:
            # I32[T] active Top-K prefix lengths loaded once by Core 1.
            ax.dsl.load(extra_topk_lengths, r=sh_extra_lens)
    if shocm_slots:
        slot_step = (total_slots + 3) // 4
        slot_sl = slice(core * slot_step, min((core + 1) * slot_step, total_slots))
        sh_slots = ax.dsl.create_tensor((total_slots,), ax.int32, ax.MemoryType.SHARED_OCM)
        if slot_sl.start < slot_sl.stop:
            # I32[Sc] contiguous slot-table shard preloaded into SHARED_OCM avoiding 4B DDR AxGather.
            ax.dsl.load(slots_1d[slot_sl], r=sh_slots[slot_sl])
        meta_pub.append(sh_slots)
    # U8[M*(D+D/32)] peer SWA payload and scales unpacked into LOCAL_OCM in one contiguous SDMA burst.
    sw_pkt = ax.dsl.load(cache_u8[packet_row, : sw_width + ss_width]).reshape(-1)
    sw = sw_pkt[:sw_width].view(cache_fp8.dtype).reshape(m, dim)
    ss = sw_pkt[sw_width:].reshape(m, dim // 32)
    if not paged_sel:
        sh_positions = ax.dsl.create_tensor((rows,), positions.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub.append(sh_positions)
        if core == 0:
            # I32[T] step positions loaded once by Core 0 into SHARED_OCM.
            ax.dsl.load(positions, r=sh_positions)
    sh_swa_pages = ax.dsl.create_tensor((rows, kv_rows), swa_page_indices.dtype, ax.MemoryType.SHARED_OCM)
    sh_swa_lens = ax.dsl.create_tensor((rows,), swa_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
    meta_pub.extend((sh_swa_pages, sh_swa_lens))
    if core == 2:
        # I32[T,128] paged SWA physical slot IDs loaded in one contiguous burst by Core 2.
        ax.dsl.load(swa_page_indices[:, :kv_rows], r=sh_swa_pages)
        # I32[T] valid SWA window lengths loaded once by Core 2.
        ax.dsl.load(swa_topk_lengths, r=sh_swa_lens)
    pub_early = (q_shared, *meta_pub)
    publish(*pub_early, wait_for=())

    qb_panels = []
    if len(wqb.shape) == 3:
        ic_tile = q_dim // wqb.shape[0]
        s_blks = []
        for ic_block in range(wqb.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # E8M0[OCc,Kb/32] owned 4-head WqB IC-block scales preloaded ahead of uninterrupted weight streaming.
            s_blks.append(ax.dsl.load(sqb[b_sl, q_cols, :]).reshape(local_heads * dim, sqb.shape[-1]))
        for ic_block in range(wqb.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # MXFP4[OCc,Kb/2] owned 4-head WqB IC-block weights streamed uninterrupted into LOCAL_OCM.
            w_blk = ax.dsl.load(wqb[b_sl, q_cols, :]).reshape(local_heads * dim, wqb.shape[-1])
            qb_panels.append((slice(ic_block * ic_tile, (ic_block + 1) * ic_tile), w_blk, s_blks[ic_block]))
    else:
        # MXFP4[OCc,Q/2] owned 4-head WqB weights streamed into LOCAL_OCM.
        w_blk = ax.dsl.load(wqb[q_cols])
        # E8M0[OCc,Q/32] owned 4-head WqB scales streamed into LOCAL_OCM.
        s_blk = ax.dsl.load(sqb[q_cols])
        qb_panels.append((slice(0, q_dim), w_blk, s_blk))
    publish(wait_for=pub_early)
    all_sinks = sh_sinks
    cosine = sh_cos
    sine = sh_sin
    own_sel = sh_sel[seg]
    if not paged_sel:
        own_positions = sh_positions[seg]
    if not paged_sel and valid_lengths is not None:
        own_valid_lens = sh_valid_lens[seg]
    if extra_topk_lengths is not None:
        own_extra_lens = sh_extra_lens[seg]
    own_swa_pages = sh_swa_pages[seg]
    own_swa_lens = sh_swa_lens[seg]
    if not single_req_shared:
        # I32[M,128] address-safe SWA physical slots prepared in 1 op.
        safe_swa_pages = ax.dsl.maximum(own_swa_pages, ZERO_I32)

    qr_shared = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    # FP32[T,1,P,2] signed inverse rotary sines.
    inverse_sine = ax.dsl.mul(sine, ROPE_INV_SIGNS, output_dtype=ax.fp32)
    q_local = ax.dsl.create_tensor((rows, local_heads * dim), ax.bf16)
    for ic_idx, (k_sl, w_blk, s_blk) in enumerate(qb_panels):
        linear(
            q_shared[:, k_sl],
            w_blk,
            s_blk,
            k_tile=640 if len(qb_panels) == 1 and q_dim > 640 else None,
            output_dtype=ax.bf16,
            output_add_assign=ic_idx != 0,
            r=q_local,
        )
    q_heads = q_local.reshape(rows, local_heads, dim)
    qr_dst = qr_shared[:, head]
    # FP32[T,1,P,2] signed forward rotary sines.
    signed_sine = ax.dsl.mul(sine, ROPE_SIGNS, output_dtype=ax.fp32)
    rope(q_heads, cosine, signed_sine, scale=QUERY_SCALE, r=qr_dst)

    pub_qr = [qr_shared]
    if single_req_shared:
        window = ax.dsl.create_tensor((127 + rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        hist_rev = sh_swa_pages[:1, 1:kv_rows].reshape(127)
        # I32[H] chronological historical SWA physical slots owned by this core.
        hist_slots = ax.dsl.index_select(hist_rev, REV_HIST_SLICE, dim=0)
        # I32[H] address-safe historical SWA physical slots.
        safe_hist = ax.dsl.maximum(hist_slots, ZERO_I32)
        # I32[H] negative-slot indicator for historical prefix.
        hist_clip = ax.dsl.clip(hist_slots, min=-1, max=0)
        # U8[H,1] valid historical slot mask clearing negative sentinel rows.
        hist_mask = ax.dsl.add(hist_clip, ONE_I32, output_dtype=ax.uint8).reshape(-1, 1)
        # E4M3[H,D] cooperative historical SWA payload gathered once via 1D vector tensor descriptor.
        past_kv = swa_desc.load((safe_hist, 0))
        # U8[H,D/32] cooperative historical SWA scales gathered once via 1D vector tensor descriptor.
        past_scale = swa_scale_desc.load((safe_hist, 0))
        past_bytes = past_kv.view(ax.uint8)
        # U8[H,D] masked historical SWA payload clearing invalid sentinel rows before decode.
        ax.dsl.mul(past_bytes, hist_mask, output_dtype=ax.uint8, r=past_bytes)
        # U8[H,D/32] masked historical SWA scales clearing invalid sentinel rows before decode.
        ax.dsl.mul(past_scale, hist_mask, output_dtype=ax.uint8, r=past_scale)
        # BF16[H,D] decoded prefix SWA keys in SHARED_OCM overlapped with WqB CONV.
        ax.dsl.dequantize(past_kv, past_scale, format=ax.mxfp8_e4m3, r=window[h])
        # BF16[M,D] decoded peer SWA keys in SHARED_OCM overlapped with WqB CONV.
        ax.dsl.dequantize(sw, ss, format=ax.mxfp8_e4m3, r=window[127 + seg.start : 127 + seg.stop])
        pub_qr.append(window)
    else:
        # I32[M] destination SWA physical slots loaded during WqB CONV.
        dest_swa = ax.dsl.load(swa_out_cache_loc[seg])
        # E4M3[SW,D] updated SWA payload cache overlapped with WqB CONV.
        ax.dsl.select_scatter(sw, dest_swa, dim=0, r=swa)
        # U8[SW,D/32] updated SWA scale cache overlapped with WqB CONV.
        ax.dsl.select_scatter(ss, dest_swa, dim=0, r=swa_scale)
        pub_qr.extend((swa, swa_scale))

    if paged_sel:
        # I32[M,K] address-safe compressed physical slots.
        safe_sel_pages = ax.dsl.maximum(own_sel, ZERO_I32)

    slots_src = sh_slots if shocm_slots else slots_1d
    if not use_range_loop:
        kv_meta = []
        phys_list = []
        for j in range(m):
            g_idx = core * m + j
            g_row = slice(g_idx, g_idx + 1)
            j_row = slice(j, j + 1)
            local_mask = ax.dsl.create_tensor((key_count,), ax.uint8)
            if not paged_sel:
                query_position = own_positions[j_row]
            ids = own_swa_pages[j_row].reshape(-1)
            length = own_swa_lens[j_row]
            # I32[128] negative-slot indicator.
            id_clip = ax.dsl.clip(ids, min=-1, max=0)
            # U8[128] nonnegative SWA slot mask.
            present = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8)
            # U8[128] saturated distance to SWA length limit.
            swa_rem = ax.dsl.sub(length, WINDOW_OFFSETS, output_dtype=ax.uint8)
            # U8[128] in-window SWA lane mask.
            usable = ax.dsl.minimum(swa_rem, ONE_U8)
            if single_req_shared:
                # U8[128] newest-first combined SWA validity mask.
                sw_mask_rev = ax.dsl.mul(present, usable, output_dtype=ax.uint8)
                # U8[128] chronological oldest-first SWA validity mask aligned with shared window.
                sw_mask = ax.dsl.index_select(sw_mask_rev, REV_WIN_ORDER, dim=0, r=local_mask[:kv_rows])
            else:
                # U8[128] combined SWA validity mask in LOCAL_OCM.
                sw_mask = ax.dsl.mul(present, usable, output_dtype=ax.uint8, r=local_mask[:kv_rows])

            extra_mask_out = local_mask[kv_rows:]
            ids = own_sel[j_row].reshape(-1)
            if paged_sel:
                phys = safe_sel_pages[j_row].reshape(-1)
                # I32[K] negative-slot indicator.
                id_clip = ax.dsl.clip(ids, min=-1, max=0)
                # U8[K] valid physical selection mask in LOCAL_OCM.
                extra_mask = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8, r=extra_mask_out)
            else:
                # I32[1] causal uncompressed token count.
                length = ax.dsl.add(query_position, ONE_I32)
                if ratio == 2:
                    # I32[1] causal compressed pair count.
                    length = ax.dsl.div(length, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
                if valid_lengths is not None:
                    # I32[1] host-bounded visible compressed length.
                    length = ax.dsl.minimum(length, own_valid_lens[j_row])
                # I32[K] nonnegative lower-bound check.
                lower = ax.dsl.add(ids, ONE_I32)
                # I32[K] causal upper-bound check.
                upper = ax.dsl.sub(length, ids)
                # I32[K] binary lower-bound indicator.
                lower = ax.dsl.clip(lower, min=0, max=1)
                # I32[K] binary upper-bound indicator.
                upper = ax.dsl.clip(upper, min=0, max=1)
                # U8[K] valid logical selection mask in LOCAL_OCM.
                extra_mask = ax.dsl.mul(lower, upper, output_dtype=ax.uint8, r=extra_mask_out)
            if extra_topk_lengths is not None:
                top_len = own_extra_lens[j_row]
                # U8[K] saturated distance to active Top-K prefix end.
                remaining = ax.dsl.sub(top_len, EXTRA_OFFSETS, output_dtype=ax.uint8)
                # U8[K] combined compressed-key validity mask in LOCAL_OCM.
                ax.dsl.minimum(extra_mask, remaining, r=extra_mask)
            if not paged_sel:
                # I32[K] address-safe main IDs.
                safe = ax.dsl.mul(ids, extra_mask, output_dtype=ax.int32)
                if batch > 1:
                    # I32[K] request-shifted flat slot table offsets.
                    safe = ax.dsl.add(safe, REQ_SLOT_BASE[j : j + 1])
                # I32[K] mapped physical main KV slots gathered on TENG when slots are in SHARED_OCM.
                phys = ax.dsl.index_select(slots_src, safe, dim=0)
            phys_list.append(phys)
            kv_meta.append((g_idx, g_row, local_mask, sw_mask, extra_mask))
        if m == 1:
            all_phys = phys_list[0]
        else:
            # I32[M*K] batched physical main KV slots across all M owned queries.
            all_phys = ax.dsl.concat(*phys_list, dim=0)

    publish(*pub_qr)

    if use_range_loop:
        contexts = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        own_qr = qr_shared[seg]
        own_cos = cosine[seg]
        own_inv_sin = inverse_sine[seg]
        own_ctx = contexts[seg]
        all_sinks_col = all_sinks.reshape(heads_r, 1)

        def run_query_reuse(j_idx, ctx_acc):
            local_mask = ax.dsl.create_tensor((key_count,), ax.uint8)
            if not paged_sel:
                # I32[1] query position for owned query j.
                query_position = ax.dsl.index_select(own_positions, j_idx, dim=0)
            # I32[128] paged SWA slot IDs for owned query j.
            swa_ids = ax.dsl.index_select(own_swa_pages, j_idx, dim=0).reshape(kv_rows)
            # I32[1] valid SWA length for owned query j.
            swa_len = ax.dsl.index_select(own_swa_lens, j_idx, dim=0)
            # I32[128] negative-slot indicator.
            id_clip = ax.dsl.clip(swa_ids, min=-1, max=0)
            # U8[128] nonnegative SWA slot mask.
            present = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8)
            # U8[128] saturated distance to SWA length limit.
            swa_rem = ax.dsl.sub(swa_len, WINDOW_OFFSETS, output_dtype=ax.uint8)
            # U8[128] in-window SWA lane mask.
            usable = ax.dsl.minimum(swa_rem, ONE_U8)
            # U8[128] combined SWA validity mask in LOCAL_OCM.
            sw_mask = ax.dsl.mul(present, usable, output_dtype=ax.uint8, r=local_mask[:kv_rows])

            extra_mask_out = local_mask[kv_rows:]
            # I32[K] selected IDs or physical slots for owned query j.
            sel_ids = ax.dsl.index_select(own_sel, j_idx, dim=0).reshape(top_k)
            if paged_sel:
                # I32[K] address-safe physical slots for owned query j.
                phys = ax.dsl.index_select(safe_sel_pages, j_idx, dim=0).reshape(top_k)
                # I32[K] negative-slot indicator.
                id_clip = ax.dsl.clip(sel_ids, min=-1, max=0)
                # U8[K] valid physical selection mask in LOCAL_OCM.
                extra_mask = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8, r=extra_mask_out)
            else:
                # I32[1] causal uncompressed token count.
                length = ax.dsl.add(query_position, ONE_I32)
                if ratio == 2:
                    # I32[1] causal compressed pair count.
                    length = ax.dsl.div(length, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
                if valid_lengths is not None:
                    # I32[1] host-bounded visible compressed length.
                    vlen = ax.dsl.index_select(own_valid_lens, j_idx, dim=0)
                    # I32[1] clamped visible compressed length.
                    length = ax.dsl.minimum(length, vlen)
                # I32[K] nonnegative lower-bound check.
                lower = ax.dsl.add(sel_ids, ONE_I32)
                # I32[K] causal upper-bound check.
                upper = ax.dsl.sub(length, sel_ids)
                # I32[K] binary lower-bound indicator.
                lower = ax.dsl.clip(lower, min=0, max=1)
                # I32[K] binary upper-bound indicator.
                upper = ax.dsl.clip(upper, min=0, max=1)
                # U8[K] valid logical selection mask in LOCAL_OCM.
                extra_mask = ax.dsl.mul(lower, upper, output_dtype=ax.uint8, r=extra_mask_out)
            if extra_topk_lengths is not None:
                # I32[1] active Top-K prefix length for owned query j.
                top_len = ax.dsl.index_select(own_extra_lens, j_idx, dim=0)
                # U8[K] saturated distance to active Top-K prefix end.
                remaining = ax.dsl.sub(top_len, EXTRA_OFFSETS, output_dtype=ax.uint8)
                # U8[K] combined compressed-key validity mask in LOCAL_OCM.
                ax.dsl.minimum(extra_mask, remaining, r=extra_mask)
            if not paged_sel:
                # I32[K] address-safe main IDs.
                safe = ax.dsl.mul(sel_ids, extra_mask, output_dtype=ax.int32)
                if batch > 1:
                    # I32[1] request slot-table base offset.
                    s_base = ax.dsl.index_select(REQ_SLOT_BASE, j_idx, dim=0)
                    # I32[K] request-shifted flat slot offsets.
                    safe = ax.dsl.add(safe, s_base)
                # I32[K] mapped physical main KV slots for owned query j.
                phys = ax.dsl.index_select(slots_src, safe, dim=0)

            keys = ax.dsl.create_tensor((key_count, dim), ax.bf16)
            swa_dest = keys[:kv_rows]
            # I32[128] SWA read indices for owned query j.
            sw_idx = ax.dsl.index_select(safe_swa_pages, j_idx, dim=0).reshape(kv_rows)
            # E4M3[128,D] SWA payload gathered via tensor descriptor for owned query j.
            sw_pay = swa_desc.load((sw_idx, 0))
            # U8[128,D/32] SWA scales gathered via tensor descriptor for owned query j.
            sw_sc = swa_scale_desc.load((sw_idx, 0))
            pay_bytes = sw_pay.view(ax.uint8)
            mask_col = sw_mask.reshape(kv_rows, 1)
            # U8[128,D] masked SWA payload bytes.
            ax.dsl.mul(pay_bytes, mask_col, output_dtype=ax.uint8, r=pay_bytes)
            # U8[128,D/32] masked SWA scale bytes.
            ax.dsl.mul(sw_sc, mask_col, output_dtype=ax.uint8, r=sw_sc)
            # BF16[128,D] decoded SWA keys in LOCAL_OCM.
            ax.dsl.dequantize(sw_pay, sw_sc, format=ax.mxfp8_e4m3, r=swa_dest)

            # U8[K,D/2] gathered NVFP4 main key payload via tensor descriptor for owned query j.
            m_pay = main_desc.load((phys, 0))
            # E4M3[K,D/16] gathered NVFP4 main key scales via tensor descriptor for owned query j.
            m_sc = main_scale_desc.load((phys, 0))
            scale_bytes = m_sc.view(ax.uint8)
            # U8[K,D/16] masked scale bytes clearing padded entries before decode.
            ax.dsl.mul(scale_bytes, extra_mask.reshape(top_k, 1), output_dtype=ax.uint8, r=scale_bytes)
            # BF16[K,D] decoded main keys in LOCAL_OCM.
            ax.dsl.dequantize(m_pay, m_sc, format=ax.nvfp4, r=keys[kv_rows:])

            # BF16[1,N] invalid key lane flags.
            dropped = ax.dsl.sub(ONE_U8, local_mask.reshape(1, key_count), output_dtype=ax.bf16)
            # BF16[1,N] additive key mask bias.
            key_bias = ax.dsl.mul(dropped, MASKED_LOGIT)
            # BF16[Hr,D] rotary query heads for owned query j.
            q_part = ax.dsl.index_select(own_qr, j_idx, dim=0).reshape(heads_r, dim)
            scores = ax.dsl.create_tensor((heads_r, score_stride), ax.bf16)
            logits = scores[:, :key_count]
            if accumulate_key_bias:
                # BF16[Hr,N] QK accumulator initialized with key mask bias.
                ax.dsl.expand(key_bias, shape=logits.shape, r=logits)
            linear(q_part, keys, output_dtype=ax.bf16, output_add_assign=accumulate_key_bias, r=logits)
            if not accumulate_key_bias:
                # BF16[Hr,N] masked QK logits when N is not 16-element aligned.
                ax.dsl.add(logits, key_bias, r=logits)
            # BF16[Hr,1] per-head attention sink column.
            ax.dsl.expand(all_sinks_col, shape=(heads_r, 1), r=scores[:, key_count:score_width])
            padding = scores[:, score_width:normalization_width]
            # BF16[Hr,Sn-N-1] masked alignment padding lanes.
            ax.dsl.expand(MASKED_LOGIT, shape=padding.shape, r=padding)
            subtract_row_max(scores[:, :normalization_width])
            weights, den = exp_and_sum(scores[:, :score_width], weight_width=key_count)
            den = den.reshape(heads_r, 1)
            # BF16[Hr,D] unnormalized PV context.
            num = ax.dsl.matmul(weights, keys, output_dtype=ax.bf16)
            # BF16[Hr,D] normalized context for owned query j.
            ctx_j = ax.dsl.div(num, den, output_dtype=ax.bf16)
            # FP32[1,1,P,1] rotary cosines for owned query j.
            cos_j = ax.dsl.index_select(own_cos, j_idx, dim=0)
            # FP32[1,1,P,2] inverse rotary sines for owned query j.
            inv_sin_j = ax.dsl.index_select(own_inv_sin, j_idx, dim=0)
            ctx_rot = rope(ctx_j.reshape(1, heads_r, dim), cos_j, inv_sin_j)
            # BF16[M,Hr,D] owned context row written into SHARED_OCM slice.
            ax.dsl.select_scatter(ctx_rot, j_idx, dim=0, r=ctx_acc)
            return (ctx_acc,)

        j_iter = ax.dsl.create_tensor((1,), ax.int32)
        # BF16[M,Hr,D] CSA Reuse contexts computed across all M owned queries.
        (own_ctx,) = ax.dsl.range(j_iter, ZERO_I32, M_LIMIT, ONE_I32, run_query_reuse, own_ctx)
        publish(contexts)

        woa_blocks = []
        for group in range(group_begin, group_end):
            start = max(own_start, group * group_width)
            stop = min(own_stop, (group + 1) * group_width)
            # E8M0[OCg,Kg/32] contiguous group WoA scale shard loaded after QK/PV.
            woa_s_grp = ax.dsl.load(soa[start:stop])
            for left in range(start, stop, 512):
                block = slice(left, min(left + 512, stop))
                rel_s = slice(block.start - start, block.stop - start)
                # MXFP4[OCp,Kg/2] WoA weight panel loaded after QK/PV frees LOCAL_OCM.
                woa_w = ax.dsl.load(woa[block])
                woa_blocks.append((group, block, woa_w, woa_s_grp[rel_s]))
        group_ic = woa.shape[-1]
        flat_contexts = contexts.reshape(rows, heads_r * dim)
        grouped = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        for group, block, woa_w, woa_s in woa_blocks:
            group_context = flat_contexts[:, group * group_ic : (group + 1) * group_ic]
            linear(group_context, woa_w, woa_s, output_dtype=ax.bf16, r=grouped[:, block])
        publish(grouped)

        sh_branch = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        local_branch = sh_branch[:, oc_cols]
        wob_ic_blocks = wob.shape[0] if (len(wob.shape) == 3 and wob.shape[0] > 1) else 1
        ic_step = woa.shape[0] // wob_ic_blocks
        if wob_two_blocks:
            oc_a = slice(oc_cols.start, oc_cols.start + 640)
            oc_b = slice(oc_cols.start + 640, oc_cols.stop)
            # E8M0[D/4,Kb/32] WoB IC-block 0 scales.
            wob_s0 = ax.dsl.load(sob[:1, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
            # E8M0[D/4,Kb/32] WoB IC-block 1 scales.
            wob_s1 = ax.dsl.load(sob[1:2, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
            # MXFP4[640,Kb/2] WoB IC-block 0 leading 640-OC panel.
            wob_w0_a = ax.dsl.load(wob[:1, oc_a, :].reshape(640, wob.shape[-1]))
            # MXFP4[640,Kb/2] WoB IC-block 0 trailing 640-OC panel.
            wob_w0_b = ax.dsl.load(wob[:1, oc_b, :].reshape(640, wob.shape[-1]))
            # MXFP4[640,Kb/2] WoB IC-block 1 leading 640-OC panel.
            wob_w1_a = ax.dsl.load(wob[1:2, oc_a, :].reshape(640, wob.shape[-1]))
            # MXFP4[640,Kb/2] WoB IC-block 1 trailing 640-OC panel.
            wob_w1_b = ax.dsl.load(wob[1:2, oc_b, :].reshape(640, wob.shape[-1]))
            g0, g1 = grouped[:, :ic_step], grouped[:, ic_step:]
            linear(g0, wob_w0_a, wob_s0[:640], output_dtype=ax.bf16, r=local_branch[:, :640])
            linear(g0, wob_w0_b, wob_s0[640:], output_dtype=ax.bf16, r=local_branch[:, 640:])
            linear(g1, wob_w1_a, wob_s1[:640], output_dtype=ax.bf16, output_add_assign=True, r=local_branch[:, :640])
            linear(g1, wob_w1_b, wob_s1[640:], output_dtype=ax.bf16, output_add_assign=True, r=local_branch[:, 640:])
        elif len(wob.shape) == 3 and wob.shape[0] > 1:
            for ic_idx in range(wob.shape[0]):
                b_sl = slice(ic_idx, ic_idx + 1)
                # MXFP4[D/4,Kb/2] WoB IC-block weights.
                w_b = ax.dsl.load(wob[b_sl, oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
                # E8M0[D/4,Kb/32] WoB IC-block scales.
                s_b = ax.dsl.load(sob[b_sl, oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
                linear(
                    grouped[:, ic_idx * ic_step : (ic_idx + 1) * ic_step],
                    w_b,
                    s_b,
                    output_dtype=ax.bf16,
                    output_add_assign=ic_idx != 0,
                    r=local_branch,
                )
        else:
            # MXFP4[D/4,K/2] single-block WoB weights.
            wob_w0 = ax.dsl.load(wob[..., oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
            # E8M0[D/4,K/32] single-block WoB scales.
            wob_s0 = ax.dsl.load(sob[..., oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
            linear(grouped, wob_w0, wob_s0, k_tile=512, output_dtype=ax.bf16, r=local_branch)
        publish(sh_branch)
        # BF16[M,D] contiguous owned rows of TP4 partial WoB output stored in one burst per core.
        ax.dsl.store(sh_branch[seg], r=attn_partial[seg])
        return attn_partial

    if not single_req_shared:
        # E4M3[M*128,D] batched SWA payload gathered via tensor descriptor.
        all_sw_pay = swa_desc.load((safe_swa_pages.reshape(-1), 0))
        # U8[M*128,D/32] batched SWA scales gathered via tensor descriptor.
        all_sw_sc = swa_scale_desc.load((safe_swa_pages.reshape(-1), 0))
    # U8[M*K,D/2] batched NVFP4 main key payload gathered via tensor descriptor.
    all_m_pay = main_desc.load((all_phys, 0))
    # E4M3[M*K,D/16] batched NVFP4 main key scales gathered via tensor descriptor.
    all_m_sc = main_scale_desc.load((all_phys, 0))

    pipelined_woa = (
        m == 2 and wob_two_blocks and local_groups == 2 and woa.shape[0] == 2 * group_width and group_width % 512 == 0
    )
    woa_step = 128 if woa_stride >= 256 and woa_stride % 128 == 0 else 512
    woa_blocks = []
    if pipelined_woa:
        sub_w = group_width // 4
        for group in range(2):
            g_base = group * group_width + core * sub_w
            # E8M0[OCg,Kg/32] entire group WoA scale shard loaded in one contiguous burst.
            woa_s_grp = ax.dsl.load(soa[g_base : g_base + sub_w])
            for left in range(g_base, g_base + sub_w, 128):
                block = slice(left, left + 128)
                rel_s = slice(left - g_base, left - g_base + 128)
                # MXFP4[128,Kg/2] group-interleaved 128-row WoA panel streamed uninterrupted on V8.
                woa_w = ax.dsl.load(woa[block])
                woa_blocks.append((group, block, woa_w, woa_s_grp[rel_s]))
    else:
        for group in range(group_begin, group_end):
            start = max(own_start, group * group_width)
            stop = min(own_stop, (group + 1) * group_width)
            # E8M0[OCg,Kg/32] contiguous group WoA scale shard loaded in one burst.
            woa_s_grp = ax.dsl.load(soa[start:stop])
            for left in range(start, stop, woa_step):
                block = slice(left, min(left + woa_step, stop))
                rel_s = slice(block.start - start, block.stop - start)
                # MXFP4[OCp,Kg/2] WoA weight panel streamed uninterrupted during QK/PV.
                woa_w = ax.dsl.load(woa[block])
                woa_blocks.append((group, block, woa_w, woa_s_grp[rel_s]))
    if wob_two_blocks:
        oc_a = slice(oc_cols.start, oc_cols.start + 640)
        oc_b = slice(oc_cols.start + 640, oc_cols.stop)
        # MXFP4[640,Kb/2] WoB IC-block 0 first compact 640-OC panel streamed behind WoA across publish(contexts).
        wob_w0_a = ax.dsl.load(wob[:1, oc_a, :].reshape(640, wob.shape[-1]))
        # MXFP4[640,Kb/2] WoB IC-block 0 second compact 640-OC panel streamed behind WoB0_a.
        wob_w0_b = ax.dsl.load(wob[:1, oc_b, :].reshape(640, wob.shape[-1]))
        # MXFP4[640,Kb/2] WoB IC-block 1 first compact 640-OC panel bridging SDMA across publish(contexts).
        wob_w1_a = ax.dsl.load(wob[1:2, oc_a, :].reshape(640, wob.shape[-1]))
        # E8M0[D/4,Kb/32] WoB IC-block 0 full 1280-OC scales loaded in one 40KB dual-SDMA burst.
        wob_s0 = ax.dsl.load(sob[:1, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
        # E8M0[D/4,Kb/32] WoB IC-block 1 full 1280-OC scales loaded in one 40KB dual-SDMA burst.
        wob_s1 = ax.dsl.load(sob[1:2, oc_cols, :].reshape(hidden_shard, sob.shape[-1]))
        wob_s0_a, wob_s0_b = wob_s0[:640], wob_s0[640:]
        wob_s1_a, wob_s1_b = wob_s1[:640], wob_s1[640:]
    elif len(wob.shape) == 3 and wob.shape[0] > 1:
        wob_blocks = []
        for ic_block in range(wob.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # MXFP4[D/4,Kb/2] WoB IC-block weights preloaded during QK/PV.
            w_b = ax.dsl.load(wob[b_sl, oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
            # E8M0[D/4,Kb/32] WoB IC-block scales preloaded during QK/PV.
            s_b = ax.dsl.load(sob[b_sl, oc_cols, :]).reshape(hidden_shard, sob.shape[-1])
            wob_blocks.append((w_b, s_b))
    else:
        # MXFP4[D/4,K/2] single-block WoB weights preloaded during QK/PV.
        wob_w0 = ax.dsl.load(wob[..., oc_cols, :]).reshape(hidden_shard, wob.shape[-1])
        # E8M0[D/4,K/32] single-block WoB scales preloaded during QK/PV.
        wob_s0 = ax.dsl.load(sob[..., oc_cols, :]).reshape(hidden_shard, sob.shape[-1])

    contexts = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    for j, (g_idx, g_row, local_mask, sw_mask, extra_mask) in enumerate(kv_meta):
        keys = ax.dsl.create_tensor((key_count, dim), ax.bf16)
        swa_dest = keys[:kv_rows]
        if not single_req_shared:
            sw_sl = slice(j * kv_rows, (j + 1) * kv_rows)
            sw_pay = all_sw_pay[sw_sl]
            sw_sc = all_sw_sc[sw_sl]
            pay_bytes = sw_pay.view(ax.uint8)
            mask_col = sw_mask.reshape(-1, 1)
            # U8[128,D] masked SWA E4M3 payload bytes clearing invalid entries in one vector Mul.
            ax.dsl.mul(pay_bytes, mask_col, output_dtype=ax.uint8, r=pay_bytes)
            # U8[128,D/32] masked SWA E8M0 scale bytes clearing invalid entries in one vector Mul.
            ax.dsl.mul(sw_sc, mask_col, output_dtype=ax.uint8, r=sw_sc)
            # BF16[128,D] decoded SWA keys in LOCAL_OCM.
            ax.dsl.dequantize(sw_pay, sw_sc, format=ax.mxfp8_e4m3, r=swa_dest)
        else:
            sw_keys = window[g_idx : g_idx + kv_rows]
            # BF16[128,D] masked SWA keys in LOCAL_OCM.
            ax.dsl.where(sw_mask.reshape(-1, 1), sw_keys, ZERO_BF16, r=swa_dest)
        m_sl = slice(j * top_k, (j + 1) * top_k)
        m_pay = all_m_pay[m_sl]
        m_sc = all_m_sc[m_sl]
        scale_bytes = m_sc.view(ax.uint8)
        # U8[K,D/16] masked scale bytes clearing padded entries before decode in one vector Mul.
        ax.dsl.mul(scale_bytes, extra_mask.reshape(-1, 1), output_dtype=ax.uint8, r=scale_bytes)
        # BF16[K,D] decoded main keys in LOCAL_OCM.
        ax.dsl.dequantize(m_pay, m_sc, format=ax.nvfp4, r=keys[kv_rows:])

        # BF16[1,N] invalid key lane flags.
        dropped = ax.dsl.sub(ONE_U8, local_mask.reshape(1, key_count), output_dtype=ax.bf16)
        # BF16[1,N] additive key mask bias.
        key_bias = ax.dsl.mul(dropped, MASKED_LOGIT)
        q_part = qr_shared[g_row].reshape(heads_r, dim)
        scores = ax.dsl.create_tensor((heads_r, score_stride), ax.bf16)
        logits = scores[:, :key_count]
        if accumulate_key_bias:
            # BF16[Hr,N] QK accumulator initialized with key mask bias.
            ax.dsl.expand(key_bias, shape=logits.shape, r=logits)
        linear(q_part, keys, output_dtype=ax.bf16, output_add_assign=accumulate_key_bias, r=logits)
        if not accumulate_key_bias:
            # BF16[Hr,N] masked QK logits when N is not 16-element aligned.
            ax.dsl.add(logits, key_bias, r=logits)
        # BF16[Hr,1] per-head attention sink column across all 16 rank heads.
        ax.dsl.expand(all_sinks.reshape(heads_r, 1), shape=(heads_r, 1), r=scores[:, key_count:score_width])
        padding = scores[:, score_width:normalization_width]
        # BF16[Hr,Sn-N-1] masked alignment padding lanes.
        ax.dsl.expand(MASKED_LOGIT, shape=padding.shape, r=padding)
        subtract_row_max(scores[:, :normalization_width])
        weights, den = exp_and_sum(scores[:, :score_width], weight_width=key_count)
        den = den.reshape(heads_r, 1)
        # BF16[Hr,D] single-wave 4-EU parallel unnormalized PV context.
        num = ax.dsl.matmul(weights, keys, output_dtype=ax.bf16)
        # BF16[Hr,D] normalized context for owned query j in LOCAL_OCM.
        ctx_j = ax.dsl.div(num, den, output_dtype=ax.bf16)
        rope(ctx_j.reshape(1, heads_r, dim), cosine[g_row], inverse_sine[g_row], r=contexts[g_row])
    publish(contexts)
    if single_req_shared:
        # I32[M] destination SWA physical slots loaded for direct pool commit after history reads complete.
        dest_swa = ax.dsl.load(swa_out_cache_loc[seg])
        # E4M3[SW,D] updated SWA payload cache written via select_scatter overlapped with WoA CONV.
        ax.dsl.select_scatter(sw, dest_swa, dim=0, r=swa)
        # U8[SW,D/32] updated SWA scale cache written via select_scatter overlapped with WoA CONV.
        ax.dsl.select_scatter(ss, dest_swa, dim=0, r=swa_scale)

    if wob_two_blocks:
        # MXFP4[640,Kb/2] WoB IC-block 1 second compact 640-OC panel queued immediately after QK/PV OCM frees.
        wob_w1_b = ax.dsl.load(wob[1:2, oc_b, :].reshape(640, wob.shape[-1]))

    group_ic = woa.shape[-1]
    flat_contexts = contexts.reshape(rows, heads_r * dim)
    sh_branch = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    local_branch = sh_branch[:, oc_cols]
    if pipelined_woa:
        grouped_0 = ax.dsl.create_tensor((rows, group_width), ax.bf16, ax.MemoryType.SHARED_OCM)
        grouped_1 = ax.dsl.create_tensor((rows, group_width), ax.bf16, ax.MemoryType.SHARED_OCM)
        for group, block, woa_w, woa_s in woa_blocks:
            if group == 0:
                linear(flat_contexts[:, :group_ic], woa_w, woa_s, output_dtype=ax.bf16, r=grouped_0[:, block])
        publish(grouped_0, wait_for=())
        for group, block, woa_w, woa_s in woa_blocks:
            if group == 1:
                rel_blk = slice(block.start - group_width, block.stop - group_width)
                linear(flat_contexts[:, group_ic:], woa_w, woa_s, output_dtype=ax.bf16, r=grouped_1[:, rel_blk])
        publish(grouped_1, wait_for=(grouped_0,))
        linear(grouped_0, wob_w0_a, wob_s0_a, output_dtype=ax.bf16, r=local_branch[:, :640])
        linear(grouped_0, wob_w0_b, wob_s0_b, output_dtype=ax.bf16, r=local_branch[:, 640:])
        publish(wait_for=(grouped_1,))
        linear(
            grouped_1,
            wob_w1_a,
            wob_s1_a,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=local_branch[:, :640],
        )
        linear(
            grouped_1,
            wob_w1_b,
            wob_s1_b,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=local_branch[:, 640:],
        )
    else:
        wob_ic_blocks = wob.shape[0] if (len(wob.shape) == 3 and wob.shape[0] > 1) else 1
        ic_step = woa.shape[0] // wob_ic_blocks
        grouped = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        for group, block, woa_w, woa_s in woa_blocks:
            group_context = flat_contexts[:, group * group_ic : (group + 1) * group_ic]
            linear(
                group_context,
                woa_w,
                woa_s,
                output_dtype=ax.bf16,
                r=grouped[:, block],
            )
        publish(grouped)

        if wob_two_blocks:
            g0 = grouped[:, :ic_step]
            g1 = grouped[:, ic_step:]
            linear(g0, wob_w0_a, wob_s0_a, output_dtype=ax.bf16, r=local_branch[:, :640])
            linear(g0, wob_w0_b, wob_s0_b, output_dtype=ax.bf16, r=local_branch[:, 640:])
            linear(
                g1,
                wob_w1_a,
                wob_s1_a,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=local_branch[:, :640],
            )
            linear(
                g1,
                wob_w1_b,
                wob_s1_b,
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=local_branch[:, 640:],
            )
        elif len(wob.shape) == 3 and wob.shape[0] > 1:
            for ic_idx, (w_b, s_b) in enumerate(wob_blocks):
                linear(
                    grouped[:, ic_idx * ic_step : (ic_idx + 1) * ic_step],
                    w_b,
                    s_b,
                    output_dtype=ax.bf16,
                    output_add_assign=ic_idx != 0,
                    r=local_branch,
                )
        else:
            linear(grouped, wob_w0, wob_s0, k_tile=512, output_dtype=ax.bf16, r=local_branch)
    publish(sh_branch)
    # BF16[M,D] contiguous owned rows of TP4 partial WoB output stored in one burst per core.
    ax.dsl.store(sh_branch[seg], r=attn_partial[seg])
    return attn_partial
