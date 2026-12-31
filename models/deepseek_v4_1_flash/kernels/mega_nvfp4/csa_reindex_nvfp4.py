"""CSA-1 Reindex attention kernels for Prefill and speculative verification."""

import numpy as np

import axnn.dsl as ax
from axnn.opset import datatype

from .common_nvfp4 import (
    make_kv_descriptor,
    load_mhc_scale_shard,
    load_sink_bf16,
    preload_mhc_finish_weights,
    project_mhc_finish_streams,
    project_index_queries_prefill,
    ROPE_FORWARD_SIGNS,
    ROPE_INVERSE_SIGNS,
    balanced_k_ranges,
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
def csa_reindex_prepare_prefill(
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
    wi,
    si,
    wh,
    sh,
    cos,
    sin,
    latent,
    iq,
    iw,
    next_pre,
    post,
    comb,
    sw,
    ss,
    rank,
):
    """Project SWA and index queries for 256 local Prefill rows."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    owned = slice(core * 64, (core + 1) * 64)
    logical = slice(rank * m + owned.start, rank * m + owned.stop)
    t = owned.stop - owned.start
    dim = wkv.shape[0]
    rope_pairs = cos.shape[-1]

    RMS_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
    TWO = ax.dsl.full((1,), ax.fp32, fill_value=2)
    INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
    INV_QUERY_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wqa.shape[0])
    INV_KV_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / dim)
    MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)
    ROPE_SWAP = ax.dsl.from_numpy(np.arange(2 * rope_pairs, dtype=np.int32).reshape(rope_pairs, 2)[:, ::-1].reshape(-1))
    INDEX_HEAD_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=(wh.shape[0] * iq.shape[-1]) ** -0.5)

    x_halves = [ax.dsl.create_tensor((m // 2, hidden), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(2)]
    streams = ax.dsl.create_tensor((t, 4, hidden), ax.bf16)
    q_shared = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    k_shared = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    q_normalized = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    heads = wh.shape[0]
    weight = ax.dsl.create_tensor((m, heads), ax.bf16, ax.MemoryType.SHARED_OCM)

    qa_panel_count = (wqa.shape[0] + 255) // 256
    kv_panel_count = (dim + 255) // 256
    kv_start = (core - qa_panel_count) % 4 * 256
    wh_core = (qa_panel_count + kv_panel_count) % 4
    qa_panels = []
    kv_panels = []
    wh_slices = []
    if core == wh_core:
        w_factor = hidden // wh.shape[1]
        s_group = hidden // sh.shape[1]
        for k0, k1 in balanced_k_ranges(hidden):
            # MXFP4[H,Kt] index head-weight slice.
            w_wh = ax.dsl.load(wh[:, k0 // w_factor : k1 // w_factor])
            # E8M0[H,Kt/32] index head-weight scale slice.
            s_wh = ax.dsl.load(sh[:, k0 // s_group : k1 // s_group])
            wh_slices.append((k0, k1, w_wh, s_wh))

    # BF16[D] input RMSNorm weight.
    norm_weight = ax.dsl.load(norm)
    half_local = t // 2
    row_tile = min(8, half_local)
    raw_slots = [[ax.dsl.create_tensor((row_tile, 4, hidden), ax.bf16) for _ in range(2)] for _ in range(2)]
    batch_rows = [
        (
            slice(half * half_local, (half + 1) * half_local),
            slice(half * 128 + core * half_local, half * 128 + (core + 1) * half_local),
            slice(half * 128, (half + 1) * 128),
        )
        for half in range(2)
    ]
    for half, (local_rows, global_rows, half_rows) in enumerate(batch_rows):
        ready_rows = streams[local_rows]
        # FP32[32,4,4,1] previous post-mHC mixing matrix.
        weights = ax.dsl.load(prev_comb[global_rows]).reshape(half_local, 4, 4, 1)
        # FP32[32,4,1] previous post-mHC branch gains.
        gains = ax.dsl.load(prev_post[global_rows]).reshape(half_local, 4, 1)
        for slot_idx, row0 in enumerate(range(0, half_local, row_tile)):
            r_loc = slice(row0, min(row0 + row_tile, half_local))
            r_glob = slice(global_rows.start + r_loc.start, global_rows.start + r_loc.stop)
            r_len = r_loc.stop - r_loc.start
            raw_rows = raw_slots[half][slot_idx % 2][:r_len]
            # BF16[Rt,4,D] contiguous incoming residual tile.
            ax.dsl.load(residual[r_glob], r=raw_rows)
            # BF16[Rt,D] contiguous previous MoE branch tile.
            branch = ax.dsl.load(prev_branch[r_glob])
            mix_streams(raw_rows, branch, gains[r_loc], weights[r_loc], mixed_dtype=ax.bf16, r=ready_rows[r_loc])
        if half == 0:
            for left in range(core * 256, wqa.shape[0], 4 * 256):
                oc = slice(left, min(left + 256, wqa.shape[0]))
                # MXFP4[OC,D] and E8M0[OC,D/32] WqA weight panel.
                qa_panels.append((oc, ax.dsl.load(wqa[oc]), ax.dsl.load(sqa[oc])))
            for left in range(kv_start, dim, 4 * 256):
                oc = slice(left, min(left + 256, dim))
                # MXFP4[OC,D] and E8M0[OC,D/32] Wkv weight panel.
                kv_panels.append((oc, ax.dsl.load(wkv[oc]), ax.dsl.load(skv[oc])))
        # FP32[32,4,1] incoming pre-mHC stream coefficients.
        coefficients = ax.dsl.load(incoming_pre[global_rows]).reshape(half_local, 4, 1)
        folded = fold_streams(ready_rows, coefficients)
        x_half = x_halves[half]
        rmsnorm(
            folded, norm_weight, INV_HIDDEN_WIDTH, RMS_EPSILON, r=x_half[core * half_local : (core + 1) * half_local]
        )
        publish(x_half)
        if half == 1:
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

        for oc, w_panel, s_panel in qa_panels:
            q_local = linear(x_half, w_panel, s_panel, k_tile=512, output_dtype=ax.bf16)
            # BF16[128,OC] completed WqA panel moved once to SHARED_OCM after local K accumulation.
            ax.dsl.move(q_local, r=q_shared[half_rows, oc])
        for oc, w_panel, s_panel in kv_panels:
            k_local = linear(x_half, w_panel, s_panel, k_tile=512, output_dtype=ax.bf16)
            # BF16[128,OC] completed Wkv panel moved once to SHARED_OCM after local K accumulation.
            ax.dsl.move(k_local, r=k_shared[half_rows, oc])
        if core == wh_core:
            if len(wh_slices) == 1:
                k0, k1, w_wh, s_wh = wh_slices[0]
                linear(x_half[:, k0:k1], w_wh, s_wh, output_dtype=ax.bf16, r=weight[half_rows])
            else:
                wh_parts = [
                    linear(x_half[:, k0:k1], w_wh, s_wh, output_dtype=ax.bf16) for k0, k1, w_wh, s_wh in wh_slices
                ]
                acc_wh = wh_parts[0]
                for idx in range(1, len(wh_parts) - 1):
                    # BF16[128,H] partial index head-weight sum.
                    acc_wh = ax.dsl.add(acc_wh, wh_parts[idx], output_dtype=ax.bf16)
                # BF16[128,H] index head weights in SHARED_OCM.
                ax.dsl.add(acc_wh, wh_parts[-1], output_dtype=ax.bf16, r=weight[half_rows])

    publish(q_shared, k_shared, weight)

    rmsnorm(q_shared[owned], nq, INV_QUERY_WIDTH, RMS_EPSILON, r=q_normalized[owned])
    # BF16[64,Q] normalized query latent stored to DDR.
    ax.dsl.store(q_normalized[owned], r=latent[owned])
    publish(q_normalized)

    iq_tile = ax.dsl.create_tensor((m, wi.shape[-2]), ax.bf16, ax.MemoryType.SHARED_OCM)
    project_index_queries_prefill(q_normalized, wi, si, iq_tile, core)
    publish(iq_tile, wait_for=())

    for local_rows, global_rows, _ in batch_rows:
        # FP32[32,4] next pre-mHC coefficients.
        ax.dsl.store(pre[local_rows], r=next_pre[global_rows])
        # FP32[32,4] attention post-mHC coefficients.
        ax.dsl.store(post_scale[local_rows], r=post[global_rows])
        # FP32[32,4,4] balanced attention Sinkhorn matrix.
        ax.dsl.store(mixing[local_rows], r=comb[global_rows])

    # FP32[64,1,P,1] token rotary cosines.
    cosine = ax.dsl.load(cos[logical]).reshape(t, 1, rope_pairs, 1)
    # FP32[64,1,P,1] token rotary sines.
    raw_sine = ax.dsl.load(sin[logical]).reshape(t, 1, rope_pairs, 1)
    # FP32[64,1,P,2] signed forward rotary sines.
    sine = ax.dsl.mul(raw_sine, ROPE_SIGNS)
    kv = rmsnorm(k_shared[owned], nkv, INV_KV_WIDTH, RMS_EPSILON)
    rope(kv, cosine, sine, r=kv)

    # E4M3[64,V] SWA payload and U8[64,V/32] E8M0 scales.
    sw_payload, sw_scale = ax.dsl.quantize(kv, format=ax.mxfp8_e4m3)
    # E4M3[64,V] SWA payload stored to packet.
    ax.dsl.store(sw_payload, r=sw[owned])
    # U8[64,V/32] SWA scales stored to packet.
    ax.dsl.store(sw_scale, r=ss[owned])

    # FP32[64,H] scaled index head weights.
    scaled_weight = ax.dsl.mul(weight[owned], INDEX_HEAD_SCALE, output_dtype=ax.fp32)
    # FP32[64,H] index head weights stored to DDR.
    ax.dsl.store(scaled_weight, r=iw[owned])

    publish(wait_for=(iq_tile,))
    index_dim = iq.shape[-1]
    query_index = rope(iq_tile[owned].reshape(t, -1, index_dim), cosine, sine, swap_indices=ROPE_SWAP)
    # MXFP4[64,H,I/2] quantized index query and U8[64,H,I/32] scales.
    iq_payload, iq_scale = ax.dsl.quantize(query_index, format=ax.mxfp4)
    # BF16[64,H,I] rounded index queries matching scorer precision.
    rounded = ax.dsl.dequantize(iq_payload, iq_scale, format=ax.mxfp4)
    # BF16[64,H,I] rounded index queries stored to DDR.
    ax.dsl.store(rounded, r=iq[owned])

    for local_rows, global_rows, _ in batch_rows:
        # BF16[32,4,D] updated residual streams stored after all weight loads.
        ax.dsl.store(streams[local_rows], r=residual_out[global_rows])

    return latent, iq, iw, next_pre, post, comb, sw, ss, residual_out


@ax.builder(run_mode=ax.RunMode.CRUN)
def csa_reindex_finish_prefill(
    residual,
    residual_out,
    attn_pre,
    attn_post,
    attn_comb,
    latent,
    iq,
    iw,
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
    index,
    index_scale,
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
    swa_start_addr,
    swa_scale_start_addr,
    main_start_addr,
    main_scale_start_addr,
    index_start_addr,
    index_scale_start_addr,
    swa_write_slots,
    swa_page_indices,
    swa_topk_lengths,
    valid_lengths=None,
    selected_slots=None,
    extra_topk_lengths=None,
    blocks=None,
    block_counts=None,
    all_visible_blocks=False,
):
    """Rescore published candidate blocks and attend to the new Top-K keys using paged SWA KV."""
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
    top_k = selected.shape[1]
    key_count = window_size + top_k
    accumulate_key_bias = key_count % 16 == 0
    score_width = key_count + 1
    normalization_width = (score_width + 15) // 16 * 16
    score_stride = (score_width + 31) // 32 * 32

    capacity = slots.shape[0]
    block_capacity = blocks.shape[1] if blocks is not None else 0
    sparse_scan = not all_visible_blocks and capacity > 16 * block_capacity
    scan_capacity = 8 * block_capacity if sparse_scan else capacity
    scan_tile = 1024 if sparse_scan else 4096
    tile = min(scan_tile, scan_capacity)
    scan_width = (tile + 7) // 8 * 8
    scan_shard = slice(core * scan_width // 4, (core + 1) * scan_width // 4)
    index_query_tile = 8
    index_panel = 256
    topk_pass = 128
    candidate_width = top_k + scan_width
    merge_stride = (candidate_width + 15) // 16 * 16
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
    SLOT_CAPACITY = ax.dsl.full((1,), ax.int32, fill_value=capacity)
    TOP_K_I32 = ax.dsl.full((1,), ax.int32, fill_value=top_k)
    SORT_PAD = ax.dsl.full((1,), ax.int32, fill_value=-(1 << 24))
    NEG_INF_BITS = ax.dsl.full((1,), ax.int16, fill_value=-128)
    NEG_INF_SCORE_BITS = ax.dsl.full((1,), ax.int32, fill_value=-(1 << 23))
    INDEX_MASK_F32 = ax.dsl.full((1,), ax.fp32, fill_value=-np.inf)
    SCAN_IDS = ax.dsl.from_numpy(np.arange(scan_width, dtype=np.int32))
    SCAN_WIDTH_I32 = ax.dsl.full((1,), ax.int32, fill_value=scan_width)
    EXCLUDED_SCORES = ax.dsl.full((index_query_tile * topk_pass, 1), ax.fp32, fill_value=-np.inf)
    MERGE_ROW_OFFSETS = ax.dsl.from_numpy(
        (np.arange(index_query_tile, dtype=np.int32) * merge_stride).reshape(index_query_tile, 1)
    )
    if extra_topk_lengths is not None:
        TOPK_OFFSETS = ax.dsl.from_numpy(np.arange(top_k, dtype=np.int32))
    WINDOW_OFFSETS = ax.dsl.from_numpy(np.arange(window_size, dtype=np.int32))
    REV_WIN_ORDER = ax.dsl.from_numpy(np.arange(history_size, -1, -1, dtype=np.int32))
    if rank == 0:
        REV_HIST_SLICE = ax.dsl.from_numpy(
            np.arange(history_size - 1 - history_rows.start, history_size - 1 - history_rows.stop, -1, dtype=np.int32)
        )
    slot_shard_width = scan_shard.stop - scan_shard.start
    dynld_slots = (not sparse_scan) and capacity % slot_shard_width == 0 and scan_width % slot_shard_width == 0
    if dynld_slots:
        SHARD_WIDTH_F32 = ax.dsl.full((1,), ax.fp32, fill_value=slot_shard_width)
        LAST_SLOT_CHUNK = ax.dsl.full((1,), ax.int32, fill_value=capacity // slot_shard_width - 1)
    if not all_visible_blocks:
        EIGHT_F32 = ax.dsl.full((1,), ax.fp32, fill_value=8)
        if block_counts is None:
            SEVEN_I32 = ax.dsl.full((1,), ax.int32, fill_value=7)
        SCAN_BLOCKS = ax.dsl.from_numpy(np.arange(scan_width // 8, dtype=np.int32))
        BLOCK_COUNT = ax.dsl.full((1,), ax.int32, fill_value=block_capacity)
        if sparse_scan:
            EIGHT_I32 = ax.dsl.full((1,), ax.int32, fill_value=8)
            BLOCK_LANES = ax.dsl.from_numpy(np.arange(8, dtype=np.int32))
            LAST_BLOCK_ORDINAL = ax.dsl.full((1,), ax.int32, fill_value=block_capacity - 1)
        else:
            membership_width = (capacity // 8 + 32) // 32 * 32
            block_stride = (block_capacity + 15) // 16 * 16
            BLOCK_ORDINALS = ax.dsl.from_numpy(np.arange(block_capacity, dtype=np.int32))
            BLOCK_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=capacity // 8)
            BLOCK_ROW_OFFSETS = ax.dsl.from_numpy(
                (np.arange(index_query_tile, dtype=np.int32) * membership_width).reshape(index_query_tile, 1)
            )
            MEMBER_WRITES = ax.dsl.ones((index_query_tile * block_stride, 1), ax.uint8)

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
        dest_rows = slice(begin - window_start, end - window_start)
        # E4M3[L,D] live SWA payload slice loaded into SHARED_OCM.
        ax.dsl.load(packet_kv[packet_slice], r=window_fp8[dest_rows])
        # U8[L,D/32] live SWA scale slice loaded into SHARED_OCM.
        ax.dsl.load(packet_scale[packet_slice], r=window_sc[dest_rows])
    publish(window_fp8, window_sc)
    # I32[M] destination SWA physical slots for this peer packet.
    swa_dest = ax.dsl.load(swa_write_slots[packet_rows])
    # E4M3[slots,D] updated SWA cache.
    ax.dsl.select_scatter(packet_kv, swa_dest, dim=0, r=swa)
    # U8[slots,D/32] updated SWA scales.
    ax.dsl.select_scatter(packet_scale, swa_dest, dim=0, r=swa_scale)

    # I32[T] absolute token positions for this core's queries.
    query_positions = ax.dsl.load(positions[query_rows])
    # I32[T] uncompressed causal token counts.
    live = ax.dsl.add(query_positions, ONE_I32)
    if valid_lengths is not None:
        # I32[T] host-bounded causal lengths.
        live = ax.dsl.minimum(live, ax.dsl.load(valid_lengths[query_rows]))
    # I32[T] causal lengths bounded by the slot table capacity.
    live = ax.dsl.minimum(live, SLOT_CAPACITY)
    scan_length = live
    if not all_visible_blocks:
        # I32[T,C] published candidate block table for this core's queries.
        table = ax.dsl.load(blocks[owned])
        if block_counts is None:
            # I32[T,1] causal lengths rounded up to 8-key blocks.
            rounded = ax.dsl.add(live.reshape(core_rows, 1), SEVEN_I32)
            # I32[T,1] visible 8-key block counts.
            counts = ax.dsl.div(rounded, EIGHT_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        else:
            # I32[T,1] caller-supplied candidate block counts.
            counts = ax.dsl.load(block_counts[query_rows]).reshape(core_rows, 1)
        # I32[T,1] candidate counts bounded by table width.
        counts = ax.dsl.minimum(counts, BLOCK_COUNT)
        if sparse_scan:
            # I32[T] candidate key count per query.
            scan_length = ax.dsl.mul(counts, EIGHT_I32).reshape(core_rows)
        else:
            shared_member = ax.dsl.create_tensor((4, core_rows, membership_width), ax.uint8, ax.MemoryType.SHARED_OCM)
            member = shared_member[core_sl].reshape(core_rows, membership_width)
            # U8[T,C_pad] cleared candidate block membership bitmap.
            ax.dsl.expand(ZERO_U8, shape=member.shape, r=member)
            for row in range(0, core_rows, index_query_tile):
                rows = slice(row, row + index_query_tile)
                # I32[B,C] shifted block IDs for nonnegative test.
                blk_low = ax.dsl.add(table[rows], ONE_I32)
                # I32[B,C] distance below BLOCK_LIMIT.
                blk_high = ax.dsl.sub(BLOCK_LIMIT, table[rows])
                # I32[B,C] nonnegative block indicator.
                blk_low_ok = ax.dsl.clip(blk_low, min=0, max=1)
                # I32[B,C] in-range block indicator.
                blk_high_ok = ax.dsl.clip(blk_high, min=0, max=1)
                # U8[B,C] addressable candidate block mask.
                keep = ax.dsl.mul(blk_low_ok, blk_high_ok, output_dtype=ax.uint8)
                # I32[B,C] remaining candidate count per ordinal.
                ord_rem = ax.dsl.sub(counts[rows], BLOCK_ORDINALS)
                # I32[B,C] active ordinal indicator.
                present = ax.dsl.clip(ord_rem, min=0, max=1)
                # U8[B,C] combined valid candidate block mask.
                keep = ax.dsl.mul(keep, present, output_dtype=ax.uint8)
                # I32[B,C] valid block IDs or scratch padding column.
                safe_blocks = ax.dsl.where(keep, table[rows], BLOCK_LIMIT)
                member_offsets = ax.dsl.create_tensor((index_query_tile, block_stride), ax.int32)
                # I32[B,C] flattened row-major membership offsets.
                ax.dsl.add(safe_blocks, BLOCK_ROW_OFFSETS, r=member_offsets[:, :block_capacity])
                if block_capacity < block_stride:
                    # I32[B,1] scratch padding column offsets.
                    scratch = ax.dsl.add(BLOCK_LIMIT, BLOCK_ROW_OFFSETS)
                    padding = member_offsets[:, block_capacity:]
                    # I32[B,C_pad-C] expanded scratch offsets.
                    ax.dsl.expand(scratch, shape=padding.shape, r=padding)
                # U8[B*stride,1] populated candidate block membership table.
                ax.dsl.select_scatter(MEMBER_WRITES, member_offsets.reshape(-1), dim=0, r=member[rows].reshape(-1, 1))

    core_limits = ax.dsl.create_tensor((4,), ax.int32, ax.MemoryType.SHARED_OCM)
    # I32[1] longest scan length on this core.
    ax.dsl.max(scan_length, dim=0, keepdim=True, r=core_limits[core_sl])
    publish(core_limits)
    # I32[1] rank-wide maximum scan length.
    latest = ax.dsl.max(core_limits, dim=0, keepdim=True)
    # I32[1] positive scan limit keeping one masked tile for empty prefixes.
    latest = ax.dsl.maximum(latest, ONE_I32)
    # I32[1] last valid logical index for out-of-range padding reads.
    last_live = ax.dsl.sub(latest, ONE_I32)

    # BF16[T,H_idx,I] owned index queries.
    index_queries = ax.dsl.load(iq[owned])
    # FP32[T,H_idx] owned index head weights.
    index_weights = ax.dsl.load(iw[owned])
    index_heads, index_width = iq.shape[1:]
    index_keys = index.view(datatype.mxfp4_x2) if index.dtype == ax.uint8 else index
    index_steps = index_scale.view(ax.mxe8m0)
    # MXFP4[1,I/2] index key cache tensor descriptor.
    index_desc = make_kv_descriptor(
        index_keys,
        shape=index_keys.shape,
        strides=(index_keys.shape[1], 1),
        block_shape=(1, index_keys.shape[1]),
        start_addr=index_start_addr,
    )
    # E8M0[1,I/32] index scale cache tensor descriptor.
    index_scale_desc = make_kv_descriptor(
        index_steps,
        shape=index_steps.shape,
        strides=(index_steps.shape[1], 1),
        block_shape=(1, index_steps.shape[1]),
        start_addr=index_scale_start_addr,
    )
    # FP32[T,K] running Top-K scores initialized to -inf.
    best_scores = ax.dsl.expand(INDEX_MASK_F32, shape=(core_rows, top_k))
    # I32[T,K] running Top-K logical IDs initialized to -1.
    best_ids = ax.dsl.expand(NEG_ONE_I32, shape=(core_rows, top_k))

    if dynld_slots:
        # I32[1] fallback physical slot for out-of-range scan lanes.
        slot0 = ax.dsl.load(slots[:1])

    def scan_history_tile(block_start, scores, ids):
        if not all_visible_blocks:
            # I32[1] first 8-key block index in this scan tile.
            block_first = ax.dsl.div(
                block_start, EIGHT_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1
            )
        if not sparse_scan:
            shared_keys = ax.dsl.create_tensor(
                (scan_width, index_keys.shape[-1]), index_keys.dtype, ax.MemoryType.SHARED_OCM
            )
            shared_steps = ax.dsl.create_tensor((scan_width, index_width // 32), ax.mxe8m0, ax.MemoryType.SHARED_OCM)
            # I32[S] logical key positions in this scan tile.
            logical = ax.dsl.add(SCAN_IDS, block_start)
            if dynld_slots:
                shard_logical = logical[scan_shard]
                # I32[1] shard chunk index for single-slice dynamic_ld.
                chunk_idx = ax.dsl.div(
                    shard_logical[:1], SHARD_WIDTH_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1
                )
                # I32[1] clamped shard chunk index inside slot capacity.
                chunk_idx = ax.dsl.minimum(chunk_idx, LAST_SLOT_CHUNK)
                # I32[S/4] contiguous physical index slots loaded via single-slice dynamic_ld.
                raw_phys = ax.dsl.dynamic_ld(
                    slots.reshape(-1, slot_shard_width), chunk_idx, dim=(0,), output_shape=(1, slot_shard_width)
                ).reshape(slot_shard_width)
                # U8[S/4] saturated in-range distance for shard slots.
                in_dist = ax.dsl.sub(latest, shard_logical, output_dtype=ax.uint8)
                # U8[S/4] binary mask for live shard slots.
                in_live = ax.dsl.minimum(in_dist, ONE_U8)
                # I32[S/4] address-safe physical index slots.
                physical = ax.dsl.where(in_live, raw_phys, slot0)
            else:
                # I32[S/4] address-safe key positions for this core's shard.
                safe = ax.dsl.minimum(logical[scan_shard], last_live)
                # I32[S/4] physical index slots.
                physical = ax.dsl.index_select(slots, safe, dim=0)
            # MXFP4[S/4,I] gathered index keys via tensor descriptor in SHARED_OCM.
            index_desc.load((physical, 0), r=shared_keys[scan_shard])
            # E8M0[S/4,I/32] gathered index scales via tensor descriptor in SHARED_OCM.
            index_scale_desc.load((physical, 0), r=shared_steps[scan_shard])

            # U8[T,S] causal distances saturated to zero outside the prefix.
            distance = ax.dsl.sub(live.reshape(core_rows, 1), logical, output_dtype=ax.uint8)
            # U8[T,S] binary causal mask.
            predicate = ax.dsl.minimum(distance, ONE_U8)
            if not all_visible_blocks:
                # I32[S/8] candidate block IDs in this tile.
                group_ids = ax.dsl.add(SCAN_BLOCKS, block_first)
                # I32[S/8] block IDs bounded by scratch column.
                group_ids = ax.dsl.minimum(group_ids, BLOCK_LIMIT)
                # U8[T,S/8,1] per-query candidate block membership flags.
                allowed = ax.dsl.index_select(member, group_ids, dim=1).reshape(core_rows, -1, 1)
                # U8[T,S] causal and candidate-allowed key mask.
                predicate = ax.dsl.minimum(predicate.reshape(core_rows, -1, 8), allowed).reshape(core_rows, scan_width)
            # U8[T,S] invalid-key indicators.
            invalid = ax.dsl.sub(ONE_U8, predicate, output_dtype=ax.uint8)
            # S16[T,S] BF16 bit patterns for 0.0 and -inf.
            mask_bits = ax.dsl.mul(invalid, NEG_INF_BITS, output_dtype=ax.int16)
            position_bias = mask_bits.view(ax.bf16)
            publish(shared_keys, shared_steps)
        else:
            # I32[S/8] candidate table ordinals in this tile.
            ordinals = ax.dsl.add(SCAN_BLOCKS, block_first)
            # I32[S/8] address-safe table ordinals.
            safe = ax.dsl.minimum(ordinals, LAST_BLOCK_ORDINAL)
            # I32[T,S/8] gathered candidate block IDs.
            candidates = ax.dsl.index_select(table, safe, dim=1)
            # I32[T,S/8,1] starting logical key index of each candidate block.
            starts = ax.dsl.mul(candidates.reshape(core_rows, -1, 1), EIGHT_I32)
            # I32[T,S] logical candidate key positions.
            logical = ax.dsl.add(starts, BLOCK_LANES).reshape(core_rows, scan_width)
            # I32[T,S] shifted logical positions for nonnegative test.
            log_low = ax.dsl.add(logical, ONE_I32)
            # I32[T,S] causal distance below live length.
            log_high = ax.dsl.sub(live.reshape(core_rows, 1), logical)
            # I32[T,S] nonnegative position indicator.
            log_low_ok = ax.dsl.clip(log_low, min=0, max=1)
            # I32[T,S] causal in-range indicator.
            log_high_ok = ax.dsl.clip(log_high, min=0, max=1)
            # U8[T,S] causal candidate position mask.
            keep = ax.dsl.mul(log_low_ok, log_high_ok, output_dtype=ax.uint8)
            # I32[T,S/8] remaining candidate block count per ordinal.
            ord_rem = ax.dsl.sub(counts, ordinals)
            # U8[T,S/8,1] active candidate block mask.
            inside = ax.dsl.clip(ord_rem, min=0, max=1).reshape(core_rows, -1, 1)
            # U8[T,S] combined causal and active candidate key mask.
            predicate = ax.dsl.mul(keep.reshape(core_rows, -1, 8), inside, output_dtype=ax.uint8).reshape(
                core_rows, scan_width
            )
            # I32[T,S] address-safe logical key positions.
            safe_ids = ax.dsl.mul(logical, predicate, output_dtype=ax.int32)
            # I32[T,S] physical index slots.
            physical = ax.dsl.index_select(slots, safe_ids, dim=0)
            # U8[T,S] invalid-key indicators.
            invalid = ax.dsl.sub(ONE_U8, predicate, output_dtype=ax.uint8)
            # S16[T,S] BF16 bit patterns for 0.0 and -inf.
            position_bias = ax.dsl.mul(invalid, NEG_INF_BITS, output_dtype=ax.int16).view(ax.bf16)

        for row in range(0, core_rows, index_query_tile):
            rows = slice(row, row + index_query_tile)
            batch_query = index_queries[rows]
            if not sparse_scan:
                batch_query = batch_query.reshape(index_query_tile * index_heads, index_width)
            batch_weights = index_weights[rows].reshape(index_query_tile, index_heads, 1)
            merge_scores = ax.dsl.create_tensor((index_query_tile, merge_stride), ax.fp32)
            tile_scores = merge_scores[:, top_k:candidate_width]
            # FP32[B,K] carried winners from preceding scan tiles.
            ax.dsl.move(scores[rows], r=merge_scores[:, :top_k])
            for key_start in range(0, scan_width, index_panel):
                panel = slice(key_start, min(key_start + index_panel, scan_width))
                panel_width = panel.stop - panel.start
                if sparse_scan:
                    panel_phys_2d = ax.dsl.create_tensor((index_query_tile, panel_width), ax.int32)
                    ax.dsl.move(physical[rows, panel], r=panel_phys_2d)
                    panel_phys = panel_phys_2d.reshape(-1)
                    # MXFP4[B,P,I/2] gathered sparse candidate keys via tensor descriptor.
                    panel_keys = index_desc.load((panel_phys, 0)).reshape(
                        index_query_tile, panel_width, index_keys.shape[-1]
                    )
                    # E8M0[B,P,I/32] gathered sparse candidate scales via tensor descriptor.
                    panel_steps = index_scale_desc.load((panel_phys, 0)).reshape(
                        index_query_tile, panel_width, index_steps.shape[-1]
                    )
                else:
                    panel_keys, panel_steps = shared_keys[panel], shared_steps[panel]
                # FP32[B,H_idx,P] or FP32[B*H_idx,P] raw per-head index logits.
                dot = ax.dsl.matmul(batch_query, panel_keys, w_scale=panel_steps, transposed=True, output_dtype=ax.fp32)
                # FP32[B,H_idx,P] ReLU-activated per-head index scores.
                rectified = ax.dsl.maximum(dot.reshape(index_query_tile, index_heads, panel_width), ZERO_F32)
                # FP32[B,H_idx,P] head-weighted index scores.
                weighted = ax.dsl.mul(rectified, batch_weights)
                # FP32[B,P] summed index scores across heads.
                ax.dsl.sum(weighted, dim=-2, output_dtype=ax.fp32, r=tile_scores[:, panel])

            # FP32[B,S] causally masked index scores.
            ax.dsl.add(tile_scores, position_bias[rows], output_dtype=ax.fp32, r=tile_scores)
            score_out, id_out = scores[rows], ids[rows]
            candidates = merge_scores[:, :candidate_width]
            score_storage = merge_scores.reshape(-1, 1)
            order = ax.dsl.create_tensor((index_query_tile, top_k), ax.int32)
            for start in range(0, top_k, topk_pass):
                stop = min(start + topk_pass, top_k)
                cols = slice(start, stop)
                # FP32[B,P] winning pass scores and I32[B,P] candidate offsets.
                ax.dsl.topk(candidates, k=stop - start, r_values=score_out[:, cols], r_indices=order[:, cols])
                if stop < top_k:
                    # I32[B*P] flattened score buffer offsets for excluded winners.
                    scatter_ids = ax.dsl.add(order[:, cols], MERGE_ROW_OFFSETS).reshape(-1)
                    # FP32[B*stride,1] candidate buffer with selected winners masked out.
                    ax.dsl.select_scatter(EXCLUDED_SCORES, scatter_ids, dim=0, r=score_storage)

            # I32[B,K] candidate offsets relative to the current scan tile.
            offset = ax.dsl.sub(order, TOP_K_I32)
            # I32[B,K] negative-offset indicator for prior winners.
            clipped_off = ax.dsl.clip(offset, min=-1, max=0)
            # U8[B,K] mask selecting winners from the current scan tile.
            from_tile = ax.dsl.add(clipped_off, ONE_I32, output_dtype=ax.uint8)
            # I32[B,K] clamped indices into prior winner IDs.
            previous_offsets = ax.dsl.clip(order, min=0, max=top_k - 1)
            # I32[B,K] gathered prior winner IDs.
            previous = ax.dsl.gather(id_out, previous_offsets, dim=1)
            if sparse_scan:
                # I32[B,K] clamped offsets into sparse logical table.
                safe_off = ax.dsl.maximum(offset, ZERO_I32)
                # I32[B,K] gathered sparse logical IDs.
                current = ax.dsl.gather(logical[rows], safe_off, dim=1)
            else:
                # I32[B,K] consecutive logical IDs in current scan tile.
                current = ax.dsl.add(block_start, offset)
            # I32[B,K] merged logical IDs.
            ax.dsl.where(from_tile, current, previous, r=id_out)

        if not sparse_scan:
            ax.parallel.sync_all()
        return scores, ids

    scan_index = ax.dsl.create_tensor((1,), ax.int32)
    # FP32[T,K] winning scores and I32[T,K] logical IDs across history tiles.
    best_scores, best_ids = ax.dsl.range(
        scan_index, ZERO_I32, latest, SCAN_WIDTH_I32, scan_history_tile, best_scores, best_ids
    )

    picks = ax.dsl.create_tensor((core_rows, top_k), ax.int32)
    for row in range(0, core_rows, index_query_tile):
        rows = slice(row, row + index_query_tile)
        # BF16[B,K] non-zero score-bit difference against -inf.
        delta = ax.dsl.sub(best_scores[rows].view(ax.int32), NEG_INF_SCORE_BITS, output_dtype=ax.bf16)
        # BF16[B,K] unit-clamped difference.
        unit = ax.dsl.clip(delta, min=-1, max=1)
        # U8[B,K] finite-winner validity flags.
        valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
        # I32[B,K] winner IDs with invalid entries set to -1.
        padded_ids = ax.dsl.where(valid_pick, best_ids[rows], NEG_ONE_I32)
        # I32[B,K] negated IDs for ascending Top-K sort.
        reverse_keys = ax.dsl.sub(ZERO_I32, best_ids[rows])
        # I32[B,K] sort keys placing invalid entries last.
        sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD)
        # I32[B,K] sorted keys and I32[B,K] ascending permutation indices.
        _, sort_order = ax.dsl.topk(sort_keys, k=top_k)
        # I32[B,K] ascending logical key IDs with -1 padding last.
        ax.dsl.gather(padded_ids, sort_order, dim=1, r=picks[rows])
    # I32[T,K] selected logical IDs stored to DDR.
    ax.dsl.store(picks, r=selected[owned])
    ax.parallel.sync_all()

    outer_halves = 2
    chunk_rows = rank_rows // outer_halves
    half_core_rows = core_rows // outer_halves
    q_latent_4d = ax.dsl.create_tensor((2, 4, half_core_rows, latent.shape[-1]), ax.bf16, ax.MemoryType.SHARED_OCM)
    query_cos_4d = ax.dsl.create_tensor((2, 4, half_core_rows, 1, rope_pairs, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    query_sin_4d = ax.dsl.create_tensor((2, 4, half_core_rows, 1, rope_pairs, 2), ax.fp32, ax.MemoryType.SHARED_OCM)
    # FP32[T,1,P,1] owned query cosines.
    local_cos = ax.dsl.load(cos[query_rows]).reshape(core_rows, 1, rope_pairs, 1)
    # FP32[T,1,P,1] owned query sines.
    sine = ax.dsl.load(sin[query_rows]).reshape(core_rows, 1, rope_pairs, 1)
    # FP32[T,1,P,2] owned inverse rotary sines.
    local_inv_sin = ax.dsl.mul(sine, ROPE_INV_SIGNS, output_dtype=ax.fp32)
    for h_idx in range(2):
        h_sl = slice(h_idx, h_idx + 1)
        h_local = slice(h_idx * half_core_rows, (h_idx + 1) * half_core_rows)
        h_owned = slice(owned.start + h_local.start, owned.start + h_local.stop)
        h_query = slice(query_rows.start + h_local.start, query_rows.start + h_local.stop)
        # BF16[32,Q] half-core query latents loaded into SHARED_OCM.
        ax.dsl.load(latent[h_owned], r=q_latent_4d[h_sl, core_sl].reshape(half_core_rows, latent.shape[-1]))
        # FP32[32,1,P,1] half-core query cosines loaded into SHARED_OCM.
        ax.dsl.load(
            cos[h_query].reshape(half_core_rows, 1, rope_pairs, 1),
            r=query_cos_4d[h_sl, core_sl].reshape(half_core_rows, 1, rope_pairs, 1),
        )
        # FP32[32,1,P,2] half-core forward rotary sines in SHARED_OCM.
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

    # I32[T,K] negative-ID indicator for padded Top-K lanes.
    pick_clip = ax.dsl.clip(picks, min=-1, max=0)
    # U8[T,K] valid Top-K selection mask.
    main_mask = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
    # I32[T,K] address-safe logical IDs.
    safe_picks = ax.dsl.maximum(picks, ZERO_I32)
    # I32[S] slot table preloaded into LOCAL_OCM when small to avoid 32K random 4B DDR gathers.
    slots_src = ax.dsl.load(slots) if slots.shape[0] <= 16384 else slots
    # I32[T,K] physical main KV slots.
    physical_slots = ax.dsl.index_select(slots_src, safe_picks, dim=0)
    if selected_slots is not None:
        # I32[T,K] physical slots with -1 padding.
        exported = ax.dsl.where(main_mask, physical_slots, NEG_ONE_I32)
        # I32[T,K] exported physical slots stored to DDR.
        ax.dsl.store(exported, r=selected_slots[owned])

    # BF16/FP32[H] attention sink logits.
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
    # BF16[T+127,D] decoded SWA values transposed once for all queries on this core.
    local_w_bf16 = ax.dsl.dequantize(local_w_fp8, local_w_sc, format=ax.mxfp8_e4m3)
    # BF16[D,T+127] shared SWA value matrix transposed once for all queries on this core.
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

        ph1 = physical_slots[first_q + 1 : first_q + 2].reshape(top_k)
        # U8[K,D/2] prefetched NVFP4 main payload via tensor descriptor for query 1.
        pay1 = main_desc.load((ph1, 0))
        # E4M3[K,D/16] prefetched main scales via tensor descriptor for query 1.
        sc1 = main_scale_desc.load((ph1, 0))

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
def csa_reindex_prepare_tp_verify(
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
    wi,
    si,
    wh,
    sh,
    positions,
    cos,
    sin,
    slots,
    index,
    index_scale,
    blocks,
    valid_lengths,
    block_counts,
    selected,
    selected_slots,
    q_latent,
    packet_selected,
    next_pre,
    post,
    comb,
    sw,
    ss,
    rank,
    index_start_addr,
    index_scale_start_addr,
):
    """Prepare owner tokens, score candidate blocks locally, and pack selected_slots into attn_send."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    if m == 1:
        owns_rows = core == 0
        owns_swa = core == 1
        owns_mhc = core == 2
        mhc_rows = slice(0, 1)
    elif m == 2:
        owns_rows = core == 0
        owns_swa = core == 1
        owns_mhc = core in (2, 3)
        mhc_rows = slice(core - 2, core - 1)
    else:
        mhc_start = core * m // 4
        mhc_stop = (core + 1) * m // 4
        owns_mhc = mhc_stop > mhc_start
        owns_rows = owns_mhc
        owns_swa = owns_mhc
        mhc_rows = slice(mhc_start, mhc_stop)
    owned = slice(0, m) if m <= 2 else mhc_rows
    owned_len = owned.stop - owned.start
    logical_all = slice(rank * m, (rank + 1) * m)
    logical = slice(rank * m + owned.start, rank * m + owned.stop)
    packet_row = slice(core, core + 1)
    dim = wkv.shape[0]
    rope_pairs = cos.shape[-1]
    cols = slice(core * (hidden // 4), (core + 1) * (hidden // 4))
    ic = slice(core * hidden, (core + 1) * hidden)
    q_width = wqa.shape[0] // 4
    q_cols = slice(core * q_width, (core + 1) * q_width)
    kv_width = dim // 4
    kv_cols = slice(core * kv_width, (core + 1) * kv_width)
    index_heads = wh.shape[0]
    heads_per_core = index_heads // 4
    head_rows = slice(core * heads_per_core, (core + 1) * heads_per_core)
    index_width = wi.shape[-2] // 4
    index_cols = slice(core * index_width, (core + 1) * index_width)
    index_dim = wi.shape[-2] // index_heads

    paged = selected_slots is not None
    top_k = packet_selected.shape[-1]
    batch = slots.shape[0] if len(slots.shape) == 2 else 1
    m_req = m // batch
    capacity = slots.shape[-1]
    total_slots = batch * capacity
    slots_1d = slots.reshape(total_slots) if batch > 1 else slots
    req_shard_mb = batch >= 4 and batch % 4 == 0
    shocm_slots = total_slots <= 131072
    block_capacity = blocks.shape[-1]
    shards_per_query = 4 // m_req
    q_owner = core // shards_per_query
    sub_core = core % shards_per_query
    block_limit = min((capacity + 7) // 8, block_capacity) if block_counts is None else block_capacity
    shard_width = (
        min(4608, block_limit * 8) if req_shard_mb else (block_capacity + shards_per_query - 1) // shards_per_query * 8
    )
    scan_width = min(4608 if req_shard_mb else 4096, shard_width)
    local_k = min(top_k, block_limit * 8) if req_shard_mb else min(top_k, shard_width)
    global_k = local_k if req_shard_mb else min(top_k, shards_per_query * local_k)
    if req_shard_mb:
        owns_merge = True
    elif batch > 1:
        merge_start = core * m // 4
        merge_stop = (core + 1) * m // 4
        owns_merge = merge_stop > merge_start
        merge_rows = slice(merge_start, merge_stop)
        merge_len = merge_stop - merge_start
    else:
        owns_merge = sub_core == 0

    RMS_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    ZERO_F32 = ax.dsl.zeros((1,), ax.fp32)
    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    ONE_I32 = ax.dsl.ones((1,), ax.int32)
    NEG_ONE_I32 = ax.dsl.full((1,), ax.int32, fill_value=-1)
    if owns_merge:
        SORT_PAD_F32 = ax.dsl.full((1,), ax.fp32, fill_value=-(1 << 24))
        INDEX_MASK_BITS = ax.dsl.from_numpy(np.array([-np.inf], dtype=np.float32).view(np.int32))
    ONE_U8 = ax.dsl.ones((1,), ax.uint8)
    ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)
    INDEX_HEAD_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=(index_heads * index_dim) ** -0.5)
    INDEX_MASK = ax.dsl.full((1,), ax.fp32, fill_value=-np.inf)
    SLOT_CAPACITY = ax.dsl.full((1,), ax.int32, fill_value=capacity)
    SHARDS_F32 = ax.dsl.full((1,), ax.fp32, fill_value=shards_per_query)
    CORE_BOUNDS = ax.dsl.from_numpy(np.arange(sub_core, sub_core + 2, dtype=np.int32))
    EIGHT_I32 = ax.dsl.full((1,), ax.int32, fill_value=8)
    BLOCK_STEP = ax.dsl.full((1,), ax.int32, fill_value=scan_width // 8)
    SCAN_BLOCK_ORDINALS = ax.dsl.from_numpy(np.arange(scan_width // 8, dtype=np.int32))
    BLOCK_LANES = ax.dsl.from_numpy(np.arange(8, dtype=np.int32).reshape(1, 8))
    LAST_BLOCK = ax.dsl.full((1,), ax.int32, fill_value=block_capacity - 1)
    BLOCK_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=block_limit)
    if batch > 1 and not req_shard_mb:
        BATCH_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=batch)
        M_REQ_I32 = ax.dsl.full((1,), ax.int32, fill_value=m_req)
        Q_OWNER_I32 = ax.dsl.full((1,), ax.int32, fill_value=q_owner)
        if owns_merge:
            MERGE_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=merge_len)
            MERGE_BASE = ax.dsl.full((1,), ax.int32, fill_value=merge_start)
            MERGE_SLOT_BASE = ax.dsl.from_numpy(
                np.array([(row // m_req) * capacity for row in range(merge_start, merge_stop)], dtype=np.int32)
            )
    elif req_shard_mb:
        REQ_SLOT_BASES = ax.dsl.from_numpy(np.arange(batch, dtype=np.int32) * capacity)
    if owns_rows:
        INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
        INV_QUERY_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wqa.shape[0])
    if owns_mhc:
        TWO = ax.dsl.full((1,), ax.fp32, fill_value=2)
        MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
        MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    if owns_swa:
        INV_KV_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / dim)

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
        # BF16[D] attention RMSNorm weights preloaded before WqA.
        norm_ocm = ax.dsl.load(norm)
        # FP32[Mo,4,1] incoming pre-mHC stream coefficients.
        coefficients = ax.dsl.load(incoming_pre[owned]).reshape(owned_len, 4, 1)
        # BF16[Q] query RMSNorm weights preloaded before WqA.
        nq_ocm = ax.dsl.load(nq)
    if owns_mhc:
        # FP32[24] attention mHC biases.
        base_ocm = ax.dsl.load(base)
        # FP32[3] attention mHC gains.
        gain_ocm = ax.dsl.load(gain)
    # FP32[M,1,P,1] token rotary cosines preloaded before Wi.
    cosine = ax.dsl.load(cos[logical_all]).reshape(m, 1, rope_pairs, 1)
    # FP32[M,1,P,1] token rotary sines preloaded before Wi.
    raw_sine = ax.dsl.load(sin[logical_all]).reshape(m, 1, rope_pairs, 1)
    # MXFP4[H_idx/4,D/2] index head-weight shard streamed ahead of WqA.
    w_head = ax.dsl.load(wh[head_rows])
    # E8M0[H_idx/4,D/32] index head-scale shard streamed ahead of WqA.
    s_head = ax.dsl.load(sh[head_rows])
    q_half = q_width // 2
    if q_width >= 128 and q_half % 32 == 0:
        q_cols_a = slice(q_cols.start, q_cols.start + q_half)
        q_cols_b = slice(q_cols.start + q_half, q_cols.stop)
        # MXFP4[Q/8,D/2] first compact WqA half-shard streamed first so WqA starts immediately after publish(x).
        wqa_a = ax.dsl.load(wqa[q_cols_a])
        # E8M0[Q/4,D/32] contiguous WqA scale shard streamed in one burst.
        sqa_local = ax.dsl.load(sqa[q_cols])
        # MXFP4[Q/8,D/2] second compact WqA half-shard streamed non-stop behind WqA_a.
        wqa_b = ax.dsl.load(wqa[q_cols_b])
    else:
        # MXFP4[Q/4,D/2] contiguous WqA weight shard queued ahead of barriers.
        wqa_local = ax.dsl.load(wqa[q_cols])
        # E8M0[Q/4,D/32] contiguous WqA scale shard queued ahead of barriers.
        sqa_local = ax.dsl.load(sqa[q_cols])
    mix_streams(old, branch, gains, weights, mixed_dtype=ax.bf16, r=streams[:, :, cols])
    # BF16[M,4,D/4] updated residual shard stored on WDMA concurrently with weight RDMA.
    ax.dsl.store(streams[:, :, cols], r=residual_out[:, :, cols])
    publish(streams)

    if owns_rows:
        folded = fold_streams(streams[owned], coefficients)
        rmsnorm(folded, norm_ocm, INV_HIDDEN_WIDTH, RMS_EPSILON, r=x[owned])
    publish(x)

    wi_rows = wi[..., index_cols, :]
    si_rows = si[..., index_cols, :]
    wi_panels = []
    if len(wi_rows.shape) == 2 or wi_rows.shape[0] == 1:
        wi_2d = wi_rows.reshape(*wi_rows.shape[-2:])
        si_2d = si_rows.reshape(*si_rows.shape[-2:])
        # MXFP4[OCi,Q/2] index query weight shard streamed during WqA CONV.
        wi_w = ax.dsl.load(wi_2d)
        # E8M0[OCi,Q/32] index query scale shard streamed during WqA CONV.
        wi_s = ax.dsl.load(si_2d)
        wi_panels.append((slice(0, wqa.shape[0]), wi_w, wi_s, False))
    else:
        wi_ic_step = wqa.shape[0] // wi_rows.shape[0]
        for ic_block in range(wi_rows.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # MXFP4[OCi,Qb/2] index query IC-block weight shard streamed during WqA CONV.
            wi_w = ax.dsl.load(wi_rows[b_sl].reshape(index_width, wi_rows.shape[-1]))
            # E8M0[OCi,Qb/32] index query IC-block scale shard streamed during WqA CONV.
            wi_s = ax.dsl.load(si_rows[b_sl].reshape(index_width, si_rows.shape[-1]))
            wi_panels.append((slice(ic_block * wi_ic_step, (ic_block + 1) * wi_ic_step), wi_w, wi_s, ic_block != 0))

    q = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    if q_width >= 128 and q_half % 32 == 0:
        linear(x, wqa_a, sqa_local[:q_half], k_tile=768, output_dtype=ax.bf16, r=q[:, q_cols_a])
        linear(x, wqa_b, sqa_local[q_half:], k_tile=768, output_dtype=ax.bf16, r=q[:, q_cols_b])
    else:
        q_oc_tile = 160 if q_width >= 320 and q_width % 160 == 0 else None
        linear(x, wqa_local, sqa_local, oc_tile=q_oc_tile, k_tile=768, output_dtype=ax.bf16, r=q[:, q_cols])
    weight_acc = linear(x, w_head, s_head, k_tile=1280, output_dtype=ax.bf16)
    publish(q)

    if owns_swa:
        # BF16[V] KV RMSNorm weights.
        nkv_ocm = ax.dsl.load(nkv)
    if owns_rows:
        rmsnorm(q[owned], nq_ocm, INV_QUERY_WIDTH, RMS_EPSILON, r=q[owned])
        # BF16[M,Q] normalized query latents stored directly into attn_send packet.
        ax.dsl.store(q[owned], r=q_latent[owned])
    publish(q)

    iq_local = ax.dsl.create_tensor((m, index_width), ax.bf16)
    for k_sl, wi_w, wi_s, add_flag in wi_panels:
        linear(
            q[:, k_sl],
            wi_w,
            wi_s,
            output_dtype=ax.bf16,
            output_add_assign=add_flag,
            r=iq_local,
        )
    # FP32[M,1,P,2] signed forward rotary sines.
    sine = ax.dsl.mul(raw_sine, ROPE_SIGNS)
    query_index = iq_local.reshape(m, heads_per_core, index_dim)
    rope(query_index, cosine, sine, r=query_index)
    # MXFP4[M,H_idx/4,I/2] quantized index query and U8[M,H_idx/4,I/32] E8M0 scales.
    iq_pay, iq_sc = ax.dsl.quantize(query_index, format=ax.mxfp4)
    iq_shared = ax.dsl.create_tensor((m, index_heads, index_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    iw_shared = ax.dsl.create_tensor((m, index_heads), ax.fp32, ax.MemoryType.SHARED_OCM)
    # BF16[M,H_idx/4,I] rounded index queries published in SHARED_OCM for local candidate scan.
    ax.dsl.dequantize(iq_pay, iq_sc, format=ax.mxfp4, r=iq_shared[:, head_rows])
    # FP32[M,H_idx/4] scaled index head weights published in SHARED_OCM.
    ax.dsl.mul(weight_acc, INDEX_HEAD_SCALE, output_dtype=ax.fp32, r=iw_shared[:, head_rows])

    index_keys = index.view(datatype.mxfp4_x2) if index.dtype == ax.uint8 else index
    index_steps = index_scale.view(ax.mxe8m0)
    # MXFP4[1,I/2] index key cache tensor descriptor.
    index_desc = make_kv_descriptor(
        index_keys,
        shape=index_keys.shape,
        strides=(index_keys.shape[1], 1),
        block_shape=(1, index_keys.shape[1]),
        start_addr=index_start_addr,
    )
    # E8M0[1,I/32] index scale cache tensor descriptor.
    index_scale_desc = make_kv_descriptor(
        index_steps,
        shape=index_steps.shape,
        strides=(index_steps.shape[1], 1),
        block_shape=(1, index_steps.shape[1]),
        start_addr=index_scale_start_addr,
    )
    pub_prep = [iq_shared, iw_shared]
    slot_step = ((total_slots + 3) // 4 + 31) // 32 * 32
    slot_sl = slice(min(core * slot_step, total_slots), min((core + 1) * slot_step, total_slots))
    if shocm_slots:
        sh_slots = ax.dsl.create_tensor((total_slots,), ax.int32, ax.MemoryType.SHARED_OCM)
        if slot_sl.start < slot_sl.stop:
            # I32[Sc] contiguous slot-table shard preloaded during Wi CONV avoiding loop 4B DDR AxGather.
            ax.dsl.load(slots_1d[slot_sl], r=sh_slots[slot_sl])
        pub_prep.append(sh_slots)
    slots_src = sh_slots if shocm_slots else slots_1d
    panel_step = min(1024, scan_width)

    if batch == 1:
        owner_local = slice(q_owner, q_owner + 1)
        owner_global = slice(rank * m + q_owner, rank * m + q_owner + 1)
        block_row = owner_global if blocks.shape[0] == 4 * m else owner_local
        sel_row = owner_global if selected is not None and selected.shape[0] == 4 * m else owner_local
        # I32[1] owner query absolute position.
        owner_pos = ax.dsl.load(positions[owner_global])
        # I32[1] causal visible token count.
        live_owner = ax.dsl.add(owner_pos, ONE_I32)
        if valid_lengths is not None:
            # I32[1] host-bounded visible key count.
            live_owner = ax.dsl.minimum(live_owner, ax.dsl.load(valid_lengths[owner_global]))
        # I32[1] visible key count bounded by slot table capacity.
        live_owner = ax.dsl.minimum(live_owner, SLOT_CAPACITY)
        # I32[B] candidate block table for this core's assigned query.
        table = ax.dsl.load(blocks[block_row]).reshape(block_capacity)
        block_count = BLOCK_LIMIT
        max_block_count = BLOCK_LIMIT
        if block_counts is not None:
            bc_rows = logical_all if block_counts.shape[0] == 4 * m else slice(0, m)
            # I32[M] active candidate block counts across owner queries.
            all_bc = ax.dsl.minimum(ax.dsl.load(block_counts[bc_rows]), BLOCK_LIMIT)
            block_count = all_bc[owner_local]
            if m == 1:
                max_block_count = block_count
            else:
                # I32[1] union candidate block count ensuring uniform range trip count across all 4 cores.
                max_block_count = ax.dsl.max(all_bc, dim=0, keepdim=True)
        # I32[2] candidate block shard numerators.
        bounds = ax.dsl.mul(block_count, CORE_BOUNDS)
        # I32[2] disjoint candidate block bounds for this sub-core.
        bounds = ax.dsl.div(bounds, SHARDS_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        scan_start, scan_stop = bounds[:1], bounds[1:]
        # I32[1] uniform per-core block span ensuring all 4 cores execute identical range trip counts.
        uniform_blk_span = ax.dsl.div(
            max_block_count, SHARDS_F32, high_precision=True, output_dtype=ax.int32, output_rounding=2
        )
        # I32[1] uniform loop end bound while scan_stop masks out-of-shard blocks inside the body.
        loop_stop = ax.dsl.add(scan_start, uniform_blk_span)
        publish(*pub_prep)

        query_mat = iq_shared[owner_local].reshape(index_heads, index_dim)
        head_weights = iw_shared[owner_local].reshape(1, index_heads, 1)
        sub_shard = slice(sub_core * local_k, (sub_core + 1) * local_k)
        all_scores = ax.dsl.create_tensor((m, shards_per_query * local_k), ax.fp32, ax.MemoryType.SHARED_OCM)
        all_ids = ax.dsl.create_tensor((m, shards_per_query * local_k), ax.int32, ax.MemoryType.SHARED_OCM)

        def scan_candidate_tile(first, best_scores, best_ids):
            # I32[S/8] candidate block ordinals in this scan tile.
            block = ax.dsl.add(SCAN_BLOCK_ORDINALS, first)
            # U8[S/8] saturated distance to shard end.
            distance = ax.dsl.sub(scan_stop, block, output_dtype=ax.uint8)
            # U8[S/8] binary in-shard block mask.
            keep = ax.dsl.minimum(distance, ONE_U8)
            # I32[S/8] address-safe candidate ordinals.
            safe_blk = ax.dsl.minimum(block, LAST_BLOCK)
            # I32[S/8] logical block IDs gathered from candidate table.
            group = ax.dsl.index_select(table, safe_blk, dim=0)
            # I32[S/8,1] starting key ID of each candidate block.
            base_key = ax.dsl.mul(group.reshape(-1, 1), EIGHT_I32)
            # I32[S] expanded candidate logical key IDs.
            ids = ax.dsl.add(base_key, BLOCK_LANES).reshape(-1)
            # I32[S] nonnegative lower-bound check excluding -1 block holes.
            lower = ax.dsl.add(ids, ONE_I32)
            # I32[S] causal upper-bound check.
            upper = ax.dsl.sub(live_owner, ids)
            # I32[S] binary lower-bound indicator.
            lower = ax.dsl.clip(lower, min=0, max=1)
            # I32[S] binary upper-bound indicator.
            upper = ax.dsl.clip(upper, min=0, max=1)
            # U8[S] causal candidate key mask.
            visible = ax.dsl.mul(lower, upper, output_dtype=ax.uint8)
            # U8[S] combined in-shard causal candidate key mask.
            keep = ax.dsl.minimum(keep.reshape(-1, 1), visible.reshape(-1, 8)).reshape(-1)
            # I32[S] address-safe logical key IDs.
            safe = ax.dsl.mul(ids, keep, output_dtype=ax.int32)
            # I32[S] mapped physical index slots gathered on TENG when slots are in SHARED_OCM.
            physical = ax.dsl.index_select(slots_src, safe, dim=0)
            scores = ax.dsl.create_tensor((1, scan_width), ax.fp32)
            for start in range(0, scan_width, panel_step):
                panel = slice(start, min(start + panel_step, scan_width))
                p_w = panel.stop - panel.start
                # MXFP4[P,I/2] candidate key panel gathered via tensor descriptor.
                tile_keys = index_desc.load((physical[panel], 0))
                # E8M0[P,I/32] candidate scale panel gathered via tensor descriptor.
                tile_scale = index_scale_desc.load((physical[panel], 0))
                dot = linear(query_mat, tile_keys, tile_scale, output_dtype=ax.fp32)
                dot_3d = dot.reshape(1, index_heads, p_w)
                # FP32[1,H_idx,P] ReLU-activated per-head index scores in-place.
                ax.dsl.maximum(dot_3d, ZERO_F32, r=dot_3d)
                # FP32[1,H_idx,P] head-weighted ReLU index scores (SSA enables fmr_float fusion with sum).
                weighted_3d = ax.dsl.mul(dot_3d, head_weights)
                # FP32[1,P] summed index scores across heads.
                ax.dsl.sum(weighted_3d, dim=-2, output_dtype=ax.fp32, r=scores[:, panel])
            # FP32[1,S] causally masked candidate scores.
            scores = ax.dsl.where(keep.reshape(1, -1), scores, INDEX_MASK)
            # FP32[1,L+S] concatenated prior winners and current tile scores.
            merged = ax.dsl.concat(best_scores, scores, dim=-1)
            # I32[1,L+S] concatenated prior winner IDs and current tile IDs.
            merged_ids = ax.dsl.concat(best_ids, ids.reshape(1, -1), dim=-1)
            # FP32[1,L] updated shard Top-L scores in SHARED_OCM and I32[1,L] winner offsets.
            _, order = ax.dsl.topk(merged, k=local_k, r_values=best_scores)
            # I32[1,L] updated shard Top-L logical IDs in SHARED_OCM.
            ax.dsl.index_select(merged_ids.reshape(-1), order, dim=0, r=best_ids)
            return best_scores, best_ids

        # FP32[1,L] initial -inf shard Top-L scores in SHARED_OCM.
        ax.dsl.expand(INDEX_MASK, shape=(1, local_k), r=all_scores[owner_local, sub_shard])
        # I32[1,L] initial -1 shard Top-L logical IDs in SHARED_OCM.
        ax.dsl.expand(NEG_ONE_I32, shape=(1, local_k), r=all_ids[owner_local, sub_shard])
        scan_index = ax.dsl.create_tensor((1,), ax.int32)
        # (FP32[1,L], I32[1,L]) shard Top-L scores and logical IDs updated across candidate tiles.
        ax.dsl.range(
            scan_index,
            scan_start,
            loop_stop,
            BLOCK_STEP,
            scan_candidate_tile,
            all_scores[owner_local, sub_shard],
            all_ids[owner_local, sub_shard],
        )
        publish(all_scores, all_ids)
    elif req_shard_mb:
        # MXFP4[24,D/2] single-stream mHC weight shard loaded concurrently with index-pool SHARED_OCM preload.
        mhc_w = ax.dsl.load(hc[:, ic])
        # E8M0[24,D/32] single-stream mHC scale shard.
        mhc_s = load_mhc_scale_shard(hc_scale, ic)
        # MXFP4[V/4,D/2] SWA KV weight shard.
        wkv_local = ax.dsl.load(wkv[kv_cols])
        # E8M0[V/4,D/32] SWA KV scale shard.
        skv_local = ax.dsl.load(skv[kv_cols])
        k = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        mhc_part = ax.dsl.create_tensor((4, m, 24), ax.bf16, ax.MemoryType.SHARED_OCM)
        square_part = ax.dsl.create_tensor((4, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
        linear(x, wkv_local, skv_local, k_tile=768, output_dtype=ax.bf16, r=k[:, kv_cols])
        stream_rows = streams.reshape(m, 4 * hidden)[:, ic]
        linear(
            stream_rows,
            mhc_w,
            mhc_s,
            k_tile=1024,
            output_dtype=ax.bf16,
            r=mhc_part[packet_row].reshape(m, 24),
        )
        # FP32[M,D] squared stream activations.
        squares = ax.dsl.mul(stream_rows, stream_rows, output_dtype=ax.fp32)
        # FP32[M,1] sum of squares for this stream.
        ax.dsl.sum(squares, dim=-1, keepdim=True, output_dtype=ax.fp32, r=square_part[packet_row].reshape(m, 1))
        blocks_rank = blocks[logical_all] if blocks.shape[0] == 4 * m else blocks
        # I32[M] owner query absolute positions.
        pos_rank = ax.dsl.load(positions[logical_all])
        # I32[M] causal visible token counts across owner queries.
        live_rank = ax.dsl.add(pos_rank, ONE_I32)
        if valid_lengths is not None:
            # I32[M] host-bounded visible key counts for owner queries.
            vlen_rank = ax.dsl.load(valid_lengths[logical_all])
            # I32[M] clamped visible key counts.
            live_rank = ax.dsl.minimum(live_rank, vlen_rank)
        # I32[M] visible key counts bounded by per-request slot capacity.
        live_rank = ax.dsl.minimum(live_rank, SLOT_CAPACITY)
        if block_counts is not None:
            bc_rows = logical_all if block_counts.shape[0] == 4 * m else slice(0, m)
            # I32[M] active candidate block counts clamped to block_limit.
            all_bc = ax.dsl.minimum(ax.dsl.load(block_counts[bc_rows]), BLOCK_LIMIT)
            # I32[1] uniform global candidate block bound ensuring identical range trip counts across all 4 cores.
            max_bc_all = ax.dsl.max(all_bc, dim=0, keepdim=True)
        else:
            all_bc = None
            max_bc_all = BLOCK_LIMIT
        pub_prep.extend((k, mhc_part, square_part))
        publish(*pub_prep)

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
            # FP32[Mt,4] next pre-mHC coefficients stored to DDR.
            ax.dsl.store(pre, r=next_pre[mhc_rows])
            # FP32[Mt,4] attention post-mHC coefficients stored to DDR.
            ax.dsl.store(post_scale, r=post[mhc_rows])
            # FP32[Mt,4,4] attention balanced Sinkhorn matrix stored to DDR.
            ax.dsl.store(mixing, r=comb[mhc_rows])
        if owns_swa:
            kv = rmsnorm(k[owned], nkv_ocm, INV_KV_WIDTH, RMS_EPSILON)
            rope(kv, cosine[owned], sine[owned], r=kv)
            # E4M3[Mo,V] SWA payload and U8[Mo,V/32] E8M0 scales.
            sw_pay, sw_sc = ax.dsl.quantize(kv, format=ax.mxfp8_e4m3)
            # E4M3[Mo,V] SWA payload stored into attn_send packet.
            ax.dsl.store(sw_pay, r=sw[owned])
            # U8[Mo,V/32] SWA scales stored into attn_send packet.
            ax.dsl.store(sw_sc, r=ss[owned])

        # Request-sharded candidate block scan: each core owns batch//4 disjoint requests in one uniform-trip range loop.
        q_start = core * m // 4
        q_stop = (core + 1) * m // 4
        n_q_core = q_stop - q_start
        # I32[Mo,B] owned candidate block tables loaded once in one contiguous burst.
        tables_owned = ax.dsl.load(blocks_rank[q_start:q_stop])
        owned_queries = []
        for qi_l in range(n_q_core):
            q_idx = q_start + qi_l
            q_sl = slice(q_idx, q_idx + 1)
            b_i = q_idx // m_req
            slot_base_q = REQ_SLOT_BASES[b_i : b_i + 1]
            live_q = live_rank[q_sl]
            bc_q = all_bc[q_sl] if all_bc is not None else BLOCK_LIMIT
            table_q = tables_owned[qi_l : qi_l + 1].reshape(block_capacity)
            q_mat = iq_shared[q_sl].reshape(index_heads, index_dim)
            hw_q = iw_shared[q_sl].reshape(1, index_heads, 1)
            owned_queries.append((q_idx, q_sl, slot_base_q, live_q, bc_q, table_q, q_mat, hw_q))

        def scan_tile_core(first, *carried):
            # I32[S/8] candidate block ordinals in this scan tile.
            block = ax.dsl.add(SCAN_BLOCK_ORDINALS, first)
            # I32[S/8] address-safe candidate ordinals.
            safe_blk = ax.dsl.minimum(block, LAST_BLOCK)
            next_carried = []
            for qi_l, (_q_idx, _q_sl, slot_base_q, live_q, bc_q, table_q, q_mat, hw_q) in enumerate(owned_queries):
                # U8[S/8] saturated distance to query candidate block count.
                distance = ax.dsl.sub(bc_q, block, output_dtype=ax.uint8)
                # U8[S/8] binary in-count block mask.
                keep = ax.dsl.minimum(distance, ONE_U8)
                # I32[S/8] logical block IDs gathered from candidate table.
                group = ax.dsl.index_select(table_q, safe_blk, dim=0)
                # I32[S/8,1] starting key ID of each candidate block.
                base_key = ax.dsl.mul(group.reshape(-1, 1), EIGHT_I32)
                # I32[S] expanded candidate logical key IDs.
                ids = ax.dsl.add(base_key, BLOCK_LANES).reshape(-1)
                # I32[S] nonnegative lower-bound check excluding -1 block holes.
                lower = ax.dsl.add(ids, ONE_I32)
                # I32[S] causal upper-bound check.
                upper = ax.dsl.sub(live_q, ids)
                # I32[S] binary lower-bound indicator.
                lower = ax.dsl.clip(lower, min=0, max=1)
                # I32[S] binary upper-bound indicator.
                upper = ax.dsl.clip(upper, min=0, max=1)
                # U8[S] causal candidate key mask.
                visible = ax.dsl.mul(lower, upper, output_dtype=ax.uint8)
                # U8[S] combined in-count causal candidate key mask.
                keep_k = ax.dsl.minimum(keep.reshape(-1, 1), visible.reshape(-1, 8)).reshape(-1)
                # I32[S] address-safe logical key IDs.
                safe = ax.dsl.mul(ids, keep_k, output_dtype=ax.int32)
                # I32[S] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe, slot_base_q)
                # I32[S] mapped physical index slots gathered from slots_src.
                physical = ax.dsl.index_select(slots_src, safe_flat, dim=0)
                scores = ax.dsl.create_tensor((1, scan_width), ax.fp32)
                for start in range(0, scan_width, panel_step):
                    panel = slice(start, min(start + panel_step, scan_width))
                    p_w = panel.stop - panel.start
                    # MXFP4[P,I/2] candidate key panel gathered via tensor descriptor.
                    tile_keys = index_desc.load((physical[panel], 0))
                    # E8M0[P,I/32] candidate scale panel gathered via tensor descriptor.
                    tile_scale = index_scale_desc.load((physical[panel], 0))
                    dot = linear(q_mat, tile_keys, tile_scale, output_dtype=ax.fp32)
                    dot_3d = dot.reshape(1, index_heads, p_w)
                    # FP32[1,H_idx,P] ReLU-activated per-head index scores in-place.
                    ax.dsl.maximum(dot_3d, ZERO_F32, r=dot_3d)
                    # FP32[1,H_idx,P] head-weighted ReLU index scores.
                    weighted_3d = ax.dsl.mul(dot_3d, hw_q)
                    # FP32[1,P] summed index scores across heads.
                    ax.dsl.sum(weighted_3d, dim=-2, output_dtype=ax.fp32, r=scores[:, panel])
                # FP32[1,S] causally masked candidate scores.
                scores = ax.dsl.where(keep_k.reshape(1, -1), scores, INDEX_MASK)
                prev_s, prev_i = carried[2 * qi_l], carried[2 * qi_l + 1]
                # FP32[1,K+S] concatenated prior winners and current tile scores.
                merged = ax.dsl.concat(prev_s, scores, dim=-1)
                # I32[1,K+S] concatenated prior winner IDs and current tile IDs.
                merged_ids = ax.dsl.concat(prev_i, ids.reshape(1, -1), dim=-1)
                # FP32[1,K] updated Top-K scores and I32[1,K] winner offsets.
                _, order = ax.dsl.topk(merged, k=local_k, r_values=prev_s)
                # I32[1,K] updated Top-K logical IDs.
                ax.dsl.index_select(merged_ids.reshape(-1), order, dim=0, r=prev_i)
                next_carried.extend((prev_s, prev_i))
            return tuple(next_carried)

        local_init = []
        for _ in range(n_q_core):
            bs = ax.dsl.create_tensor((1, local_k), ax.fp32)
            bi = ax.dsl.create_tensor((1, local_k), ax.int32)
            # FP32[1,K] initial -inf Top-K scores.
            ax.dsl.expand(INDEX_MASK, shape=(1, local_k), r=bs)
            # I32[1,K] initial -1 Top-K logical IDs.
            ax.dsl.expand(NEG_ONE_I32, shape=(1, local_k), r=bi)
            local_init.extend((bs, bi))
        scan_index = ax.dsl.create_tensor((1,), ax.int32)
        # (FP32[1,K], I32[1,K], ...) owned queries Top-K winners across uniform candidate block tiles.
        done = ax.dsl.range(scan_index, ZERO_I32, max_bc_all, BLOCK_STEP, scan_tile_core, *local_init)
        for qi_l, (q_idx, q_sl, slot_base_q, _live_q, _bc_q, _table_q, _q_mat, _hw_q) in enumerate(owned_queries):
            top_scores, best = done[2 * qi_l], done[2 * qi_l + 1]
            # BF16[1,G] non-zero score-bit difference against -inf.
            delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
            # BF16[1,G] unit-clamped difference.
            unit = ax.dsl.clip(delta, min=-1, max=1)
            # U8[1,G] finite-winner validity flags.
            valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
            # I32[1,G] winner IDs with invalid entries set to -1.
            padded_ids = ax.dsl.where(valid_pick, best, NEG_ONE_I32)
            # FP32[1,G] negated IDs in FP32 for cast-free ascending Top-K sort.
            reverse_keys = ax.dsl.sub(ZERO_F32, padded_ids, output_dtype=ax.fp32)
            # FP32[1,G] FP32 sort keys placing invalid entries last.
            sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD_F32)
            # FP32[1,G] sorted keys and I32[1,G] ascending permutation indices.
            _, sort_order = ax.dsl.topk(sort_keys, k=global_k)
            picks = ax.dsl.create_tensor((1, top_k), ax.int32)
            if global_k < top_k:
                # I32[1,K] -1 padding initialized before writing the G sorted winners.
                ax.dsl.expand(NEG_ONE_I32, shape=(1, top_k), r=picks)
            # I32[1,G] ascending logical key IDs with -1 padding last.
            ax.dsl.index_select(padded_ids.reshape(-1), sort_order, dim=0, r=picks[:, :global_k])
            if selected is not None:
                sel_q = slice(rank * m + q_idx, rank * m + q_idx + 1) if selected.shape[0] == 4 * m else q_sl
                # I32[1,K] selected logical IDs stored to DDR.
                ax.dsl.store(picks, r=selected[sel_q])
            if paged:
                # I32[1,K] negative-ID indicator for padded Top-K lanes.
                pick_clip = ax.dsl.clip(picks, min=-1, max=0)
                # U8[1,K] valid selection mask.
                keep_sel = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
                # I32[1,K] address-safe logical IDs.
                safe_sel = ax.dsl.mul(picks, keep_sel, output_dtype=ax.int32)
                # I32[1,K] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe_sel, slot_base_q)
                # I32[1,K] mapped physical KV slots gathered from slots_src.
                physical_sel = ax.dsl.index_select(slots_src, safe_flat.reshape(-1), dim=0).reshape(1, top_k)
                # I32[1,K] physical slots with -1 padding.
                out_sel = ax.dsl.where(keep_sel, physical_sel, NEG_ONE_I32)
                # I32[1,K] selected physical KV slots stored into attn_send packet.
                ax.dsl.store(out_sel, r=packet_selected[q_sl])
            else:
                # I32[1,K] selected logical IDs stored into attn_send packet.
                ax.dsl.store(picks, r=packet_selected[q_sl])

        return q_latent, packet_selected, next_pre, post, comb, sw, ss, residual_out
    else:
        blocks_rank = blocks[logical_all] if blocks.shape[0] == 4 * m else blocks
        # I32[M] owner query absolute positions.
        pos_rank = ax.dsl.load(positions[logical_all])
        if valid_lengths is not None:
            # I32[M] host-bounded visible key counts for owner queries.
            vlen_rank = ax.dsl.load(valid_lengths[logical_all])
        if block_counts is not None:
            bc_rows = logical_all if block_counts.shape[0] == 4 * m else slice(0, m)
            # I32[M] active candidate block counts clamped to block_limit.
            all_bc = ax.dsl.minimum(ax.dsl.load(block_counts[bc_rows]), BLOCK_LIMIT)
        publish(*pub_prep)

        all_scores = ax.dsl.create_tensor((shards_per_query, m, local_k), ax.fp32, ax.MemoryType.SHARED_OCM)
        all_ids = ax.dsl.create_tensor((shards_per_query, m, local_k), ax.int32, ax.MemoryType.SHARED_OCM)
        scores_sub = all_scores[sub_core : sub_core + 1].reshape(m, local_k)
        ids_sub = all_ids[sub_core : sub_core + 1].reshape(m, local_k)

        def scan_batch_req(b_idx, sc_acc, id_acc):
            if m_req == 1:
                q_local_idx = b_idx
            else:
                # I32[1] request-base local query index.
                b_base = ax.dsl.mul(b_idx, M_REQ_I32)
                # I32[1] owned local query index inside request b.
                q_local_idx = ax.dsl.add(b_base, Q_OWNER_I32)
            # I32[1] owner query absolute position.
            owner_pos = ax.dsl.index_select(pos_rank, q_local_idx, dim=0)
            # I32[1] causal visible token count.
            live_owner = ax.dsl.add(owner_pos, ONE_I32)
            if valid_lengths is not None:
                # I32[1] host-bounded visible key count for this query.
                vlen_q = ax.dsl.index_select(vlen_rank, q_local_idx, dim=0)
                # I32[1] clamped visible key count.
                live_owner = ax.dsl.minimum(live_owner, vlen_q)
            # I32[1] visible key count bounded by per-request slot table capacity.
            live_owner = ax.dsl.minimum(live_owner, SLOT_CAPACITY)
            # I32[B] candidate block table for this query loaded via dynamic_ld.
            table = ax.dsl.dynamic_ld(blocks_rank, q_local_idx, dim=(0,), output_shape=(1, block_capacity)).reshape(
                block_capacity
            )
            block_count = BLOCK_LIMIT
            max_block_count = BLOCK_LIMIT
            if block_counts is not None:
                # I32[1] active candidate block count for this query.
                block_count = ax.dsl.index_select(all_bc, q_local_idx, dim=0)
                if m_req == 1:
                    max_block_count = block_count
                else:
                    # I32[1,2] active candidate block counts for request b's pair of queries.
                    bc_pair = ax.dsl.index_select(all_bc.reshape(batch, m_req), b_idx, dim=0)
                    # I32[1] uniform request block count across all 4 cores.
                    max_block_count = ax.dsl.max(bc_pair, dim=-1)
            # I32[2] candidate block shard numerators.
            bounds = ax.dsl.mul(block_count, CORE_BOUNDS)
            # I32[2] disjoint candidate block bounds for this sub-core.
            bounds = ax.dsl.div(bounds, SHARDS_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            scan_start, scan_stop = bounds[:1], bounds[1:]
            # I32[1] uniform per-core block span for this request.
            uniform_blk_span = ax.dsl.div(
                max_block_count, SHARDS_F32, high_precision=True, output_dtype=ax.int32, output_rounding=2
            )
            # I32[1] uniform loop end bound while scan_stop masks out-of-shard blocks inside the body.
            loop_stop = ax.dsl.add(scan_start, uniform_blk_span)
            # I32[1] flattened per-request slot-table base offset.
            slot_base = ax.dsl.mul(b_idx, SLOT_CAPACITY)
            # BF16[H_idx,I] rounded index queries for this query.
            query_mat = ax.dsl.index_select(iq_shared, q_local_idx, dim=0).reshape(index_heads, index_dim)
            # FP32[1,H_idx,1] scaled index head weights for this query.
            head_weights = ax.dsl.index_select(iw_shared, q_local_idx, dim=0).reshape(1, index_heads, 1)

            def scan_tile_b(first, best_scores, best_ids):
                # I32[S/8] candidate block ordinals in this scan tile.
                block = ax.dsl.add(SCAN_BLOCK_ORDINALS, first)
                # U8[S/8] saturated distance to shard end.
                distance = ax.dsl.sub(scan_stop, block, output_dtype=ax.uint8)
                # U8[S/8] binary in-shard block mask.
                keep = ax.dsl.minimum(distance, ONE_U8)
                # I32[S/8] address-safe candidate ordinals.
                safe_blk = ax.dsl.minimum(block, LAST_BLOCK)
                # I32[S/8] logical block IDs gathered from candidate table.
                group = ax.dsl.index_select(table, safe_blk, dim=0)
                # I32[S/8,1] starting key ID of each candidate block.
                base_key = ax.dsl.mul(group.reshape(-1, 1), EIGHT_I32)
                # I32[S] expanded candidate logical key IDs.
                ids = ax.dsl.add(base_key, BLOCK_LANES).reshape(-1)
                # I32[S] nonnegative lower-bound check excluding -1 block holes.
                lower = ax.dsl.add(ids, ONE_I32)
                # I32[S] causal upper-bound check.
                upper = ax.dsl.sub(live_owner, ids)
                # I32[S] binary lower-bound indicator.
                lower = ax.dsl.clip(lower, min=0, max=1)
                # I32[S] binary upper-bound indicator.
                upper = ax.dsl.clip(upper, min=0, max=1)
                # U8[S] causal candidate key mask.
                visible = ax.dsl.mul(lower, upper, output_dtype=ax.uint8)
                # U8[S] combined in-shard causal candidate key mask.
                keep = ax.dsl.minimum(keep.reshape(-1, 1), visible.reshape(-1, 8)).reshape(-1)
                # I32[S] address-safe logical key IDs.
                safe = ax.dsl.mul(ids, keep, output_dtype=ax.int32)
                # I32[S] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe, slot_base)
                # I32[S] mapped physical index slots gathered from slots_src.
                physical = ax.dsl.index_select(slots_src, safe_flat, dim=0)
                scores = ax.dsl.create_tensor((1, scan_width), ax.fp32)
                for start in range(0, scan_width, panel_step):
                    panel = slice(start, min(start + panel_step, scan_width))
                    p_w = panel.stop - panel.start
                    # MXFP4[P,I/2] candidate key panel gathered via tensor descriptor.
                    tile_keys = index_desc.load((physical[panel], 0))
                    # E8M0[P,I/32] candidate scale panel gathered via tensor descriptor.
                    tile_scale = index_scale_desc.load((physical[panel], 0))
                    dot = linear(query_mat, tile_keys, tile_scale, output_dtype=ax.fp32)
                    dot_3d = dot.reshape(1, index_heads, p_w)
                    # FP32[1,H_idx,P] ReLU-activated per-head index scores in-place.
                    ax.dsl.maximum(dot_3d, ZERO_F32, r=dot_3d)
                    # FP32[1,H_idx,P] head-weighted ReLU index scores.
                    weighted_3d = ax.dsl.mul(dot_3d, head_weights)
                    # FP32[1,P] summed index scores across heads.
                    ax.dsl.sum(weighted_3d, dim=-2, output_dtype=ax.fp32, r=scores[:, panel])
                # FP32[1,S] causally masked candidate scores.
                scores = ax.dsl.where(keep.reshape(1, -1), scores, INDEX_MASK)
                # FP32[1,L+S] concatenated prior winners and current tile scores.
                merged = ax.dsl.concat(best_scores, scores, dim=-1)
                # I32[1,L+S] concatenated prior winner IDs and current tile IDs.
                merged_ids = ax.dsl.concat(best_ids, ids.reshape(1, -1), dim=-1)
                # FP32[1,L] updated shard Top-L scores and I32[1,L] winner offsets.
                _, order = ax.dsl.topk(merged, k=local_k, r_values=best_scores)
                # I32[1,L] updated shard Top-L logical IDs.
                ax.dsl.index_select(merged_ids.reshape(-1), order, dim=0, r=best_ids)
                return best_scores, best_ids

            best_s = ax.dsl.create_tensor((1, local_k), ax.fp32)
            best_i = ax.dsl.create_tensor((1, local_k), ax.int32)
            # FP32[1,L] initial -inf shard Top-L scores.
            ax.dsl.expand(INDEX_MASK, shape=(1, local_k), r=best_s)
            # I32[1,L] initial -1 shard Top-L logical IDs.
            ax.dsl.expand(NEG_ONE_I32, shape=(1, local_k), r=best_i)
            scan_index = ax.dsl.create_tensor((1,), ax.int32)
            # (FP32[1,L], I32[1,L]) shard Top-L winners across candidate tiles for request b.
            best_s, best_i = ax.dsl.range(scan_index, scan_start, loop_stop, BLOCK_STEP, scan_tile_b, best_s, best_i)
            # FP32[M,L] shard Top-L scores scattered into SHARED_OCM for query q_local_idx.
            ax.dsl.select_scatter(best_s, q_local_idx, dim=0, r=sc_acc)
            # I32[M,L] shard Top-L IDs scattered into SHARED_OCM for query q_local_idx.
            ax.dsl.select_scatter(best_i, q_local_idx, dim=0, r=id_acc)
            return sc_acc, id_acc

        b_iter = ax.dsl.create_tensor((1,), ax.int32)
        # (FP32[M,L], I32[M,L]) shard Top-L scores and IDs computed across all B requests.
        scores_sub, ids_sub = ax.dsl.range(b_iter, ZERO_I32, BATCH_LIMIT, ONE_I32, scan_batch_req, scores_sub, ids_sub)
        publish(all_scores, all_ids)

    # MXFP4[24,D/2] single-stream mHC weight shard loaded after range loop to overlap CONV with DAU Top-K merge.
    mhc_w = ax.dsl.load(hc[:, ic])
    # E8M0[24,D/32] single-stream mHC scale shard loaded after range loop.
    mhc_s = load_mhc_scale_shard(hc_scale, ic)
    # MXFP4[V/4,D/2] SWA KV weight shard loaded after range loop so body_0 enters range without RDMA wait.
    wkv_local = ax.dsl.load(wkv[kv_cols])
    # E8M0[V/4,D/32] SWA KV scale shard loaded after range loop.
    skv_local = ax.dsl.load(skv[kv_cols])
    k = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    mhc_part = ax.dsl.create_tensor((4, m, 24), ax.bf16, ax.MemoryType.SHARED_OCM)
    square_part = ax.dsl.create_tensor((4, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    linear(x, wkv_local, skv_local, k_tile=768, output_dtype=ax.bf16, r=k[:, kv_cols])
    stream_rows = streams.reshape(m, 4 * hidden)[:, ic]
    linear(
        stream_rows,
        mhc_w,
        mhc_s,
        k_tile=1024,
        output_dtype=ax.bf16,
        r=mhc_part[packet_row].reshape(m, 24),
    )
    # FP32[M,D] squared stream activations.
    squares = ax.dsl.mul(stream_rows, stream_rows, output_dtype=ax.fp32)
    # FP32[M,1] sum of squares for this stream.
    ax.dsl.sum(squares, dim=-1, keepdim=True, output_dtype=ax.fp32, r=square_part[packet_row].reshape(m, 1))
    publish(k, mhc_part, square_part)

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
        # FP32[Mt,4] next pre-mHC coefficients stored to DDR concurrently with final Top-K merge.
        ax.dsl.store(pre, r=next_pre[mhc_rows])
        # FP32[Mt,4] attention post-mHC coefficients stored to DDR concurrently with final Top-K merge.
        ax.dsl.store(post_scale, r=post[mhc_rows])
        # FP32[Mt,4,4] attention balanced Sinkhorn matrix stored to DDR concurrently with final Top-K merge.
        ax.dsl.store(mixing, r=comb[mhc_rows])

    if batch == 1 and owns_merge:
        # FP32[1,G] global winning scores and I32[1,G] winner offsets overlapped with mHC and SWA RoPE.
        top_scores, order = ax.dsl.topk(all_scores[owner_local], k=global_k)
        # I32[1,G] global winning logical key IDs.
        best = ax.dsl.index_select(all_ids[owner_local].reshape(-1), order, dim=0)
        # BF16[1,G] non-zero score-bit difference against -inf.
        delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
        # BF16[1,G] unit-clamped difference.
        unit = ax.dsl.clip(delta, min=-1, max=1)
        # U8[1,G] finite-winner validity flags.
        valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
        # I32[1,G] winner IDs with invalid entries set to -1.
        padded_ids = ax.dsl.where(valid_pick, best, NEG_ONE_I32)
        # FP32[1,G] negated IDs in FP32 for cast-free ascending Top-K sort.
        reverse_keys = ax.dsl.sub(ZERO_F32, padded_ids, output_dtype=ax.fp32)
        # FP32[1,G] FP32 sort keys placing invalid entries last without INT32<->FP32 cast jobs.
        sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD_F32)
        # FP32[1,G] sorted keys and I32[1,G] ascending permutation indices.
        _, sort_order = ax.dsl.topk(sort_keys, k=global_k)
        picks = ax.dsl.create_tensor((1, top_k), ax.int32)
        if global_k < top_k:
            # I32[1,K] -1 padding initialized before writing the G sorted winners.
            ax.dsl.expand(NEG_ONE_I32, shape=(1, top_k), r=picks)
        # I32[1,G] ascending logical key IDs with -1 padding last.
        ax.dsl.index_select(padded_ids.reshape(-1), sort_order, dim=0, r=picks[:, :global_k])
        if selected is not None:
            # I32[1,K] selected logical IDs stored to DDR.
            ax.dsl.store(picks, r=selected[sel_row])
        if paged:
            # I32[1,K] negative-ID indicator for padded Top-K lanes.
            pick_clip = ax.dsl.clip(picks, min=-1, max=0)
            # U8[1,K] valid selection mask.
            keep_sel = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
            # I32[1,K] address-safe logical IDs.
            safe_sel = ax.dsl.mul(picks, keep_sel, output_dtype=ax.int32)
            # I32[1,K] mapped physical KV slots gathered on TENG when slots are in SHARED_OCM.
            physical_sel = ax.dsl.index_select(slots_src, safe_sel.reshape(-1), dim=0).reshape(1, top_k)
            # I32[1,K] physical slots with -1 padding.
            out_sel = ax.dsl.where(keep_sel, physical_sel, NEG_ONE_I32)
            # I32[1,K] selected physical KV slots stored into attn_send packet.
            ax.dsl.store(out_sel, r=packet_selected[owner_local])
        else:
            # I32[1,K] selected logical IDs stored into attn_send packet in ring mode.
            ax.dsl.store(picks, r=packet_selected[owner_local])
    elif batch > 1 and owns_merge:
        picks_buf = ax.dsl.create_tensor((merge_len, top_k), ax.int32)
        pkt_buf = ax.dsl.create_tensor((merge_len, top_k), ax.int32)

        def merge_row(r_idx, p_acc, pkt_acc):
            # I32[1] global owner-row index in [0, M).
            row_idx = ax.dsl.add(MERGE_BASE, r_idx)
            s_parts = []
            i_parts = []
            for s in range(shards_per_query):
                # FP32[1,L] shard s Top-L scores for row_idx.
                s_parts.append(ax.dsl.index_select(all_scores[s : s + 1].reshape(m, local_k), row_idx, dim=0))
                # I32[1,L] shard s Top-L IDs for row_idx.
                i_parts.append(ax.dsl.index_select(all_ids[s : s + 1].reshape(m, local_k), row_idx, dim=0))
            # FP32[1,S*L] concatenated shard scores for row_idx.
            row_scores = ax.dsl.concat(*s_parts, dim=-1)
            # I32[1,S*L] concatenated shard IDs for row_idx.
            row_ids = ax.dsl.concat(*i_parts, dim=-1)
            # FP32[1,G] global winning scores and I32[1,G] winner offsets.
            top_scores, order = ax.dsl.topk(row_scores, k=global_k)
            # I32[1,G] global winning logical key IDs.
            best = ax.dsl.index_select(row_ids.reshape(-1), order, dim=0)
            # BF16[1,G] non-zero score-bit difference against -inf.
            delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
            # BF16[1,G] unit-clamped difference.
            unit = ax.dsl.clip(delta, min=-1, max=1)
            # U8[1,G] finite-winner validity flags.
            valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
            # I32[1,G] winner IDs with invalid entries set to -1.
            padded_ids = ax.dsl.where(valid_pick, best, NEG_ONE_I32)
            # FP32[1,G] negated IDs in FP32 for cast-free ascending Top-K sort.
            reverse_keys = ax.dsl.sub(ZERO_F32, padded_ids, output_dtype=ax.fp32)
            # FP32[1,G] FP32 sort keys placing invalid entries last.
            sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD_F32)
            # FP32[1,G] sorted keys and I32[1,G] ascending permutation indices.
            _, sort_order = ax.dsl.topk(sort_keys, k=global_k)
            picks = ax.dsl.create_tensor((1, top_k), ax.int32)
            if global_k < top_k:
                # I32[1,K] -1 padding initialized before writing the G sorted winners.
                ax.dsl.expand(NEG_ONE_I32, shape=(1, top_k), r=picks)
            # I32[1,G] ascending logical key IDs with -1 padding last.
            ax.dsl.index_select(padded_ids.reshape(-1), sort_order, dim=0, r=picks[:, :global_k])
            # I32[Mm,K] sorted logical IDs scattered into local merge buffer.
            ax.dsl.select_scatter(picks, r_idx, dim=0, r=p_acc)
            if paged:
                # I32[1,K] negative-ID indicator for padded Top-K lanes.
                pick_clip = ax.dsl.clip(picks, min=-1, max=0)
                # U8[1,K] valid selection mask.
                keep_sel = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
                # I32[1,K] address-safe logical IDs.
                safe_sel = ax.dsl.mul(picks, keep_sel, output_dtype=ax.int32)
                # I32[1] per-request flat slot-table base offset for row_idx.
                req_base = ax.dsl.index_select(MERGE_SLOT_BASE, r_idx, dim=0)
                # I32[1,K] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe_sel, req_base)
                # I32[1,K] mapped physical KV slots gathered from slots_src.
                physical_sel = ax.dsl.index_select(slots_src, safe_flat.reshape(-1), dim=0).reshape(1, top_k)
                # I32[1,K] physical slots with -1 padding.
                out_sel = ax.dsl.where(keep_sel, physical_sel, NEG_ONE_I32)
                # I32[Mm,K] physical slots scattered into local packet buffer.
                ax.dsl.select_scatter(out_sel, r_idx, dim=0, r=pkt_acc)
            else:
                # I32[Mm,K] logical IDs scattered into local packet buffer.
                ax.dsl.select_scatter(picks, r_idx, dim=0, r=pkt_acc)
            return p_acc, pkt_acc

        if m < 4:
            picks_buf, pkt_buf = merge_row(ZERO_I32, picks_buf, pkt_buf)
        else:
            r_iter = ax.dsl.create_tensor((1,), ax.int32)
            # (I32[Mm,K], I32[Mm,K]) merged selections across owned rows.
            picks_buf, pkt_buf = ax.dsl.range(r_iter, ZERO_I32, MERGE_LIMIT, ONE_I32, merge_row, picks_buf, pkt_buf)
        if selected is not None:
            sel_m_rows = (
                slice(rank * m + merge_start, rank * m + merge_stop) if selected.shape[0] == 4 * m else merge_rows
            )
            # I32[Mm,K] selected logical IDs stored to DDR in one burst.
            ax.dsl.store(picks_buf, r=selected[sel_m_rows])
        # I32[Mm,K] packet selections stored into attn_send packet in one burst.
        ax.dsl.store(pkt_buf, r=packet_selected[merge_rows])

    if owns_swa:
        kv = rmsnorm(k[owned], nkv_ocm, INV_KV_WIDTH, RMS_EPSILON)
        rope(kv, cosine[owned], sine[owned], r=kv)
        # E4M3[Mo,V] SWA payload and U8[Mo,V/32] E8M0 scales.
        sw_pay, sw_sc = ax.dsl.quantize(kv, format=ax.mxfp8_e4m3)
        # E4M3[Mo,V] SWA payload stored into attn_send packet.
        ax.dsl.store(sw_pay, r=sw[owned])
        # U8[Mo,V/32] SWA scales stored into attn_send packet.
        ax.dsl.store(sw_sc, r=ss[owned])

    return q_latent, packet_selected, next_pre, post, comb, sw, ss, residual_out


@ax.builder(run_mode=ax.RunMode.CRUN)
def csa_reindex_core_tp_verify(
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
    cache_i32,
    attn_partial,
    rank,
    swa_start_addr,
    swa_scale_start_addr,
    main_start_addr,
    main_scale_start_addr,
    req_rows=None,
):
    """Run TP4 16-head / 2-group CSA-1 Reindex attention using AllGather #1 selections and paged SWA KV."""
    rows, hidden = attn_partial.shape
    m = rows // 4
    if req_rows is None:
        if slots is not None and len(slots.shape) == 2 and rows % slots.shape[0] == 0:
            req_rows = rows // slots.shape[0]
        elif rows in (4, 8):
            req_rows = rows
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
    selection_out = selected_slots if paged_sel else selected
    top_k = selection_out.shape[-1]
    key_count = kv_rows + top_k
    accumulate_key_bias = key_count % 16 == 0
    score_width = key_count + 1
    normalization_width = (score_width + 15) // 16 * 16
    score_stride = (score_width + 31) // 32 * 32
    packet_row = slice(core, core + 1)
    seg = slice(core * m, (core + 1) * m)
    h = slice(core * 32, min((core + 1) * 32, 127))

    batch = slots.shape[0] if (not paged_sel and len(slots.shape) == 2) else 1
    m_req = m // batch
    slot_cap = slots.shape[-1] if not paged_sel else 0
    total_slots = batch * slot_cap
    slots_1d = slots.reshape(total_slots) if (not paged_sel and batch > 1) else slots
    shocm_slots = (not paged_sel) and total_slots <= 131072 and rows <= 32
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

        off_rev = 48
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
        q_byte_start = (sw_width + ss_width + 1) // 2 * 2
        q_bf16_start = q_byte_start // 2
        q_bf16_stop = q_bf16_start + m * q_dim
        sel_byte_start = (q_byte_start + 2 * m * q_dim + 3) // 4 * 4
        sel_i32_start = sel_byte_start // 4
        sel_i32_stop = sel_i32_start + m * top_k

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

        # Load attention metadata, peer SWA packet, and peer selections during WqB CONV.
        sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
        sh_sel = ax.dsl.create_tensor((rows, top_k), selection_out.dtype, ax.MemoryType.SHARED_OCM)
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
        # I32[M,K] peer selected slots or logical IDs unpacked directly into SHARED_OCM during WqB CONV.
        ax.dsl.load(cache_i32[packet_row, sel_i32_start:sel_i32_stop].reshape(m, top_k), r=sh_sel[seg])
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
                    # I32[T] host-bounded visible key lengths loaded once by Core 0.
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
                    # I32[1] causal visible key count.
                    length = ax.dsl.add(sh_positions[g_row], ONE_I32)
                    if valid_lengths is not None:
                        # I32[1] host-bounded visible key length.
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

        # Double-buffered 3-stage pipeline + once-per-request transposed SWA keys (~3.7 MB LOCAL_OCM).
        m_pay_bufs = [ax.dsl.create_tensor((top_k, main.shape[1]), main.dtype) for _ in range(2)]
        m_sc_bufs = [ax.dsl.create_tensor((top_k, dim // 16), main_scale.dtype) for _ in range(2)]
        m_keys_bufs = [ax.dsl.create_tensor((top_k, dim), ax.bf16) for _ in range(2)]
        num_bufs = [ax.dsl.create_tensor((heads_r, dim), ax.bf16) for _ in range(2)]
        win_pay = ax.dsl.create_tensor((req_win_total, dim), swa.dtype)
        win_sc = ax.dsl.create_tensor((req_win_total, dim // 32), swa_scale.dtype)
        win_keys = ax.dsl.create_tensor((req_win_total, dim), ax.bf16)
        win_keys_t = ax.dsl.create_tensor((dim, req_win_total), ax.bf16)
        q_req = ax.dsl.create_tensor((len(t_list), heads_r, dim), ax.bf16)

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
                scores_t = ax.dsl.create_tensor((heads_r, req_score_stride), ax.bf16)
                # BF16[Hr,Wtot] masked SWA QK logits staged into per-token scores buffer.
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
        # I32[M,K] gathered selection table persisted to DDR.
        ax.dsl.store(sh_sel[seg], r=selection_out[seg])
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
    rev_h_np = np.arange(126 - h.start, 126 - h.stop, -1, dtype=np.int32)
    off_w = 40
    off_rev_h = off_w + ((kv_rows + 7) // 8) * 8
    off_rev_w = off_rev_h + (((len(rev_h_np) + 7) // 8) * 8 if single_req_shared else 0)
    off_e = off_rev_w + (((kv_rows + 7) // 8) * 8 if single_req_shared else 0)
    off_req_slot = off_e + (((top_k + 7) // 8) * 8 if extra_topk_lengths is not None else 0)
    c_i32_len = off_req_slot + (((m + 7) // 8) * 8 if (not paged_sel and batch > 1) else 0) + 16
    c_i32_np = np.zeros(c_i32_len, dtype=np.int32)
    c_i32_np[0] = 0
    c_i32_np[8] = 1
    c_i32_np[16] = np.array([dim**-0.5], dtype=np.float32).view(np.int32)[0]
    c_i32_np[24:26] = ROPE_FORWARD_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[32:34] = ROPE_INVERSE_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[off_w : off_w + kv_rows] = np.arange(kv_rows, dtype=np.int32)
    if single_req_shared:
        c_i32_np[off_rev_h : off_rev_h + len(rev_h_np)] = rev_h_np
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
    if single_req_shared:
        ZERO_BF16 = CONST_BF16[0:1].view(ax.bf16)
        REV_HIST_SLICE = CONST_I32[off_rev_h : off_rev_h + len(rev_h_np)]
        REV_WIN_ORDER = CONST_I32[off_rev_w : off_rev_w + kv_rows]
    if not paged_sel and batch > 1:
        REQ_SLOT_BASE = CONST_I32[off_req_slot : off_req_slot + m]
    MASKED_LOGIT = CONST_BF16[16:17].view(ax.bf16)
    WINDOW_OFFSETS = CONST_I32[off_w : off_w + kv_rows]
    if extra_topk_lengths is not None:
        EXTRA_OFFSETS = CONST_I32[off_e : off_e + top_k]

    sw_width = m * dim
    ss_width = m * (dim // 32)
    q_byte_start = (sw_width + ss_width + 1) // 2 * 2
    q_bf16_start = q_byte_start // 2
    q_bf16_stop = q_bf16_start + m * q_dim
    sel_byte_start = (q_byte_start + 2 * m * q_dim + 3) // 4 * 4
    sel_i32_start = sel_byte_start // 4
    sel_i32_stop = sel_i32_start + m * top_k

    q_shared = ax.dsl.create_tensor((rows, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    # BF16[M,Q] peer normalized query latents loaded into SHARED_OCM first so WqB starts without delay.
    ax.dsl.load(cache_bf16[packet_row, q_bf16_start:q_bf16_stop].reshape(m, q_dim), r=q_shared[seg])
    sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
    sh_cos = ax.dsl.create_tensor((rows, 1, cos.shape[-1], 1), cos.dtype, ax.MemoryType.SHARED_OCM)
    sh_sin = ax.dsl.create_tensor((rows, 1, sin.shape[-1], 1), sin.dtype, ax.MemoryType.SHARED_OCM)
    meta_pub = [sh_sinks, sh_cos, sh_sin]
    if core == 0:
        # BF16[Hr] rank attention sink logits loaded once by Core 0 into SHARED_OCM.
        load_sink_bf16(sink, r=sh_sinks)
    elif core == 1:
        # FP32[T,1,P,1] rotary cosines loaded once by Core 1 into SHARED_OCM.
        ax.dsl.load(cos.reshape(rows, 1, -1, 1), r=sh_cos)
    elif core == 2:
        # FP32[T,1,P,1] rotary sines loaded once by Core 2 into SHARED_OCM.
        ax.dsl.load(sin.reshape(rows, 1, -1, 1), r=sh_sin)
    if not paged_sel and valid_lengths is not None:
        sh_valid_lens = ax.dsl.create_tensor((rows,), valid_lengths.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub.append(sh_valid_lens)
        if core == 0:
            # I32[T] host-bounded visible compressed lengths loaded once by Core 0.
            ax.dsl.load(valid_lengths, r=sh_valid_lens)
    if extra_topk_lengths is not None:
        sh_extra_lens = ax.dsl.create_tensor((rows,), extra_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub.append(sh_extra_lens)
        if core == 3:
            # I32[T] active Top-K prefix lengths loaded once by Core 3.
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
    # I32[M,K] peer selected slots or logical IDs preloaded ahead of barrier.
    own_sel = ax.dsl.load(cache_i32[packet_row, sel_i32_start:sel_i32_stop]).reshape(m, top_k)
    # I32[M,K] gathered selection table persisted to DDR.
    ax.dsl.store(own_sel, r=selection_out[seg])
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

        def run_query_reindex(j_idx, ctx_acc):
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
        # BF16[M,Hr,D] CSA Reindex contexts computed across all M owned queries.
        (own_ctx,) = ax.dsl.range(j_iter, ZERO_I32, M_LIMIT, ONE_I32, run_query_reindex, own_ctx)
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
        if single_req_shared:
            sw_keys = window[g_idx : g_idx + kv_rows]
            # BF16[128,D] masked SWA keys in LOCAL_OCM.
            ax.dsl.where(sw_mask.reshape(-1, 1), sw_keys, ZERO_BF16, r=swa_dest)
        else:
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
        # I32[M] destination SWA physical slots loaded after shared-window attention finishes.
        dest_swa = ax.dsl.load(swa_out_cache_loc[seg])
        # E4M3[SW,D] updated SWA payload cache overlapped with WoA CONV.
        ax.dsl.select_scatter(sw, dest_swa, dim=0, r=swa)
        # U8[SW,D/32] updated SWA scale cache overlapped with WoA CONV.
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
