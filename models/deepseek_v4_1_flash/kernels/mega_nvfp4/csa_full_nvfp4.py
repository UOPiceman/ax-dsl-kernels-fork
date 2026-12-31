"""CSA-2 Full attention kernels for Prefill and speculative verification."""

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
    compress_pair,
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
def csa_full_prepare_prefill(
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
    cos,
    sin,
    ccos,
    csin,
    latent,
    iq,
    iw,
    next_pre,
    post,
    comb,
    sw,
    ss,
    mp,
    ms,
    kp,
    ks,
    raw,
    rank,
    parity,
    tail_row,
    last_raw=None,
):
    """Project SWA, paired main KV, index keys and index queries for 256 local Prefill rows."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    owned = slice(core * 64, (core + 1) * 64)
    logical = slice(rank * m + owned.start, rank * m + owned.stop)
    t = owned.stop - owned.start
    dim = wkv.shape[0]
    rope_pairs = cos.shape[-1]

    groups = (m - parity) // 2
    group_tile = (groups + 3) // 4
    group_begin = core * group_tile
    group_end = min(group_begin + group_tile, groups)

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
    INV_SOURCE_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wc.shape[0])
    INV_INDEX_KEY_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wk.shape[-2])

    x_halves = [ax.dsl.create_tensor((m // 2, hidden), ax.bf16, ax.MemoryType.SHARED_OCM) for _ in range(2)]
    streams = ax.dsl.create_tensor((t, 4, hidden), ax.bf16)
    q_shared = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    k_shared = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    q_normalized = ax.dsl.create_tensor((m, wqa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
    heads = wh.shape[0]
    weight = ax.dsl.create_tensor((m, heads), ax.bf16, ax.MemoryType.SHARED_OCM)
    width = wc.shape[0]
    val = ax.dsl.create_tensor((m, width), ax.bf16, ax.MemoryType.SHARED_OCM)
    gate = ax.dsl.create_tensor((m, width), ax.bf16, ax.MemoryType.SHARED_OCM)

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

    half_width = width // 2
    sub_core = core % 2
    cg_cols = slice(sub_core * half_width, width if sub_core == 1 else half_width)
    cg_out = val if core < 2 else gate
    cg_w_src = wc if core < 2 else wg
    cg_s_src = sc if core < 2 else sg
    for left in range(cg_cols.start, cg_cols.stop, 256):
        oc = slice(left, min(left + 256, cg_cols.stop))
        # MXFP4[OC,D] and E8M0[OC,D/32] compressor weight or gate panel.
        w_cg, s_cg = ax.dsl.load(cg_w_src[oc]), ax.dsl.load(cg_s_src[oc])
        for half, x_half in enumerate(x_halves):
            half_rows = slice(half * (m // 2), (half + 1) * (m // 2))
            cg_local = linear(x_half, w_cg, s_cg, k_tile=512, output_dtype=ax.bf16)
            # BF16[128,OC] completed compressor panel moved once to SHARED_OCM after local K accumulation.
            ax.dsl.move(cg_local, r=cg_out[half_rows, oc])
    publish(val, gate, wait_for=())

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

    publish(wait_for=(val, gate))
    group_rows = slice(group_begin, group_end)
    pair_count = group_end - group_begin
    first_row = 2 * group_begin + parity
    pair_rows = slice(first_row, 2 * group_end + parity)
    pair_vals = val[pair_rows].reshape(pair_count, 2 * width)
    pair_gates = gate[pair_rows].reshape(pair_count, 2 * width)
    combined = compress_pair(pair_vals[:, :width], pair_gates[:, :width], pair_vals[:, width:], pair_gates[:, width:])
    position = (rank * m + first_row + 1) // 2

    compressed = rmsnorm(combined, nc, INV_SOURCE_WIDTH, RMS_EPSILON)
    key = linear(compressed, wk, sk, output_dtype=ax.bf16)
    key = rmsnorm(key, nk, INV_INDEX_KEY_WIDTH, RMS_EPSILON)

    angles = slice(position, position + pair_count)
    # FP32[G,1,P,1] compressed rotary cosines.
    co = ax.dsl.load(ccos[angles]).reshape(pair_count, 1, rope_pairs, 1)
    # FP32[G,1,P,1] compressed rotary sines.
    raw_csin = ax.dsl.load(csin[angles]).reshape(pair_count, 1, rope_pairs, 1)
    # FP32[G,1,P,2] signed compressed rotary sines.
    sn = ax.dsl.mul(raw_csin, ROPE_SIGNS)
    rope(key, co, sn, swap_indices=ROPE_SWAP, r=key)
    rope(compressed, co, sn, swap_indices=ROPE_SWAP, r=compressed)
    # U8[G,I/2] MXFP4 index key payload and U8[G,I/32] E8M0 scales.
    packed_index, index_step = ax.dsl.quantize(key, format=ax.mxfp4)
    # U8[G,D/2] NVFP4 main key payload and E4M3[G,D/16] scales.
    packed_main, main_step = ax.dsl.quantize(compressed, format=ax.nvfp4)
    # U8[G,I/2] packed index keys stored to packet.
    ax.dsl.store(packed_index, r=kp[group_rows])
    # U8[G,I/32] index key scales stored to packet.
    ax.dsl.store(index_step, r=ks[group_rows])
    # U8[G,D/2] packed main keys stored to packet.
    ax.dsl.store(packed_main, r=mp[group_rows])
    # E4M3[G,D/16] main key scales stored to packet.
    ax.dsl.store(main_step, r=ms[group_rows])
    for local_rows, global_rows, _ in batch_rows:
        # BF16[32,4,D] updated residual streams stored after all weight loads.
        ax.dsl.store(streams[local_rows], r=residual_out[global_rows])

    if core == 0:
        # I32[1] index of the final live row on this rank.
        tail_idx = ax.dsl.load(tail_row)
        # BF16[1,C] final live compressor value.
        tail_val = ax.dsl.index_select(val, tail_idx, dim=0)
        # BF16[1,C] final live compressor gate.
        tail_gate = ax.dsl.index_select(gate, tail_idx, dim=0)
        # FP32[1,C] boundary carry value.
        tail_val_f32 = ax.dsl.cast(tail_val, dtype=ax.fp32)
        # FP32[1,C] boundary carry gate.
        tail_gate_f32 = ax.dsl.cast(tail_gate, dtype=ax.fp32)
        # FP32[1,C] boundary carry value stored to packet.
        ax.dsl.store(tail_val_f32, r=last_raw[:, :1].reshape(1, width))
        # FP32[1,C] boundary carry gate stored to packet.
        ax.dsl.store(tail_gate_f32, r=last_raw[:, 1:].reshape(1, width))
        if parity:
            for slot, row in enumerate((0, m - 1)):
                # FP32[1,1,C] cross-chip boundary value.
                boundary_val = ax.dsl.cast(val[row : row + 1], dtype=ax.fp32).reshape(1, 1, width)
                # FP32[1,1,C] cross-chip boundary gate.
                boundary_gate = ax.dsl.cast(gate[row : row + 1], dtype=ax.fp32).reshape(1, 1, width)
                # FP32[1,1,C] boundary value stored to packet.
                ax.dsl.store(boundary_val, r=raw[slot : slot + 1, :1])
                # FP32[1,1,C] boundary gate stored to packet.
                ax.dsl.store(boundary_gate, r=raw[slot : slot + 1, 1:])

    return latent, iq, iw, next_pre, post, comb, sw, ss, mp, ms, kp, ks, raw, residual_out, last_raw


@ax.builder(run_mode=ax.RunMode.CRUN)
def csa_full_finish_prefill(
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
    ccos,
    csin,
    carry,
    nc,
    wk,
    sk,
    nk,
    swa,
    swa_scale,
    main,
    main_scale,
    index,
    index_scale,
    selected,
    cache_u8,
    cache_fp8,
    cache_fp32,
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
    parity,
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
    compressed_write_slots=None,
    compressed_write_valid=None,
    tail_peer=None,
):
    """Commit compressed pairs, score the full index and attend to the selected keys using paged SWA KV."""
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
    tile = min(4096, capacity)
    scan_width = (tile + 3) // 4 * 4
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
    index_dim = wk.shape[0]
    packet_pairs = (rank_rows - parity) // 2
    raw_rows = rank_rows - 2 * packet_pairs
    main_payload = slice(swa_exponents.stop, swa_exponents.stop + packet_pairs * (head_dim // 2))
    main_exponents = slice(main_payload.stop, main_payload.stop + packet_pairs * (head_dim // 16))
    index_payload = slice(main_exponents.stop, main_exponents.stop + packet_pairs * (index_dim // 2))
    index_exponents = slice(index_payload.stop, index_payload.stop + packet_pairs * (index_dim // 32))
    raw_start = (index_exponents.stop + 3) // 4
    raw_span = slice(raw_start, raw_start + 2 * raw_rows * head_dim)
    last_raw = slice(raw_span.stop, raw_span.stop + 2 * head_dim)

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
    dynld_slots = capacity % slot_shard_width == 0 and scan_width % slot_shard_width == 0
    if dynld_slots:
        SHARD_WIDTH_F32 = ax.dsl.full((1,), ax.fp32, fill_value=slot_shard_width)
        LAST_SLOT_CHUNK = ax.dsl.full((1,), ax.int32, fill_value=capacity // slot_shard_width - 1)
    if parity:
        INV_KV_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / head_dim)
        INV_INDEX_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / index_dim)

    # E4M3[1,D] SWA payload cache tensor descriptor.
    swa_desc = make_kv_descriptor(
        swa, shape=swa.shape, strides=(head_dim, 1), block_shape=(1, head_dim), start_addr=swa_start_addr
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
        main, shape=main.shape, strides=(main.shape[1], 1), block_shape=(1, main.shape[1]), start_addr=main_start_addr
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
    # I32[M] destination SWA physical slots for this peer packet.
    swa_dest = ax.dsl.load(swa_write_slots[packet_rows])
    # E4M3[slots,D] updated SWA cache.
    ax.dsl.select_scatter(packet_kv, swa_dest, dim=0, r=swa)
    # U8[slots,D/32] updated SWA scales.
    ax.dsl.select_scatter(packet_scale, swa_dest, dim=0, r=swa_scale)

    ends = slice(packet_rows.start + parity + 1, packet_rows.stop, 2)
    # I32[C] destination compressed KV slots.
    comp_dest = ax.dsl.load(compressed_write_slots[ends])
    # U8[C,1] write-validity mask for compressed records.
    live_write = ax.dsl.load(compressed_write_valid[ends]).reshape(-1, 1)
    mp_rows = cache_u8[packet_row, main_payload].reshape(packet_pairs, head_dim // 2)
    ms_rows = cache_fp8[packet_row, main_exponents].reshape(packet_pairs, head_dim // 16)
    kp_rows = cache_u8[packet_row, index_payload].reshape(packet_pairs, index_dim // 2)
    ks_rows = cache_u8[packet_row, index_exponents].reshape(packet_pairs, index_dim // 32)
    # U8[C,D/2] masked NVFP4 main key payload.
    main_bytes = ax.dsl.where(live_write, ax.dsl.load(mp_rows.view(ax.uint8)), ZERO_U8)
    # U8[pool_rows,D/2] updated main key cache.
    ax.dsl.select_scatter(main_bytes, comp_dest, dim=0, r=main.view(ax.uint8))
    # U8[C,D/16] masked E4M3 main scale bytes.
    main_scales = ax.dsl.where(live_write, ax.dsl.load(ms_rows.view(ax.uint8)), ZERO_U8)
    # U8[pool_rows,D/16] updated main key scales.
    ax.dsl.select_scatter(main_scales, comp_dest, dim=0, r=main_scale.view(ax.uint8))
    # U8[C,I/2] masked MXFP4 index key payload.
    index_bytes = ax.dsl.where(live_write, ax.dsl.load(kp_rows.view(ax.uint8)), ZERO_U8)
    # U8[pool_rows,I/2] updated index key cache.
    ax.dsl.select_scatter(index_bytes, comp_dest, dim=0, r=index.view(ax.uint8))
    # U8[C,I/32] masked E8M0 index scale bytes.
    index_scales = ax.dsl.where(live_write, ax.dsl.load(ks_rows.view(ax.uint8)), ZERO_U8)
    # U8[pool_rows,I/32] updated index key scales.
    ax.dsl.select_scatter(index_scales, comp_dest, dim=0, r=index_scale.view(ax.uint8))
    if parity:
        packet_raw = cache_fp32[packet_row, raw_span].reshape(raw_rows, 2, head_dim)
        paired_raw = ax.dsl.create_tensor((2, 2, head_dim), ax.fp32)
        # FP32[1,2,D] completing raw record from the current peer.
        ax.dsl.load(packet_raw[:1], r=paired_raw[1:])
        previous = (
            carry.reshape(1, 2, head_dim)
            if core == 0
            else cache_fp32[core - 1 : core, raw_span.stop - 2 * head_dim : raw_span.stop].reshape(1, 2, head_dim)
        )
        # FP32[1,2,D] carry or preceding peer raw record.
        ax.dsl.load(previous, r=paired_raw[:1])
        paired = compress_pair(
            paired_raw[:1, :1].reshape(1, head_dim),
            paired_raw[:1, 1:].reshape(1, head_dim),
            paired_raw[1:, :1].reshape(1, head_dim),
            paired_raw[1:, 1:].reshape(1, head_dim),
        )
        compressed = rmsnorm(paired, nc, INV_KV_WIDTH, EPSILON)
        key = linear(compressed, wk, sk, output_dtype=ax.bf16)
        key = rmsnorm(key, nk, INV_INDEX_WIDTH, EPSILON)
        angles = slice(packet_rows.start // 2, packet_rows.start // 2 + 1)
        # FP32[1,1,P,1] boundary rotary cosines.
        co = ax.dsl.load(ccos[angles]).reshape(1, 1, rope_pairs, 1)
        # FP32[1,1,P,1] boundary rotary sines.
        sn_raw = ax.dsl.load(csin[angles]).reshape(1, 1, rope_pairs, 1)
        # FP32[1,1,P,2] signed boundary rotary sines.
        sn = ax.dsl.mul(sn_raw, ROPE_SIGNS)
        leading_row = slice(packet_rows.start, packet_rows.start + 1)
        # I32[1] destination slot for the straddling pair.
        lead_dest = ax.dsl.load(compressed_write_slots[leading_row])
        # U8[1,1] write-validity flag for the straddling pair.
        lead_valid = ax.dsl.load(compressed_write_valid[leading_row]).reshape(-1, 1)
        rope(key, co, sn, r=key)
        rope(compressed, co, sn, r=compressed)
        # U8[1,I/2] MXFP4 boundary index key and U8[1,I/32] E8M0 scales.
        packed_index, index_step = ax.dsl.quantize(key, format=ax.mxfp4)
        # U8[1,D/2] NVFP4 boundary main key and E4M3[1,D/16] scales.
        packed_main, main_step = ax.dsl.quantize(compressed, format=ax.nvfp4)
        # U8[1,D/2] masked boundary main key bytes.
        main_bytes = ax.dsl.where(lead_valid, packed_main.view(ax.uint8), ZERO_U8)
        # U8[pool_rows,D/2] updated main key cache.
        ax.dsl.select_scatter(main_bytes, lead_dest, dim=0, r=main.view(ax.uint8))
        # U8[1,D/16] masked boundary main scale bytes.
        main_scales = ax.dsl.where(lead_valid, main_step.view(ax.uint8), ZERO_U8)
        # U8[pool_rows,D/16] updated main key scales.
        ax.dsl.select_scatter(main_scales, lead_dest, dim=0, r=main_scale.view(ax.uint8))
        # U8[1,I/2] masked boundary index key bytes.
        index_bytes = ax.dsl.where(lead_valid, packed_index.view(ax.uint8), ZERO_U8)
        # U8[pool_rows,I/2] updated index key cache.
        ax.dsl.select_scatter(index_bytes, lead_dest, dim=0, r=index.view(ax.uint8))
        # U8[1,I/32] masked boundary index scale bytes.
        index_scales = ax.dsl.where(lead_valid, index_step.view(ax.uint8), ZERO_U8)
        # U8[pool_rows,I/32] updated index key scales.
        ax.dsl.select_scatter(index_scales, lead_dest, dim=0, r=index_scale.view(ax.uint8))
    publish(main, main_scale, index, index_scale)
    if core == 0:
        # FP32[2,D] boundary carry state from the last live peer loaded via single-slice dynamic_ld.
        tail = ax.dsl.dynamic_ld(cache_fp32[:, last_raw], tail_peer, dim=(0,), output_shape=(1, 2 * head_dim)).reshape(
            2, head_dim
        )
        # FP32[2,D] updated carry stored to DDR.
        ax.dsl.store(tail, r=carry)

    # I32[T] absolute token positions for this core's queries.
    query_positions = ax.dsl.load(positions[query_rows])
    # I32[T] uncompressed causal token counts.
    live = ax.dsl.add(query_positions, ONE_I32)
    # I32[T] causal compressed pair counts.
    live = ax.dsl.div(live, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
    if valid_lengths is not None:
        # I32[T] host-bounded causal lengths.
        live = ax.dsl.minimum(live, ax.dsl.load(valid_lengths[query_rows]))
    # I32[T] causal lengths bounded by the slot table capacity.
    live = ax.dsl.minimum(live, SLOT_CAPACITY)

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

    core_limits = ax.dsl.create_tensor((4,), ax.int32, ax.MemoryType.SHARED_OCM)
    # I32[1] maximum visible length on this core.
    ax.dsl.max(live, dim=0, keepdim=True, r=core_limits[core_sl])
    publish(core_limits, q_latent_4d, query_cos_4d, query_sin_4d)
    # I32[1] rank-wide maximum visible length.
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

    m_step = min(128, chunk_rows)

    if dynld_slots:
        # I32[1] fallback physical slot for out-of-range scan lanes.
        slot0 = ax.dsl.load(slots[:1])

    def scan_history_tile(block_start, scores, ids):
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
        # MXFP4[S/4,I] gathered index keys via vector tensor descriptor into SHARED_OCM.
        index_desc.load((physical, 0), r=shared_keys[scan_shard])
        # E8M0[S/4,I/32] gathered index scales via vector tensor descriptor into SHARED_OCM.
        index_scale_desc.load((physical, 0), r=shared_steps[scan_shard])
        # U8[T,S] causal distances saturated to zero outside the prefix.
        distance = ax.dsl.sub(live.reshape(core_rows, 1), logical, output_dtype=ax.uint8)
        # U8[T,S] binary causal mask.
        predicate = ax.dsl.minimum(distance, ONE_U8)
        # U8[T,S] invalid-key indicators.
        invalid = ax.dsl.sub(ONE_U8, predicate, output_dtype=ax.uint8)
        # S16[T,S] BF16 bit patterns for 0.0 and -inf.
        mask_bits = ax.dsl.mul(invalid, NEG_INF_BITS, output_dtype=ax.int16)
        position_bias = mask_bits.view(ax.bf16)
        publish(shared_keys, shared_steps)

        for row in range(0, core_rows, index_query_tile):
            rows = slice(row, row + index_query_tile)
            batch_query = index_queries[rows].reshape(index_query_tile * index_heads, index_width)
            batch_weights = index_weights[rows].reshape(index_query_tile, index_heads, 1)
            merge_scores = ax.dsl.create_tensor((index_query_tile, merge_stride), ax.fp32)
            tile_scores = merge_scores[:, top_k:candidate_width]
            # FP32[B,K] carried winners from preceding scan tiles.
            ax.dsl.move(scores[rows], r=merge_scores[:, :top_k])
            for key_start in range(0, scan_width, index_panel):
                panel = slice(key_start, min(key_start + index_panel, scan_width))
                panel_width = panel.stop - panel.start
                dot = linear(batch_query, shared_keys[panel], shared_steps[panel], output_dtype=ax.fp32)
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
            # I32[B,K] logical IDs from the current scan tile.
            current = ax.dsl.add(block_start, offset)
            # I32[B,K] merged logical IDs.
            ax.dsl.where(from_tile, current, previous, r=id_out)

        ax.parallel.sync_all()
        return scores, ids

    scan_index = ax.dsl.create_tensor((1,), ax.int32)
    # FP32[T,K] winning scores and I32[T,K] logical IDs across history tiles.
    best_scores, best_ids = ax.dsl.range(
        scan_index, ZERO_I32, latest, SCAN_WIDTH_I32, scan_history_tile, best_scores, best_ids
    )

    half0_group_shards = [
        ax.dsl.create_tensor((chunk_rows, heads_per_group, head_dim), ax.bf16) for _ in range(num_local_groups)
    ]
    if local_head_count:
        q_latent_h0 = ax.dsl.create_tensor((chunk_rows, latent.shape[-1]), ax.bf16)
        q_cos_h0 = ax.dsl.create_tensor((chunk_rows, 1, rope_pairs, 1), ax.fp32)
        q_sin_h0 = ax.dsl.create_tensor((chunk_rows, 1, rope_pairs, 2), ax.fp32)
        # BF16[Mt,Q] local copy of half-0 query latents overlapped with Top-K sort on DAU.
        ax.dsl.move(q_latent[:chunk_rows], r=q_latent_h0)
        # FP32[Mt,1,P,1] local copy of half-0 rotary cosines.
        ax.dsl.move(query_cos[:chunk_rows], r=q_cos_h0)
        # FP32[Mt,1,P,2] local copy of half-0 forward rotary sines.
        ax.dsl.move(query_sin[:chunk_rows], r=q_sin_h0)
        first_oc = slice(q_heads.start * head_dim, (q_heads.start + 1) * head_dim)
        # MXFP4[D,Q] and E8M0[D,Q/32] initial single-head WqB weights for half 0.
        next_qb_w, next_qb_s = ax.dsl.load(wqb[first_oc]), ax.dsl.load(sqb[first_oc])
        for h_idx in range(local_head_count):
            w_qb, s_qb = next_qb_w, next_qb_s
            if h_idx + 1 < local_head_count:
                n_oc = slice((q_heads.start + h_idx + 1) * head_dim, (q_heads.start + h_idx + 2) * head_dim)
                # MXFP4[D,Q] and E8M0[D,Q/32] prefetched single-head WqB weights for half 0.
                next_qb_w, next_qb_s = ax.dsl.load(wqb[n_oc]), ax.dsl.load(sqb[n_oc])
            half_proj = linear(
                q_latent_h0,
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
                dst = half0_group_shards[g_idx][m_rows, g_off : g_off + 1]
                # BF16[Mt,1,D-2P] scaled non-rotary query channels for half 0.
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
                    q_cos_h0[m_rows],
                    q_sin_h0[m_rows],
                    r=dst[..., rotary_start:],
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

    for half in range(outer_halves):
        wave_rows = min(16 if half == 0 else 8, half_core_rows)
        half_rows = slice(half * chunk_rows, (half + 1) * chunk_rows)
        if half == 0:
            group_shards = half0_group_shards
        else:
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
        # U8[K,D/2] prefetched NVFP4 main payload for query 0 via vector tensor descriptor.
        pay0 = main_desc.load((ph0, 0))
        # E4M3[K,D/16] prefetched main scales for query 0 via vector tensor descriptor.
        sc0 = main_scale_desc.load((ph0, 0))

        ph1 = physical_slots[first_q + 1 : first_q + 2].reshape(top_k)
        # U8[K,D/2] prefetched NVFP4 main payload for query 1 via vector tensor descriptor.
        pay1 = main_desc.load((ph1, 0))
        # E4M3[K,D/16] prefetched main scales for query 1 via vector tensor descriptor.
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
                    # U8[K,D/2] 1-ahead gathered NVFP4 main payload for next query 0 via vector tensor descriptor.
                    n_pay0 = main_desc.load((n_ph0, 0))
                    # E4M3[K,D/16] 1-ahead gathered main scales for next query 0 via vector tensor descriptor.
                    n_sc0 = main_scale_desc.load((n_ph0, 0))

                num_pair = ax.dsl.create_tensor((2, heads, head_dim), ax.bf16)
                den_pair = ax.dsl.create_tensor((2, heads, 1), ax.fp32)
                for lane_idx, (sc_buf, q_idx, w_top) in enumerate(((s0, q0, tk0), (s1, q1, tk1))):
                    if lane_idx == 1 and has_next_pair:
                        nq1 = q1 + 2
                        n_ph1 = physical_slots[nq1 : nq1 + 1].reshape(top_k)
                        # U8[K,D/2] 1-ahead gathered NVFP4 main payload for next query 1 via vector tensor descriptor.
                        n_pay1 = main_desc.load((n_ph1, 0))
                        # E4M3[K,D/16] 1-ahead gathered main scales for next query 1 via vector tensor descriptor.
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
    # FP32[T,4] MoE pre-mHC coefficients stored to DDR.
    ax.dsl.store(pre, r=next_pre[owned])
    scores_shared = ax.dsl.create_tensor((rank_rows, 4 * experts), ax.fp32, ax.MemoryType.SHARED_OCM)
    sqrt_softplus(logits, r=scores_shared[:, core * experts : (core + 1) * experts])
    publish(scores_shared)
    unbiased = scores_shared[owned]
    # FP32[T,E] biased scores for Top-6 selection.
    biased = ax.dsl.add(unbiased, bias_ocm)
    # FP32[T,6] top biased scores and I32[T,6] selected expert IDs.
    _, ids = ax.dsl.topk(biased, k=EXPERTS_PER_TOKEN)
    # FP32[T,6] gathered unbiased weights for the selected experts.
    weights = ax.dsl.gather(unbiased, ids, dim=1)
    weights = normalize_sum(weights, EPSILON, dim=1)
    # FP32[T,6] scaled route weights summing to 1.5.
    weights = ax.dsl.mul(weights, ROUTE_SCALE)
    # I32[T,6] expert IDs with invalid tokens masked to -1.
    ax.dsl.where(valid_ocm, ids, NEG_ONE_I32, r=ids)
    # BF16[T,D] normalized MoE input stored to DDR.
    ax.dsl.store(x_shared[owned], r=x_out[owned])
    # I32[T,6] selected expert IDs stored to DDR.
    ax.dsl.store(ids, r=ids_out[owned])
    # FP32[T,6] selected route weights stored to DDR.
    ax.dsl.store(weights, r=probs_out[owned])

    # FP32[T,4] MoE post-mHC coefficients stored to DDR.
    ax.dsl.store(coef, r=post[owned])
    # FP32[T,4,4] MoE balanced Sinkhorn matrix stored to DDR.
    ax.dsl.store(balanced, r=comb[owned])
    return residual_out, x_out, ids_out, probs_out, next_pre, post, comb


@ax.builder(run_mode=ax.RunMode.CRUN)
def csa_full_prepare_tp_verify(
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
    wc,
    sc,
    wg,
    sg,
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
    valid_lengths,
    q_latent,
    iq_p,
    iq_s,
    iw_out,
    hist_scores,
    hist_ids,
    next_pre,
    post,
    comb,
    sw,
    ss,
    raw,
    rank,
    index_start_addr,
    index_scale_start_addr,
):
    """Prepare owner tokens, scan committed prefix history, and pack attn_send for CSA-2 Full Verify."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    if m == 1:
        owns_rows = core == 0
        owns_swa = core == 2
        owns_mhc = core == 2
        mhc_rows = slice(0, 1)
    elif m == 2:
        owns_rows = core == 0
        owns_swa = core == 2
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
    comp_width = wc.shape[0]
    comp_shard = comp_width // 4
    comp_cols = slice(core * comp_shard, (core + 1) * comp_shard)
    index_heads = wh.shape[0]
    heads_per_core = index_heads // 4
    head_rows = slice(core * heads_per_core, (core + 1) * heads_per_core)
    index_width = wi.shape[-2] // 4
    index_cols = slice(core * index_width, (core + 1) * index_width)
    index_dim = wi.shape[-2] // index_heads

    top_k = hist_scores.shape[-1]
    batch = slots.shape[0] if len(slots.shape) == 2 else 1
    m_req = m // batch
    capacity = slots.shape[-1]
    total_slots = batch * capacity
    slots_1d = slots.reshape(total_slots) if batch > 1 else slots
    req_shard_mb = batch >= 4 and batch % 4 == 0
    shard_width = min(4096, capacity) if req_shard_mb else (capacity + 3) // 4
    scan_width = min(4096, shard_width)
    dynld_slots = (batch == 1) and capacity > 4096 and capacity % 8 == 0 and scan_width >= 8 and scan_width % 8 == 0
    shocm_slots = (not dynld_slots) and total_slots <= 65536
    local_k = min(top_k, capacity) if req_shard_mb else min(top_k, shard_width)
    if req_shard_mb:
        owns_top_merge = True
    elif batch > 1:
        merge_start = core * m // 4
        merge_stop = (core + 1) * m // 4
        owns_top_merge = merge_stop > merge_start
        merge_rows = slice(merge_start, merge_stop)
        merge_len = merge_stop - merge_start
    else:
        owns_top_merge = (core == 1) if m == 1 else (1 <= core < 1 + m)

    RMS_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    ZERO_F32 = ax.dsl.zeros((1,), ax.fp32)
    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    ONE_I32 = ax.dsl.ones((1,), ax.int32)
    NEG_ONE_I32 = ax.dsl.full((1,), ax.int32, fill_value=-1)
    if owns_top_merge:
        INDEX_MASK_BITS = ax.dsl.from_numpy(np.array([-np.inf], dtype=np.float32).view(np.int32))
    ONE_U8 = ax.dsl.ones((1,), ax.uint8)
    TWO_F32 = ax.dsl.full((1,), ax.fp32, fill_value=2)
    FOUR_F32 = ax.dsl.full((1,), ax.fp32, fill_value=4)
    if dynld_slots:
        SEVEN_I32 = ax.dsl.full((1,), ax.int32, fill_value=7)
        EIGHT_I32 = ax.dsl.full((1,), ax.int32, fill_value=8)
        EIGHT_F32 = ax.dsl.full((1,), ax.fp32, fill_value=8)
        SLOT_BLK_COUNT = ax.dsl.full((1,), ax.int32, fill_value=capacity // 8)
        LAST_SLOT_BLK = ax.dsl.full((1,), ax.int32, fill_value=capacity // 8 - 1)
        SCAN_SLOT_BLKS = ax.dsl.full((1,), ax.int32, fill_value=scan_width // 8)
    if batch > 1 and not req_shard_mb:
        BATCH_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=batch)
        M_REQ_I32 = ax.dsl.full((1,), ax.int32, fill_value=m_req)
        if owns_top_merge:
            MERGE_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=merge_len)
            MERGE_BASE = ax.dsl.full((1,), ax.int32, fill_value=merge_start)
    elif req_shard_mb:
        REQ_SLOT_BASES = ax.dsl.from_numpy(np.arange(batch, dtype=np.int32) * capacity)
    ROPE_SIGNS = ax.dsl.from_numpy(ROPE_FORWARD_SIGNS)
    INDEX_HEAD_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=(index_heads * index_dim) ** -0.5)
    INDEX_MASK = ax.dsl.full((1,), ax.fp32, fill_value=-np.inf)
    SLOT_CAPACITY = ax.dsl.full((1,), ax.int32, fill_value=capacity)
    CORE_BOUNDS = ax.dsl.from_numpy(np.arange(core, core + 2, dtype=np.int32))
    SCAN_IDS = ax.dsl.from_numpy(np.arange(scan_width, dtype=np.int32))
    SCAN_WIDTH = ax.dsl.full((1,), ax.int32, fill_value=scan_width)
    if owns_rows:
        INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
        INV_QUERY_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / wqa.shape[0])
    if owns_mhc:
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
        # MXFP4[Q/8,D/2] first compact WqA half-shard streamed non-stop across barriers.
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
    # U8[M,H_idx/4,I/2] packed MXFP4 index query stored directly into attn_send packet.
    ax.dsl.store(iq_pay.view(ax.uint8), r=iq_p[:, head_rows])
    # U8[M,H_idx/4,I/32] index query E8M0 scales stored directly into attn_send packet.
    ax.dsl.store(iq_sc.view(ax.uint8), r=iq_s[:, head_rows])
    iq_shared = ax.dsl.create_tensor((m, index_heads, index_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    iw_shared = ax.dsl.create_tensor((m, index_heads), ax.fp32, ax.MemoryType.SHARED_OCM)
    # BF16[M,H_idx/4,I] rounded index queries in SHARED_OCM for local prefix scan.
    ax.dsl.dequantize(iq_pay, iq_sc, format=ax.mxfp4, r=iq_shared[:, head_rows])
    # FP32[M,H_idx/4] scaled index head weights in SHARED_OCM.
    scaled_iw = ax.dsl.mul(weight_acc, INDEX_HEAD_SCALE, output_dtype=ax.fp32, r=iw_shared[:, head_rows])
    # FP32[M,H_idx/4] index head weights stored directly into attn_send packet.
    ax.dsl.store(scaled_iw, r=iw_out[:, head_rows])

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
    compute_step = min(1024, scan_width)

    if batch == 1:
        # I32[1] first step position defining committed historical compressed prefix.
        first_pos = ax.dsl.load(positions[:1])
        # I32[1] committed historical compressed pair count before this step.
        hist_limit = ax.dsl.div(first_pos, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        # I32[1] historical pair count bounded by slot capacity.
        hist_limit = ax.dsl.minimum(hist_limit, SLOT_CAPACITY)
        # I32[M] owner query absolute positions.
        query_positions = ax.dsl.load(positions[logical_all])
        # I32[M] causal uncompressed token counts.
        live_each = ax.dsl.add(query_positions, ONE_I32)
        # I32[M] causal compressed pair counts.
        live_each = ax.dsl.div(live_each, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        if valid_lengths is not None:
            # I32[M] host-bounded visible compressed pair counts.
            live_each = ax.dsl.minimum(live_each, ax.dsl.load(valid_lengths[logical_all]))
        # I32[M] historical visible pair counts per owner query.
        hist_live_each = ax.dsl.minimum(live_each, hist_limit)
        if m == 1:
            max_hist = hist_live_each
        else:
            # I32[1] union historical visible pair count across owner queries.
            max_hist = ax.dsl.max(hist_live_each, dim=0, keepdim=True)
        if dynld_slots:
            # I32[1] rounded-up 8-slot block count covering max_hist.
            max_blks = ax.dsl.add(max_hist, SEVEN_I32)
            # I32[1] total 8-slot blocks covering max_hist.
            max_blks = ax.dsl.div(max_blks, EIGHT_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            # I32[2] shard block boundary numerators for this core.
            blk_bounds = ax.dsl.mul(max_blks, CORE_BOUNDS)
            # I32[2] disjoint 8-slot block bounds for this core.
            blk_bounds = ax.dsl.div(blk_bounds, FOUR_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            # I32[1] 8-aligned shard start key index.
            scan_start = ax.dsl.mul(blk_bounds[:1], EIGHT_I32)
            # I32[1] unclamped shard stop key index.
            raw_stop = ax.dsl.mul(blk_bounds[1:], EIGHT_I32)
            # I32[1] shard stop key index bounded by max_hist.
            scan_stop = ax.dsl.minimum(raw_stop, max_hist)
            # I32[1] uniform per-core block span ensuring identical range trip counts.
            uniform_blks = ax.dsl.div(max_blks, FOUR_F32, high_precision=True, output_dtype=ax.int32, output_rounding=2)
            # I32[1] uniform per-core key span.
            uniform_span = ax.dsl.mul(uniform_blks, EIGHT_I32)
            # I32[1] uniform loop end bound.
            loop_stop = ax.dsl.add(scan_start, uniform_span)
            # I32[1] fallback physical slot for masked lanes.
            slot0 = ax.dsl.load(slots[:1])
        else:
            # I32[2] historical shard boundary numerators for this core.
            bounds = ax.dsl.mul(max_hist, CORE_BOUNDS)
            # I32[2] disjoint historical key bounds for this core.
            bounds = ax.dsl.div(bounds, FOUR_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            scan_start, scan_stop = bounds[:1], bounds[1:]
            # I32[1] uniform per-core loop span ensuring all 4 cores execute identical range trip counts.
            uniform_span = ax.dsl.div(max_hist, FOUR_F32, high_precision=True, output_dtype=ax.int32, output_rounding=2)
            # I32[1] uniform loop end bound while scan_stop masks out-of-shard lanes inside the body.
            loop_stop = ax.dsl.add(scan_start, uniform_span)
        publish(*pub_prep)

        query_mat = iq_shared.reshape(m * index_heads, index_dim)
        head_weights = iw_shared.reshape(m, index_heads, 1)
        shard = slice(core * local_k, (core + 1) * local_k)
        all_scores = ax.dsl.create_tensor((m, 4 * local_k), ax.fp32, ax.MemoryType.SHARED_OCM)
        all_ids = ax.dsl.create_tensor((m, 4 * local_k), ax.int32, ax.MemoryType.SHARED_OCM)

        def reduce_history_tile(first, *carried):
            # I32[S] logical key positions in this scan tile.
            ids = ax.dsl.add(SCAN_IDS, first)
            # U8[S] saturated distance to shard end.
            distance = ax.dsl.sub(scan_stop, ids, output_dtype=ax.uint8)
            # U8[S] binary in-shard key mask.
            keep = ax.dsl.minimum(distance, ONE_U8)
            if dynld_slots:
                # I32[1] starting 8-slot block index for this tile.
                first_blk = ax.dsl.div(first, EIGHT_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
                # I32[1] clamped starting 8-slot block index.
                first_blk = ax.dsl.minimum(first_blk, LAST_SLOT_BLK)
                # I32[1] remaining 8-slot blocks from first_blk.
                avail_blks = ax.dsl.sub(SLOT_BLK_COUNT, first_blk)
                # I32[1] contiguous 8-slot block count for dynamic_ld.
                copy_blks = ax.dsl.minimum(avail_blks, SCAN_SLOT_BLKS)
                # I32[S] contiguous physical slots loaded via 32B-aligned dynamic_ld.
                raw_phys = ax.dsl.dynamic_ld(
                    slots.reshape(-1, 8), first_blk, copy_blks, dim=(0,), output_shape=(scan_width // 8, 8)
                ).reshape(scan_width)
                # I32[S] address-safe physical index slots.
                physical = ax.dsl.where(keep, raw_phys, slot0)
            else:
                # I32[S] address-safe logical key IDs.
                safe = ax.dsl.mul(ids, keep, output_dtype=ax.int32)
                # I32[S] mapped physical index slots gathered on TENG when slots are in SHARED_OCM.
                physical = ax.dsl.index_select(slots_src, safe, dim=0)
            # MXFP4[S,I/2] gathered historical index keys via vector tensor descriptor.
            tile_keys = index_desc.load((physical, 0))
            # E8M0[S,I/32] gathered historical index scales via vector tensor descriptor.
            tile_scale = index_scale_desc.load((physical, 0))
            scores = ax.dsl.create_tensor((m, scan_width), ax.fp32)
            for p_start in range(0, scan_width, compute_step):
                p_sl = slice(p_start, min(p_start + compute_step, scan_width))
                p_w = p_sl.stop - p_sl.start
                dot_3d = linear(query_mat, tile_keys[p_sl], tile_scale[p_sl], output_dtype=ax.fp32).reshape(
                    m, index_heads, p_w
                )
                # FP32[M,H_idx,P] ReLU-activated per-head index scores in-place.
                ax.dsl.maximum(dot_3d, ZERO_F32, r=dot_3d)
                # FP32[M,H_idx,P] head-weighted ReLU index scores (SSA enables fmr_float fusion with sum).
                weighted_3d = ax.dsl.mul(dot_3d, head_weights)
                # FP32[M,P] summed index scores across heads.
                ax.dsl.sum(weighted_3d, dim=-2, output_dtype=ax.fp32, r=scores[:, p_sl])
            tile_ids = ids.reshape(1, -1)
            next_carried = []
            for q_idx in range(m):
                if m == 1:
                    q_keep = keep
                else:
                    # I32[1] query-specific historical shard end.
                    q_stop = ax.dsl.minimum(scan_stop, hist_live_each[q_idx : q_idx + 1])
                    # U8[S] saturated historical distance for query q_idx.
                    q_dist = ax.dsl.sub(q_stop, ids, output_dtype=ax.uint8)
                    # U8[S] binary historical mask for query q_idx.
                    q_keep = ax.dsl.minimum(q_dist, ONE_U8)
                # FP32[1,S] masked tile scores for query q_idx.
                q_scores = ax.dsl.where(q_keep.reshape(1, -1), scores[q_idx : q_idx + 1], INDEX_MASK)
                prev_s, prev_i = carried[2 * q_idx], carried[2 * q_idx + 1]
                # FP32[1,L+S] concatenated winners and tile scores.
                merged = ax.dsl.concat(prev_s, q_scores, dim=-1)
                # I32[1,L+S] concatenated winner IDs and tile IDs.
                merged_ids = ax.dsl.concat(prev_i, tile_ids, dim=-1)
                # FP32[1,L] updated shard Top-L scores in SHARED_OCM and I32[1,L] winner offsets.
                _, order = ax.dsl.topk(merged, k=local_k, r_values=prev_s)
                # I32[1,L] updated shard Top-L logical IDs in SHARED_OCM.
                ax.dsl.index_select(merged_ids.reshape(-1), order, dim=0, r=prev_i)
                next_carried.extend((prev_s, prev_i))
            return tuple(next_carried)

        init_state = []
        for q_idx in range(m):
            q_sl = slice(q_idx, q_idx + 1)
            # FP32[1,L] initial -inf shard Top-L scores in SHARED_OCM.
            ax.dsl.expand(INDEX_MASK, shape=(1, local_k), r=all_scores[q_sl, shard])
            # I32[1,L] initial -1 shard Top-L logical IDs in SHARED_OCM.
            ax.dsl.expand(NEG_ONE_I32, shape=(1, local_k), r=all_ids[q_sl, shard])
            init_state.extend((all_scores[q_sl, shard], all_ids[q_sl, shard]))
        scan_index = ax.dsl.create_tensor((1,), ax.int32)
        # (FP32[1,L], I32[1,L], ...) carried shard Top-L winners across dynamic historical scan tiles.
        ax.dsl.range(scan_index, scan_start, loop_stop, SCAN_WIDTH, reduce_history_tile, *init_state)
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
        # MXFP4[C/4,D/2] compressor value weight shard.
        w_val = ax.dsl.load(wc[comp_cols])
        # E8M0[C/4,D/32] compressor value scale shard.
        s_val = ax.dsl.load(sc[comp_cols])
        # MXFP4[C/4,D/2] compressor gate weight shard.
        w_gate = ax.dsl.load(wg[comp_cols])
        # E8M0[C/4,D/32] compressor gate scale shard.
        s_gate = ax.dsl.load(sg[comp_cols])
        k = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        val = ax.dsl.create_tensor((m, comp_width), ax.fp32, ax.MemoryType.SHARED_OCM)
        gate = ax.dsl.create_tensor((m, comp_width), ax.fp32, ax.MemoryType.SHARED_OCM)
        mhc_part = ax.dsl.create_tensor((4, m, 24), ax.bf16, ax.MemoryType.SHARED_OCM)
        square_part = ax.dsl.create_tensor((4, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
        linear(x, wkv_local, skv_local, k_tile=768, output_dtype=ax.bf16, r=k[:, kv_cols])
        linear(x, w_val, s_val, k_tile=768, output_dtype=ax.fp32, r=val[:, comp_cols])
        linear(x, w_gate, s_gate, k_tile=768, output_dtype=ax.fp32, r=gate[:, comp_cols])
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
        # I32[B,m_req] rank-0 step positions providing each request's first step position.
        pos_r0 = ax.dsl.load(positions[:m]).reshape(batch, m_req)
        if m_req == 1:
            first_pos_all = pos_r0.reshape(batch)
        else:
            # I32[B] contiguous first step position per request via min across m_req.
            first_pos_all = ax.dsl.min(pos_r0, dim=-1)
        # I32[B,m_req] owner query absolute positions grouped by request.
        pos_own_all = ax.dsl.load(positions[logical_all]).reshape(batch, m_req)
        if valid_lengths is not None:
            # I32[B,m_req] host-bounded visible compressed pair counts grouped by request.
            vlen_own_all = ax.dsl.load(valid_lengths[logical_all]).reshape(batch, m_req)
        pub_prep.extend((k, val, gate, mhc_part, square_part))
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
                TWO_F32,
            )
            # FP32[Mt,4] next pre-mHC coefficients stored to DDR concurrently with request-sharded scan.
            ax.dsl.store(pre, r=next_pre[mhc_rows])
            # FP32[Mt,4] attention post-mHC coefficients stored to DDR concurrently with request-sharded scan.
            ax.dsl.store(post_scale, r=post[mhc_rows])
            # FP32[Mt,4,4] attention balanced Sinkhorn matrix stored to DDR concurrently with request-sharded scan.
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
        if owns_mhc:
            # FP32[Mo,2,C] combined compressor value and gate records for owned rows.
            raw_f32 = ax.dsl.concat(
                val[owned].reshape(owned_len, 1, comp_width), gate[owned].reshape(owned_len, 1, comp_width), dim=1
            )
            # FP32[Mo,2,C] compressor records stored into attn_send packet.
            ax.dsl.store(raw_f32, r=raw[owned])

        # Request-sharded historical index scan: each core owns batch//4 disjoint requests in one uniform-trip range loop.
        b_start = core * batch // 4
        b_stop = (core + 1) * batch // 4
        b_cnt = b_stop - b_start
        # I32[B,1] committed historical compressed pair count per request.
        hist_limit_all = ax.dsl.div(
            first_pos_all, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1
        )
        # I32[B,1] historical pair count per request bounded by slot capacity.
        hist_limit_all = ax.dsl.minimum(hist_limit_all, SLOT_CAPACITY).reshape(batch, 1)
        # I32[B,m_req] causal uncompressed token counts across all owner queries.
        live_all = ax.dsl.add(pos_own_all, ONE_I32)
        # I32[B,m_req] causal compressed pair counts across all owner queries.
        live_all = ax.dsl.div(live_all, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        if valid_lengths is not None:
            # I32[B,m_req] host-bounded visible compressed pair counts.
            live_all = ax.dsl.minimum(live_all, vlen_own_all)
        # I32[B,m_req] historical visible compressed pair counts across all owner queries.
        hist_live_all = ax.dsl.minimum(live_all, hist_limit_all)
        # I32[1] uniform global historical pair bound ensuring all 4 cores execute identical range trip counts.
        max_hist_all = ax.dsl.max(hist_live_all.reshape(m), dim=0, keepdim=True)
        iq_batched = iq_shared.reshape(batch, m_req, index_heads, index_dim)
        iw_batched = iw_shared.reshape(batch, m_req, index_heads, 1)
        owned_reqs = []
        for bi_l in range(b_cnt):
            b_i = b_start + bi_l
            b_sl = slice(b_i, b_i + 1)
            hist_live_b = hist_live_all[b_sl].reshape(m_req)
            if m_req == 1:
                max_hist_b = hist_live_b
            else:
                # I32[1] union historical visible pair count across request b_i's queries.
                max_hist_b = ax.dsl.max(hist_live_b, dim=0, keepdim=True)
            slot_base_b = REQ_SLOT_BASES[b_i : b_i + 1]
            query_mat_b = iq_batched[b_sl].reshape(m_req * index_heads, index_dim)
            head_weights_b = iw_batched[b_sl].reshape(m_req, index_heads, 1)
            owned_reqs.append((b_i, hist_live_b, max_hist_b, slot_base_b, query_mat_b, head_weights_b))

        def reduce_tile_core(first, *carried):
            # I32[S] logical key positions in this scan tile.
            ids = ax.dsl.add(SCAN_IDS, first)
            tile_ids = ids.reshape(1, -1)
            next_carried = []
            c_off = 0
            for _b_i, hist_live_b, max_hist_b, slot_base_b, query_mat_b, head_weights_b in owned_reqs:
                # U8[S] saturated distance to historical end for this request.
                distance = ax.dsl.sub(max_hist_b, ids, output_dtype=ax.uint8)
                # U8[S] binary in-history key mask for this request.
                keep = ax.dsl.minimum(distance, ONE_U8)
                # I32[S] address-safe logical key IDs.
                safe = ax.dsl.mul(ids, keep, output_dtype=ax.int32)
                # I32[S] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe, slot_base_b)
                # I32[S] mapped physical index slots gathered from slots_src.
                physical = ax.dsl.index_select(slots_src, safe_flat, dim=0)
                # MXFP4[S,I/2] gathered historical index keys via vector tensor descriptor.
                tile_keys = index_desc.load((physical, 0))
                # E8M0[S,I/32] gathered historical index scales via vector tensor descriptor.
                tile_scale = index_scale_desc.load((physical, 0))
                scores = ax.dsl.create_tensor((m_req, scan_width), ax.fp32)
                for p_start in range(0, scan_width, compute_step):
                    p_sl = slice(p_start, min(p_start + compute_step, scan_width))
                    p_w = p_sl.stop - p_sl.start
                    dot_3d = linear(query_mat_b, tile_keys[p_sl], tile_scale[p_sl], output_dtype=ax.fp32).reshape(
                        m_req, index_heads, p_w
                    )
                    # FP32[m_req,H_idx,P] ReLU-activated per-head index scores in-place.
                    ax.dsl.maximum(dot_3d, ZERO_F32, r=dot_3d)
                    # FP32[m_req,H_idx,P] head-weighted ReLU index scores.
                    weighted_3d = ax.dsl.mul(dot_3d, head_weights_b)
                    # FP32[m_req,P] summed index scores across heads.
                    ax.dsl.sum(weighted_3d, dim=-2, output_dtype=ax.fp32, r=scores[:, p_sl])
                for q_idx in range(m_req):
                    if m_req == 1:
                        q_keep = keep
                    else:
                        # U8[S] saturated historical distance for query q_idx.
                        q_dist = ax.dsl.sub(hist_live_b[q_idx : q_idx + 1], ids, output_dtype=ax.uint8)
                        # U8[S] binary historical mask for query q_idx.
                        q_keep = ax.dsl.minimum(q_dist, ONE_U8)
                    # FP32[1,S] masked tile scores for query q_idx.
                    q_scores = ax.dsl.where(q_keep.reshape(1, -1), scores[q_idx : q_idx + 1], INDEX_MASK)
                    prev_s, prev_i = carried[c_off], carried[c_off + 1]
                    c_off += 2
                    # FP32[1,K+S] concatenated winners and tile scores.
                    merged = ax.dsl.concat(prev_s, q_scores, dim=-1)
                    # I32[1,K+S] concatenated winner IDs and tile IDs.
                    merged_ids = ax.dsl.concat(prev_i, tile_ids, dim=-1)
                    # FP32[1,K] updated Top-K scores and I32[1,K] winner offsets.
                    _, order = ax.dsl.topk(merged, k=local_k, r_values=prev_s)
                    # I32[1,K] updated Top-K logical IDs.
                    ax.dsl.index_select(merged_ids.reshape(-1), order, dim=0, r=prev_i)
                    next_carried.extend((prev_s, prev_i))
            return tuple(next_carried)

        local_init = []
        for _ in range(b_cnt * m_req):
            bs = ax.dsl.create_tensor((1, local_k), ax.fp32)
            bi = ax.dsl.create_tensor((1, local_k), ax.int32)
            # FP32[1,K] initial -inf Top-K scores.
            ax.dsl.expand(INDEX_MASK, shape=(1, local_k), r=bs)
            # I32[1,K] initial -1 Top-K logical IDs.
            ax.dsl.expand(NEG_ONE_I32, shape=(1, local_k), r=bi)
            local_init.extend((bs, bi))
        scan_index = ax.dsl.create_tensor((1,), ax.int32)
        # (FP32[1,K], I32[1,K], ...) owned requests historical Top-K winners across uniform dynamic scan tiles.
        done = ax.dsl.range(scan_index, ZERO_I32, max_hist_all, SCAN_WIDTH, reduce_tile_core, *local_init)
        c_off = 0
        for bi_l in range(b_cnt):
            b_i = b_start + bi_l
            for q_idx in range(m_req):
                out_row = slice(b_i * m_req + q_idx, b_i * m_req + q_idx + 1)
                top_s, best_i = done[c_off], done[c_off + 1]
                c_off += 2
                # BF16[1,K] non-zero score-bit difference against -inf.
                delta = ax.dsl.sub(top_s.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
                # BF16[1,K] unit-clamped difference.
                unit = ax.dsl.clip(delta, min=-1, max=1)
                # U8[1,K] finite-winner validity flags.
                valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
                if local_k == top_k:
                    # I32[1,K] sanitized historical winner IDs with invalid entries set to -1.
                    clean_i = ax.dsl.where(valid_pick, best_i, NEG_ONE_I32)
                    # FP32[1,K] historical Top-K scores stored directly into attn_send packet.
                    ax.dsl.store(top_s, r=hist_scores[out_row])
                    # I32[1,K] historical Top-K IDs stored directly into attn_send packet.
                    ax.dsl.store(clean_i, r=hist_ids[out_row])
                else:
                    out_scores = ax.dsl.create_tensor((1, top_k), ax.fp32)
                    out_ids = ax.dsl.create_tensor((1, top_k), ax.int32)
                    # FP32[1,K] -inf score padding initialized for short capacities.
                    ax.dsl.expand(INDEX_MASK, shape=(1, top_k), r=out_scores)
                    # I32[1,K] -1 ID padding initialized for short capacities.
                    ax.dsl.expand(NEG_ONE_I32, shape=(1, top_k), r=out_ids)
                    # FP32[1,L] historical Top-L scores copied into padded output buffer.
                    ax.dsl.add(top_s, ZERO_F32, r=out_scores[:, :local_k])
                    # I32[1,L] sanitized historical winner IDs written into padded output buffer.
                    ax.dsl.where(valid_pick, best_i, NEG_ONE_I32, r=out_ids[:, :local_k])
                    # FP32[1,K] historical Top-K scores stored into attn_send packet.
                    ax.dsl.store(out_scores, r=hist_scores[out_row])
                    # I32[1,K] historical Top-K IDs stored into attn_send packet.
                    ax.dsl.store(out_ids, r=hist_ids[out_row])

        return q_latent, iq_p, iq_s, iw_out, hist_scores, hist_ids, next_pre, post, comb, sw, ss, raw, residual_out
    else:
        # I32[B,m_req] rank-0 step positions providing each request's first step position.
        pos_r0 = ax.dsl.load(positions[:m]).reshape(batch, m_req)
        first_pos_all = pos_r0[:, :1].reshape(batch)
        # I32[B,m_req] owner query absolute positions grouped by request.
        pos_own_all = ax.dsl.load(positions[logical_all]).reshape(batch, m_req)
        if valid_lengths is not None:
            # I32[B,m_req] host-bounded visible compressed pair counts grouped by request.
            vlen_own_all = ax.dsl.load(valid_lengths[logical_all]).reshape(batch, m_req)
        publish(*pub_prep)

        all_scores = ax.dsl.create_tensor((4, m, local_k), ax.fp32, ax.MemoryType.SHARED_OCM)
        all_ids = ax.dsl.create_tensor((4, m, local_k), ax.int32, ax.MemoryType.SHARED_OCM)
        scores_sub = all_scores[core : core + 1].reshape(m, local_k)
        ids_sub = all_ids[core : core + 1].reshape(m, local_k)
        iq_batched = iq_shared.reshape(batch, m_req, index_heads, index_dim)
        iw_batched = iw_shared.reshape(batch, m_req, index_heads, 1)

        def scan_batch_full(b_idx, sc_acc, id_acc):
            # I32[1] first step position for request b.
            first_pos = ax.dsl.index_select(first_pos_all, b_idx, dim=0)
            # I32[1] committed historical compressed pair count for request b.
            hist_limit = ax.dsl.div(first_pos, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            # I32[1] historical pair count bounded by slot capacity.
            hist_limit = ax.dsl.minimum(hist_limit, SLOT_CAPACITY)
            # I32[m_req] owner query absolute positions for request b.
            q_pos_b = ax.dsl.index_select(pos_own_all, b_idx, dim=0).reshape(m_req)
            # I32[m_req] causal uncompressed token counts for request b.
            live_b = ax.dsl.add(q_pos_b, ONE_I32)
            # I32[m_req] causal compressed pair counts for request b.
            live_b = ax.dsl.div(live_b, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            if valid_lengths is not None:
                # I32[m_req] host-bounded visible pair counts for request b.
                vlen_b = ax.dsl.index_select(vlen_own_all, b_idx, dim=0).reshape(m_req)
                # I32[m_req] clamped visible pair counts for request b.
                live_b = ax.dsl.minimum(live_b, vlen_b)
            # I32[m_req] historical visible pair counts for request b.
            hist_live_b = ax.dsl.minimum(live_b, hist_limit)
            if m_req == 1:
                max_hist = hist_live_b
            else:
                # I32[1] union historical visible pair count across request b's queries.
                max_hist = ax.dsl.max(hist_live_b, dim=0, keepdim=True)
            # I32[2] historical shard boundary numerators for this core.
            bounds = ax.dsl.mul(max_hist, CORE_BOUNDS)
            # I32[2] disjoint historical key bounds for this core.
            bounds = ax.dsl.div(bounds, FOUR_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            scan_start, scan_stop = bounds[:1], bounds[1:]
            # I32[1] uniform per-core loop span for request b.
            uniform_span = ax.dsl.div(max_hist, FOUR_F32, high_precision=True, output_dtype=ax.int32, output_rounding=2)
            # I32[1] uniform loop end bound for request b.
            loop_stop = ax.dsl.add(scan_start, uniform_span)
            # I32[1] flattened per-request slot-table base offset.
            slot_base = ax.dsl.mul(b_idx, SLOT_CAPACITY)
            # BF16[m_req*H_idx,I] rounded index queries for request b.
            query_mat_b = ax.dsl.index_select(iq_batched, b_idx, dim=0).reshape(m_req * index_heads, index_dim)
            # FP32[m_req,H_idx,1] scaled index head weights for request b.
            head_weights_b = ax.dsl.index_select(iw_batched, b_idx, dim=0).reshape(m_req, index_heads, 1)

            def reduce_tile_b(first, *carried):
                # I32[S] logical key positions in this scan tile.
                ids = ax.dsl.add(SCAN_IDS, first)
                # U8[S] saturated distance to shard end.
                distance = ax.dsl.sub(scan_stop, ids, output_dtype=ax.uint8)
                # U8[S] binary in-shard key mask.
                keep = ax.dsl.minimum(distance, ONE_U8)
                # I32[S] address-safe logical key IDs.
                safe = ax.dsl.mul(ids, keep, output_dtype=ax.int32)
                # I32[S] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe, slot_base)
                # I32[S] mapped physical index slots gathered from slots_src.
                physical = ax.dsl.index_select(slots_src, safe_flat, dim=0)
                # MXFP4[S,I/2] gathered historical index keys via vector tensor descriptor.
                tile_keys = index_desc.load((physical, 0))
                # E8M0[S,I/32] gathered historical index scales via vector tensor descriptor.
                tile_scale = index_scale_desc.load((physical, 0))
                scores = ax.dsl.create_tensor((m_req, scan_width), ax.fp32)
                for p_start in range(0, scan_width, compute_step):
                    p_sl = slice(p_start, min(p_start + compute_step, scan_width))
                    p_w = p_sl.stop - p_sl.start
                    dot_3d = linear(query_mat_b, tile_keys[p_sl], tile_scale[p_sl], output_dtype=ax.fp32).reshape(
                        m_req, index_heads, p_w
                    )
                    # FP32[m_req,H_idx,P] ReLU-activated per-head index scores in-place.
                    ax.dsl.maximum(dot_3d, ZERO_F32, r=dot_3d)
                    # FP32[m_req,H_idx,P] head-weighted ReLU index scores.
                    weighted_3d = ax.dsl.mul(dot_3d, head_weights_b)
                    # FP32[m_req,P] summed index scores across heads.
                    ax.dsl.sum(weighted_3d, dim=-2, output_dtype=ax.fp32, r=scores[:, p_sl])
                tile_ids = ids.reshape(1, -1)
                next_carried = []
                for q_idx in range(m_req):
                    if m_req == 1:
                        q_keep = keep
                    else:
                        # I32[1] query-specific historical shard end.
                        q_stop = ax.dsl.minimum(scan_stop, hist_live_b[q_idx : q_idx + 1])
                        # U8[S] saturated historical distance for query q_idx.
                        q_dist = ax.dsl.sub(q_stop, ids, output_dtype=ax.uint8)
                        # U8[S] binary historical mask for query q_idx.
                        q_keep = ax.dsl.minimum(q_dist, ONE_U8)
                    # FP32[1,S] masked tile scores for query q_idx.
                    q_scores = ax.dsl.where(q_keep.reshape(1, -1), scores[q_idx : q_idx + 1], INDEX_MASK)
                    prev_s, prev_i = carried[2 * q_idx], carried[2 * q_idx + 1]
                    # FP32[1,L+S] concatenated winners and tile scores.
                    merged = ax.dsl.concat(prev_s, q_scores, dim=-1)
                    # I32[1,L+S] concatenated winner IDs and tile IDs.
                    merged_ids = ax.dsl.concat(prev_i, tile_ids, dim=-1)
                    # FP32[1,L] updated shard Top-L scores and I32[1,L] winner offsets.
                    _, order = ax.dsl.topk(merged, k=local_k, r_values=prev_s)
                    # I32[1,L] updated shard Top-L logical IDs.
                    ax.dsl.index_select(merged_ids.reshape(-1), order, dim=0, r=prev_i)
                    next_carried.extend((prev_s, prev_i))
                return tuple(next_carried)

            local_init = []
            for _ in range(m_req):
                bs = ax.dsl.create_tensor((1, local_k), ax.fp32)
                bi = ax.dsl.create_tensor((1, local_k), ax.int32)
                # FP32[1,L] initial -inf shard Top-L scores.
                ax.dsl.expand(INDEX_MASK, shape=(1, local_k), r=bs)
                # I32[1,L] initial -1 shard Top-L logical IDs.
                ax.dsl.expand(NEG_ONE_I32, shape=(1, local_k), r=bi)
                local_init.extend((bs, bi))
            scan_index = ax.dsl.create_tensor((1,), ax.int32)
            # (FP32[1,L], I32[1,L], ...) carried shard Top-L winners for request b.
            done = ax.dsl.range(scan_index, scan_start, loop_stop, SCAN_WIDTH, reduce_tile_b, *local_init)
            if m_req == 1:
                row0 = b_idx
            else:
                # I32[1] request-base local query row index.
                row0 = ax.dsl.mul(b_idx, M_REQ_I32)
            for q_idx in range(m_req):
                if q_idx == 0:
                    q_row = row0
                else:
                    # I32[1] second query row index for request b.
                    q_row = ax.dsl.add(row0, ONE_I32)
                # FP32[M,L] shard Top-L scores scattered into SHARED_OCM.
                ax.dsl.select_scatter(done[2 * q_idx], q_row, dim=0, r=sc_acc)
                # I32[M,L] shard Top-L IDs scattered into SHARED_OCM.
                ax.dsl.select_scatter(done[2 * q_idx + 1], q_row, dim=0, r=id_acc)
            return sc_acc, id_acc

        b_iter = ax.dsl.create_tensor((1,), ax.int32)
        # (FP32[M,L], I32[M,L]) shard Top-L winners across all B requests.
        scores_sub, ids_sub = ax.dsl.range(b_iter, ZERO_I32, BATCH_LIMIT, ONE_I32, scan_batch_full, scores_sub, ids_sub)
        publish(all_scores, all_ids)

    # MXFP4[24,D/2] single-stream mHC weight shard loaded after range loop to overlap CONV with DAU Top-K merge.
    mhc_w = ax.dsl.load(hc[:, ic])
    # E8M0[24,D/32] single-stream mHC scale shard loaded after range loop.
    mhc_s = load_mhc_scale_shard(hc_scale, ic)
    # MXFP4[V/4,D/2] SWA KV weight shard loaded after range loop so body_0 enters range without RDMA wait.
    wkv_local = ax.dsl.load(wkv[kv_cols])
    # E8M0[V/4,D/32] SWA KV scale shard loaded after range loop.
    skv_local = ax.dsl.load(skv[kv_cols])
    # MXFP4[C/4,D/2] compressor value weight shard loaded after range loop.
    w_val = ax.dsl.load(wc[comp_cols])
    # E8M0[C/4,D/32] compressor value scale shard loaded after range loop.
    s_val = ax.dsl.load(sc[comp_cols])
    # MXFP4[C/4,D/2] compressor gate weight shard loaded after range loop.
    w_gate = ax.dsl.load(wg[comp_cols])
    # E8M0[C/4,D/32] compressor gate scale shard loaded after range loop.
    s_gate = ax.dsl.load(sg[comp_cols])
    k = ax.dsl.create_tensor((m, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    val = ax.dsl.create_tensor((m, comp_width), ax.fp32, ax.MemoryType.SHARED_OCM)
    gate = ax.dsl.create_tensor((m, comp_width), ax.fp32, ax.MemoryType.SHARED_OCM)
    mhc_part = ax.dsl.create_tensor((4, m, 24), ax.bf16, ax.MemoryType.SHARED_OCM)
    square_part = ax.dsl.create_tensor((4, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    linear(x, wkv_local, skv_local, k_tile=768, output_dtype=ax.bf16, r=k[:, kv_cols])
    linear(x, w_val, s_val, k_tile=768, output_dtype=ax.fp32, r=val[:, comp_cols])
    linear(x, w_gate, s_gate, k_tile=768, output_dtype=ax.fp32, r=gate[:, comp_cols])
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
    publish(k, val, gate, mhc_part, square_part)

    if owns_mhc:
        pre, post_scale, mixing = mhc_from_partials(
            mhc_part[:, mhc_rows],
            square_part[:, mhc_rows],
            base_ocm,
            gain_ocm,
            MHC_MEAN_SCALE,
            RMS_EPSILON,
            MHC_EPSILON,
            TWO_F32,
        )
        # FP32[Mt,4] next pre-mHC coefficients stored to DDR concurrently with final Top-K merge.
        ax.dsl.store(pre, r=next_pre[mhc_rows])
        # FP32[Mt,4] attention post-mHC coefficients stored to DDR concurrently with final Top-K merge.
        ax.dsl.store(post_scale, r=post[mhc_rows])
        # FP32[Mt,4,4] attention balanced Sinkhorn matrix stored to DDR concurrently with final Top-K merge.
        ax.dsl.store(mixing, r=comb[mhc_rows])

    merge_width = 4 * local_k
    merge_k = min(top_k, merge_width)
    if batch == 1 and owns_top_merge:
        merge_q = core - 1
        q_sl = slice(merge_q, merge_q + 1)
        cand_scores = all_scores[q_sl, :merge_width]
        cand_ids = all_ids[q_sl, :merge_width]
        out_scores = ax.dsl.create_tensor((1, top_k), ax.fp32)
        out_ids = ax.dsl.create_tensor((1, top_k), ax.int32)
        if merge_k < top_k:
            # FP32[1,K] -inf score padding initialized for short capacities.
            ax.dsl.expand(INDEX_MASK, shape=(1, top_k), r=out_scores)
            # I32[1,K] -1 ID padding initialized for short capacities.
            ax.dsl.expand(NEG_ONE_I32, shape=(1, top_k), r=out_ids)
        top_scores = out_scores[:, :merge_k]
        # FP32[1,G] historical Top-G scores and I32[1,G] winner offsets.
        _, order = ax.dsl.topk(cand_scores, k=merge_k, r_values=top_scores)
        # I32[1,G] historical Top-G logical IDs.
        best_ids = ax.dsl.index_select(cand_ids.reshape(-1), order, dim=0)
        # BF16[1,G] non-zero score-bit difference against -inf.
        delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
        # BF16[1,G] unit-clamped difference.
        unit = ax.dsl.clip(delta, min=-1, max=1)
        # U8[1,G] finite-winner validity flags.
        valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
        # I32[1,G] historical winner IDs with invalid entries set to -1.
        ax.dsl.where(valid_pick, best_ids, NEG_ONE_I32, r=out_ids[:, :merge_k])
        # FP32[1,K] historical Top-K scores stored into attn_send packet.
        ax.dsl.store(out_scores, r=hist_scores[q_sl])
        # I32[1,K] historical Top-K IDs stored into attn_send packet.
        ax.dsl.store(out_ids, r=hist_ids[q_sl])
    elif batch > 1 and owns_top_merge:
        hs_buf = ax.dsl.create_tensor((merge_len, top_k), ax.fp32)
        hi_buf = ax.dsl.create_tensor((merge_len, top_k), ax.int32)

        def merge_hist_row(r_idx, hs_acc, hi_acc):
            # I32[1] owner-row index in [0, M).
            row_idx = ax.dsl.add(MERGE_BASE, r_idx)
            s_parts = []
            i_parts = []
            for s in range(4):
                # FP32[1,L] shard s Top-L scores for row_idx.
                s_parts.append(ax.dsl.index_select(all_scores[s : s + 1].reshape(m, local_k), row_idx, dim=0))
                # I32[1,L] shard s Top-L IDs for row_idx.
                i_parts.append(ax.dsl.index_select(all_ids[s : s + 1].reshape(m, local_k), row_idx, dim=0))
            # FP32[1,4*L] concatenated shard scores for row_idx.
            cand_scores = ax.dsl.concat(*s_parts, dim=-1)
            # I32[1,4*L] concatenated shard IDs for row_idx.
            cand_ids = ax.dsl.concat(*i_parts, dim=-1)
            out_scores = ax.dsl.create_tensor((1, top_k), ax.fp32)
            out_ids = ax.dsl.create_tensor((1, top_k), ax.int32)
            if merge_k < top_k:
                # FP32[1,K] -inf score padding initialized for short capacities.
                ax.dsl.expand(INDEX_MASK, shape=(1, top_k), r=out_scores)
                # I32[1,K] -1 ID padding initialized for short capacities.
                ax.dsl.expand(NEG_ONE_I32, shape=(1, top_k), r=out_ids)
            top_scores = out_scores[:, :merge_k]
            # FP32[1,G] historical Top-G scores and I32[1,G] winner offsets.
            _, order = ax.dsl.topk(cand_scores, k=merge_k, r_values=top_scores)
            # I32[1,G] historical Top-G logical IDs.
            best_ids = ax.dsl.index_select(cand_ids.reshape(-1), order, dim=0)
            # BF16[1,G] non-zero score-bit difference against -inf.
            delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
            # BF16[1,G] unit-clamped difference.
            unit = ax.dsl.clip(delta, min=-1, max=1)
            # U8[1,G] finite-winner validity flags.
            valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
            # I32[1,G] historical winner IDs with invalid entries set to -1.
            ax.dsl.where(valid_pick, best_ids, NEG_ONE_I32, r=out_ids[:, :merge_k])
            # FP32[Mm,K] historical Top-K scores scattered into local merge buffer.
            ax.dsl.select_scatter(out_scores, r_idx, dim=0, r=hs_acc)
            # I32[Mm,K] historical Top-K IDs scattered into local merge buffer.
            ax.dsl.select_scatter(out_ids, r_idx, dim=0, r=hi_acc)
            return hs_acc, hi_acc

        if m < 4:
            hs_buf, hi_buf = merge_hist_row(ZERO_I32, hs_buf, hi_buf)
        else:
            r_iter = ax.dsl.create_tensor((1,), ax.int32)
            # (FP32[Mm,K], I32[Mm,K]) merged historical Top-K winners across owned rows.
            hs_buf, hi_buf = ax.dsl.range(r_iter, ZERO_I32, MERGE_LIMIT, ONE_I32, merge_hist_row, hs_buf, hi_buf)
        # FP32[Mm,K] historical Top-K scores stored into attn_send packet.
        ax.dsl.store(hs_buf, r=hist_scores[merge_rows])
        # I32[Mm,K] historical Top-K IDs stored into attn_send packet.
        ax.dsl.store(hi_buf, r=hist_ids[merge_rows])

    if owns_swa:
        kv = rmsnorm(k[owned], nkv_ocm, INV_KV_WIDTH, RMS_EPSILON)
        rope(kv, cosine[owned], sine[owned], r=kv)
        # E4M3[Mo,V] SWA payload and U8[Mo,V/32] E8M0 scales.
        sw_pay, sw_sc = ax.dsl.quantize(kv, format=ax.mxfp8_e4m3)
        # E4M3[Mo,V] SWA payload stored into attn_send packet.
        ax.dsl.store(sw_pay, r=sw[owned])
        # U8[Mo,V/32] SWA scales stored into attn_send packet.
        ax.dsl.store(sw_sc, r=ss[owned])

    if m <= 2:
        if core == 3:
            # FP32[M,2,C] combined compressor value and gate records.
            raw_f32 = ax.dsl.concat(val.reshape(m, 1, comp_width), gate.reshape(m, 1, comp_width), dim=1)
            # FP32[M,2,C] compressor records stored into attn_send packet in one contiguous DMA.
            ax.dsl.store(raw_f32, r=raw)
    elif owns_mhc:
        # FP32[Mo,2,C] combined compressor value and gate records for owned rows.
        raw_f32 = ax.dsl.concat(
            val[owned].reshape(owned_len, 1, comp_width), gate[owned].reshape(owned_len, 1, comp_width), dim=1
        )
        # FP32[Mo,2,C] compressor records stored into attn_send packet.
        ax.dsl.store(raw_f32, r=raw[owned])

    return q_latent, iq_p, iq_s, iw_out, hist_scores, hist_ids, next_pre, post, comb, sw, ss, raw, residual_out


@ax.builder(run_mode=ax.RunMode.CRUN)
def csa_full_core_tp_verify(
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
    ccos,
    csin,
    carry,
    nc,
    wk,
    sk,
    nk,
    swa,
    swa_scale,
    main,
    main_scale,
    index,
    index_scale,
    selected,
    valid_lengths,
    selected_slots,
    extra_topk_lengths,
    swa_page_indices,
    swa_topk_lengths,
    swa_out_cache_loc,
    verify_carry,
    cache_u8,
    cache_fp8,
    cache_bf16,
    cache_i32,
    cache_fp32,
    pair_indices,
    attn_partial,
    rank,
    swa_start_addr,
    swa_scale_start_addr,
    main_start_addr,
    main_scale_start_addr,
):
    """Compress 2*m new pairs, merge new-key scores with prefix Top-K, and run TP4 16-head paged SWA attention."""
    rows, hidden = attn_partial.shape
    m = rows // 4
    batch = carry.shape[0] if len(carry.shape) == 3 else 1
    m_req = m // batch
    pair_count = 2 * m_req
    core = ax.program_id(0)
    dim = swa.shape[1]
    index_dim = wk.shape[0]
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
    top_k = (selected_slots if paged_sel else selected).shape[-1]
    key_count = kv_rows + top_k
    accumulate_key_bias = key_count % 16 == 0
    score_width = key_count + 1
    normalization_width = (score_width + 15) // 16 * 16
    score_stride = (score_width + 31) // 32 * 32
    capacity = slots.shape[-1]
    total_slots = batch * capacity
    slots_1d = slots.reshape(total_slots) if batch > 1 else slots
    shocm_slots = total_slots <= 65536 and rows <= 32
    # E4M3[1,D] SWA payload cache tensor descriptor.
    swa_desc = make_kv_descriptor(
        swa, shape=swa.shape, strides=(dim, 1), block_shape=(1, dim), start_addr=swa_start_addr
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
        main, shape=main.shape, strides=(main.shape[1], 1), block_shape=(1, main.shape[1]), start_addr=main_start_addr
    )
    # E4M3[1,D/16] NVFP4 main KV scale tensor descriptor.
    main_scale_desc = make_kv_descriptor(
        main_scale,
        shape=main_scale.shape,
        strides=(main_scale.shape[1], 1),
        block_shape=(1, main_scale.shape[1]),
        start_addr=main_scale_start_addr,
    )
    wob_two_blocks = len(wob.shape) == 3 and wob.shape[0] == 2 and hidden_shard == 1280
    packet_row = slice(core, core + 1)
    seg = slice(core * m, (core + 1) * m)
    h = slice(core * 32, min((core + 1) * 32, 127))
    owns_pair = True if (m_req == 2 or batch > 1) else core in (1, 3)
    pair = (core % pair_count) if batch > 1 else (core if m_req == 2 else core // 2)
    pair_groups = (4 // pair_count) if batch > 1 else 1
    pair_grp = (core // pair_count) if batch > 1 else 0
    b_comp_start = (pair_grp * batch) // pair_groups
    b_comp_stop = ((pair_grp + 1) * batch) // pair_groups
    b_comp_len = b_comp_stop - b_comp_start
    b_comp_sl = slice(b_comp_start, b_comp_stop)
    p_pair = (2 * pair) // m_req

    # Packet byte offsets matching verify_tp_cache_layout("full").
    sw_bytes = m * dim
    ss_bytes = m * (dim // 32)
    q_byte_off = (sw_bytes + ss_bytes + 1) // 2 * 2
    raw_byte_off = (q_byte_off + 2 * m * q_dim + 3) // 4 * 4
    iqp_byte_off = raw_byte_off + 4 * m * 2 * dim
    # Derive index_heads from remaining packet stride after fixed fields.
    rem_after_raw = cache_u8.shape[1] - iqp_byte_off - 8 * m * top_k
    idx_head_bytes = index_dim // 2 + index_dim // 32 + 4
    index_heads = rem_after_raw // (m * idx_head_bytes)
    iqp_bytes = m * index_heads * (index_dim // 2)
    iqs_byte_off = iqp_byte_off + iqp_bytes
    iqs_bytes = m * index_heads * (index_dim // 32)
    iw_byte_off = (iqs_byte_off + iqs_bytes + 3) // 4 * 4
    hs_byte_off = iw_byte_off + 4 * m * index_heads
    hi_byte_off = hs_byte_off + 4 * m * top_k
    req_rows = 4 * m_req

    fast_req_mb = (
        m > 2
        and batch >= 2
        and req_rows in (4, 8)
        and (batch % 4 == 0 or (batch == 2 and req_rows == 8))
        and top_k >= 16
        and top_k % 16 == 0
        and dim >= 64
    )
    if fast_req_mb:
        history_size = kv_rows - 1
        req_m = m_req
        req_win_live = history_size + req_rows
        req_win_total = (req_win_live + 15) // 16 * 16
        req_qk_oc_tile = 48 if req_win_total == 144 else None
        req_key_count = req_win_total + top_k
        req_score_width = req_key_count + 1
        req_norm_width = (req_score_width + 15) // 16 * 16
        req_score_stride = (req_score_width + 31) // 32 * 32
        shocm_slots_mb = total_slots <= 65536 and total_slots <= rows * top_k

        cur_off_mb = 144
        off_pair_mb = cur_off_mb
        cur_off_mb += ((pair_count + 7) // 8) * 8
        off_rev = cur_off_mb
        cur_off_mb += ((history_size + 7) // 8) * 8
        off_dist = cur_off_mb
        cur_off_mb += ((history_size + 7) // 8) * 8
        if extra_topk_lengths is not None:
            off_e_mb = cur_off_mb
            cur_off_mb += ((top_k + 7) // 8) * 8
        off_req_slot_mb = cur_off_mb
        cur_off_mb += ((m + 7) // 8) * 8
        off_comp_slot_mb = cur_off_mb
        cur_off_mb += ((b_comp_len + 7) // 8) * 8

        c_i32_np_mb = np.zeros(cur_off_mb, dtype=np.int32)
        c_i32_np_mb[0] = 0
        c_i32_np_mb[8] = 1
        c_i32_np_mb[16] = -1
        c_i32_np_mb[24] = np.array([2.0], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[32] = np.array([dim**-0.5], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[40:42] = ROPE_FORWARD_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
        c_i32_np_mb[48:50] = ROPE_INVERSE_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
        c_i32_np_mb[56] = np.array([-(1 << 24)], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[64] = np.array([-np.inf], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[72] = capacity
        c_i32_np_mb[112] = np.array([1e-20], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[120] = np.array([1 / dim], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[128] = np.array([1 / index_dim], dtype=np.float32).view(np.int32)[0]
        c_i32_np_mb[off_pair_mb : off_pair_mb + pair_count] = np.arange(pair_count, dtype=np.int32)
        c_i32_np_mb[off_rev : off_rev + history_size] = np.arange(history_size - 1, -1, -1, dtype=np.int32)
        c_i32_np_mb[off_dist : off_dist + history_size] = np.arange(history_size - 1, -1, -1, dtype=np.int32)
        if extra_topk_lengths is not None:
            c_i32_np_mb[off_e_mb : off_e_mb + top_k] = np.arange(top_k, dtype=np.int32)
        c_i32_np_mb[off_req_slot_mb : off_req_slot_mb + m] = np.repeat(
            np.arange(batch, dtype=np.int32) * capacity, m_req
        )
        c_i32_np_mb[off_comp_slot_mb : off_comp_slot_mb + b_comp_len] = (
            np.arange(b_comp_start, b_comp_stop, dtype=np.int32) * capacity
        )
        c_bf16_np_mb = np.zeros(48, dtype=np.uint16)
        c_bf16_np_mb[0] = 0x0000
        c_bf16_np_mb[16] = 0x3F80
        c_bf16_np_mb[32] = (np.array([-3e38], dtype=np.float32).view(np.uint32)[0] >> 16) & 0xFFFF
        if batch >= 4:
            b_list = list(range(core * batch // 4, (core + 1) * batch // 4))
            t_list = list(range(req_rows))
        else:
            b_list = [core // 2]
            t_list = [0, 1, 2, 3] if core % 2 == 0 else [4, 5, 6, 7]
        band_np = np.zeros((len(t_list), req_win_total), dtype=np.float32)
        for ti_l, t_step in enumerate(t_list):
            band_np[ti_l, t_step : t_step + kv_rows] = 1.0
        band_u16 = (band_np.view(np.uint32) >> 16).astype(np.uint16)

        # I32[C_i32] packed 32B-aligned int32/fp32 constants loaded in one burst.
        CONST_I32 = ax.dsl.from_numpy(c_i32_np_mb)
        # I16[48] packed 32B-aligned bf16 constants loaded in one burst.
        CONST_BF16 = ax.dsl.from_numpy(c_bf16_np_mb.view(np.int16))
        # BF16[Tl,Wtot] static causal SWA band mask across owned request steps.
        BAND_MASK = ax.dsl.from_numpy(band_u16.view(np.int16)).view(ax.bf16)
        ZERO_U8 = ax.dsl.zeros((1,), ax.uint8)
        ONE_U8 = ax.dsl.ones((1,), ax.uint8)
        ZERO_I32 = CONST_I32[0:1]
        ZERO_F32 = ZERO_I32.view(ax.fp32)
        ONE_I32 = CONST_I32[8:9]
        NEG_ONE_I32 = CONST_I32[16:17]
        TWO_F32 = CONST_I32[24:25].view(ax.fp32)
        QUERY_SCALE = CONST_I32[32:33].view(ax.fp32)
        ROPE_SIGNS = CONST_I32[40:42].view(ax.fp32).reshape(1, 1, 1, 2)
        ROPE_INV_SIGNS = CONST_I32[48:50].view(ax.fp32).reshape(1, 1, 1, 2)
        SORT_PAD_F32 = CONST_I32[56:57].view(ax.fp32)
        INDEX_MASK_BITS = CONST_I32[64:65]
        INDEX_MASK = INDEX_MASK_BITS.view(ax.fp32)
        SLOT_CAPACITY = CONST_I32[72:73]
        EPSILON = CONST_I32[112:113].view(ax.fp32)
        INV_KV_WIDTH = CONST_I32[120:121].view(ax.fp32)
        INV_INDEX_WIDTH = CONST_I32[128:129].view(ax.fp32)
        PAIR_OFFSETS = CONST_I32[off_pair_mb : off_pair_mb + pair_count]
        REV_HIST_ORDER = CONST_I32[off_rev : off_rev + history_size]
        REV_HIST_DIST = CONST_I32[off_dist : off_dist + history_size]
        if extra_topk_lengths is not None:
            EXTRA_OFFSETS = CONST_I32[off_e_mb : off_e_mb + top_k]
        REQ_SLOT_BASE = CONST_I32[off_req_slot_mb : off_req_slot_mb + m]
        COMP_SLOT_BASE = CONST_I32[off_comp_slot_mb : off_comp_slot_mb + b_comp_len]
        ZERO_BF16 = CONST_BF16[0:1].view(ax.bf16)
        ONE_BF16 = CONST_BF16[16:17].view(ax.bf16)
        MASKED_LOGIT = CONST_BF16[32:33].view(ax.bf16)

        q_shared = ax.dsl.create_tensor((rows, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        # BF16[M,Q] peer normalized query latents loaded into SHARED_OCM first so WqB starts immediately.
        ax.dsl.load(
            cache_bf16[packet_row, q_byte_off // 2 : q_byte_off // 2 + m * q_dim].reshape(m, q_dim), r=q_shared[seg]
        )
        records = ax.dsl.create_tensor((rows, 2, dim), ax.fp32, ax.MemoryType.SHARED_OCM)
        sh_carry = ax.dsl.create_tensor((batch, 2, dim), ax.fp32, ax.MemoryType.SHARED_OCM)
        raw_dest = records[seg]
        # FP32[M,2,D] peer raw value/gate records loaded into SHARED_OCM.
        ax.dsl.load(
            cache_fp32[packet_row, raw_byte_off // 4 : raw_byte_off // 4 + m * 2 * dim].reshape(m, 2, dim),
            r=raw_dest,
        )
        sh_cos = ax.dsl.create_tensor((rows, 1, cos.shape[-1], 1), cos.dtype, ax.MemoryType.SHARED_OCM)
        sh_sin = ax.dsl.create_tensor((rows, 1, sin.shape[-1], 1), sin.dtype, ax.MemoryType.SHARED_OCM)
        sh_positions = ax.dsl.create_tensor((rows,), positions.dtype, ax.MemoryType.SHARED_OCM)
        sh_pair_indices = ax.dsl.create_tensor(pair_indices.shape, pair_indices.dtype, ax.MemoryType.SHARED_OCM)
        meta_pub = [q_shared, records, sh_carry, sh_cos, sh_sin, sh_positions, sh_pair_indices]
        if core == 0:
            # FP32[B,2,D] per-request preceding carry records loaded into SHARED_OCM.
            ax.dsl.load(carry, r=sh_carry)
            # I32[T] step positions loaded once by Core 0 into SHARED_OCM.
            ax.dsl.load(positions, r=sh_positions)
        elif core == 1:
            # FP32[T,1,P,1] rotary cosines loaded once by Core 1 into SHARED_OCM.
            ax.dsl.load(cos.reshape(rows, 1, -1, 1), r=sh_cos)
        elif core == 2:
            # FP32[T,1,P,1] rotary sines loaded once by Core 2 into SHARED_OCM.
            ax.dsl.load(sin.reshape(rows, 1, -1, 1), r=sh_sin)
        else:
            # I32[B,Pc,2] pair record indices loaded once by Core 3 into SHARED_OCM.
            ax.dsl.load(pair_indices, r=sh_pair_indices)
        if shocm_slots_mb:
            slot_step = (total_slots + 3) // 4
            slot_sl = slice(core * slot_step, min((core + 1) * slot_step, total_slots))
            sh_slots = ax.dsl.create_tensor((total_slots,), ax.int32, ax.MemoryType.SHARED_OCM)
            if slot_sl.start < slot_sl.stop:
                # I32[Sc] contiguous slot-table shard preloaded into SHARED_OCM.
                ax.dsl.load(slots_1d[slot_sl], r=sh_slots[slot_sl])
            meta_pub.append(sh_slots)
        publish(*meta_pub, wait_for=())

        qb_panels = []
        q_oc_len = local_heads * dim
        if len(wqb.shape) == 3:
            ic_tile = q_dim // wqb.shape[0]
            s_blks = []
            for ic_block in range(wqb.shape[0]):
                b_sl = slice(ic_block, ic_block + 1)
                # E8M0[OCc,Kb/32] owned 4-head WqB IC-block scales preloaded ahead of weight streaming.
                s_blks.append(ax.dsl.load(sqb[b_sl, q_cols, :]).reshape(q_oc_len, sqb.shape[-1]))
            for ic_block in range(wqb.shape[0]):
                b_sl = slice(ic_block, ic_block + 1)
                # MXFP4[OCc,Kb/2] owned 4-head WqB IC-block weights streamed uninterrupted into LOCAL_OCM.
                w_blk = ax.dsl.load(wqb[b_sl, q_cols, :]).reshape(q_oc_len, wqb.shape[-1])
                qb_panels.append((slice(ic_block * ic_tile, (ic_block + 1) * ic_tile), w_blk, s_blks[ic_block]))
        else:
            # MXFP4[OCc,Q/2] owned 4-head WqB weights streamed into LOCAL_OCM.
            w_blk = ax.dsl.load(wqb[q_cols])
            # E8M0[OCc,Q/32] owned 4-head WqB scales streamed into LOCAL_OCM.
            s_blk = ax.dsl.load(sqb[q_cols])
            qb_panels.append((slice(0, q_dim), w_blk, s_blk))

        pair_row = slice(pair, pair + 1)
        # BF16[D] compressor RMSNorm weights.
        nc_ocm = ax.dsl.load(nc)
        # MXFP4[I,D/2] index key projection weights.
        wk_ocm = ax.dsl.load(wk)
        # E8M0[I,D/32] index key projection scales.
        sk_ocm = ax.dsl.load(sk)
        # BF16[I] index key RMSNorm weights.
        nk_ocm = ax.dsl.load(nk)
        # FP32[Bc,1,P,1] per-request compressed rotary cosines for owned pair slice.
        co_all = ax.dsl.load(ccos[b_comp_sl, pair_row, :]).reshape(b_comp_len, 1, -1, 1)
        # FP32[Bc,1,P,1] per-request compressed rotary sines for owned pair slice.
        sn_raw_all = ax.dsl.load(csin[b_comp_sl, pair_row, :]).reshape(b_comp_len, 1, -1, 1)
        publish(wait_for=meta_pub)

        # Batched pair compression across all b_comp_len owned requests (zero range loops, 1x linear/norm/rope/quant).
        slots_src_mb = sh_slots if shocm_slots_mb else slots_1d
        new_kp = ax.dsl.create_tensor((pair_count, batch, index_dim // 2), ax.uint8, ax.MemoryType.SHARED_OCM)
        new_ks = ax.dsl.create_tensor((pair_count, batch, index_dim // 32), ax.uint8, ax.MemoryType.SHARED_OCM)
        pair_idx_own = sh_pair_indices[:, pair_row, :].reshape(batch, 2)
        pair_pos_2d = sh_positions[p_pair * m : (p_pair + 1) * m].reshape(batch, m_req)
        if m_req == 1:
            pair_pos_all = pair_pos_2d.reshape(batch)
        else:
            # I32[B] contiguous first pair token position per request via min across m_req.
            pair_pos_all = ax.dsl.min(pair_pos_2d, dim=-1)
        # FP32[Bc,1,P,2] signed compressed rotary sines across owned request slice.
        sn_all = ax.dsl.mul(sn_raw_all, ROPE_SIGNS, output_dtype=ax.fp32)
        v0_parts, g0_parts, v1_parts, g1_parts = [], [], [], []
        for b_i in range(b_comp_start, b_comp_stop):
            rec_parts = [sh_carry[b_i : b_i + 1]]
            for p in range(4):
                rec_parts.append(records[p * m + b_i * m_req : p * m + (b_i + 1) * m_req])
            # FP32[1+T_req,2,D] chronological records for request b_i.
            req_recs = ax.dsl.concat(*rec_parts, dim=0)
            # FP32[2,2,D] completing pair raw records for request b_i.
            pr_raw = ax.dsl.index_select(req_recs, pair_idx_own[b_i : b_i + 1].reshape(2), dim=0)
            v0_parts.append(pr_raw[:1, :1].reshape(1, dim))
            g0_parts.append(pr_raw[:1, 1:].reshape(1, dim))
            v1_parts.append(pr_raw[1:, :1].reshape(1, dim))
            g1_parts.append(pr_raw[1:, 1:].reshape(1, dim))
        # FP32[Bc,D] batched first-token compressor values across owned requests.
        v0_bat = ax.dsl.concat(*v0_parts, dim=0)
        # FP32[Bc,D] batched first-token compressor gates across owned requests.
        g0_bat = ax.dsl.concat(*g0_parts, dim=0)
        # FP32[Bc,D] batched second-token compressor values across owned requests.
        v1_bat = ax.dsl.concat(*v1_parts, dim=0)
        # FP32[Bc,D] batched second-token compressor gates across owned requests.
        g1_bat = ax.dsl.concat(*g1_parts, dim=0)
        paired_bat = compress_pair(v0_bat, g0_bat, v1_bat, g1_bat)
        comp_bat = rmsnorm(paired_bat, nc_ocm, INV_KV_WIDTH, EPSILON)
        key_bat = linear(comp_bat, wk_ocm, sk_ocm, output_dtype=ax.bf16)
        key_bat = rmsnorm(key_bat, nk_ocm, INV_INDEX_WIDTH, EPSILON)
        rope(key_bat, co_all, sn_all, r=key_bat)
        rope(comp_bat, co_all, sn_all, r=comp_bat)
        # U8[Bc,I/2] packed MXFP4 index keys and U8[Bc,I/32] E8M0 scales.
        packed_idx_bat, idx_step_bat = ax.dsl.quantize(key_bat, format=ax.mxfp4)
        # U8[Bc,I/2] newly compressed index keys staged into SHARED_OCM.
        ax.dsl.add(
            packed_idx_bat.view(ax.uint8), ZERO_U8, r=new_kp[pair_row, b_comp_sl].reshape(b_comp_len, index_dim // 2)
        )
        # U8[Bc,I/32] newly compressed index scales staged into SHARED_OCM.
        ax.dsl.add(
            idx_step_bat.view(ax.uint8), ZERO_U8, r=new_ks[pair_row, b_comp_sl].reshape(b_comp_len, index_dim // 32)
        )
        # U8[Bc,D/2] NVFP4 main key payload and E4M3[Bc,D/16] scales.
        packed_main_bat, main_step_bat = ax.dsl.quantize(comp_bat, format=ax.nvfp4)
        # I32[Bc] logical compressed pair positions across owned requests.
        logical_pair_bat = ax.dsl.div(
            pair_pos_all[b_comp_sl], TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1
        )
        # I32[Bc] request-shifted flat slot offsets across owned requests.
        flat_pair_bat = ax.dsl.add(logical_pair_bat, COMP_SLOT_BASE)
        # I32[Bc] destination physical slots for all owned requests.
        dest_slot_bat = ax.dsl.index_select(slots_src_mb, flat_pair_bat, dim=0)
        main_out_bat = packed_main_bat.view(ax.uint8) if main.dtype == ax.uint8 else packed_main_bat
        idx_out_bat = packed_idx_bat.view(ax.uint8) if index.dtype == ax.uint8 else packed_idx_bat
        idx_sc_out_bat = idx_step_bat.view(ax.uint8) if index_scale.dtype == ax.uint8 else idx_step_bat
        # U8[P,D/2] updated main key cache committed in one batched scatter.
        ax.dsl.select_scatter(main_out_bat, dest_slot_bat, dim=0, r=main.view(ax.uint8))
        # E4M3[P,D/16] updated main key scales committed in one batched scatter.
        ax.dsl.select_scatter(main_step_bat, dest_slot_bat, dim=0, r=main_scale)
        # U8[P,I/2] updated index key cache committed in one batched scatter.
        ax.dsl.select_scatter(idx_out_bat, dest_slot_bat, dim=0, r=index)
        # U8[P,I/32] updated index key scales committed in one batched scatter.
        ax.dsl.select_scatter(idx_sc_out_bat, dest_slot_bat, dim=0, r=index_scale)

        qr_shared = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        # FP32[T,1,P,2] signed forward rotary sines.
        signed_sine = ax.dsl.mul(sh_sin, ROPE_SIGNS, output_dtype=ax.fp32)
        # FP32[T,1,P,2] signed inverse rotary sines.
        inverse_sine = ax.dsl.mul(sh_sin, ROPE_INV_SIGNS, output_dtype=ax.fp32)
        q_local = ax.dsl.create_tensor((rows, local_heads * dim), ax.bf16)
        qb_oc_tile = 512 if q_oc_len >= 2048 else 256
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

        # Load attention metadata, peer SWA/IQ/HS/HI packets, and store verify_carry during WqB CONV.
        sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
        sh_swa_pages = ax.dsl.create_tensor((rows, kv_rows), swa_page_indices.dtype, ax.MemoryType.SHARED_OCM)
        sh_swa_lens = ax.dsl.create_tensor((rows,), swa_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
        sh_sw = ax.dsl.create_tensor((rows, dim), cache_fp8.dtype, ax.MemoryType.SHARED_OCM)
        sh_ss = ax.dsl.create_tensor((rows, dim // 32), ax.uint8, ax.MemoryType.SHARED_OCM)
        pub_qr = [qr_shared, new_kp, new_ks, main, main_scale, sh_sinks, sh_swa_pages, sh_swa_lens, sh_sw, sh_ss]
        if core == 0:
            # BF16[Hr] rank attention sink logits loaded once by Core 0 into SHARED_OCM.
            load_sink_bf16(sink, r=sh_sinks)
        elif core == 2:
            # I32[T,128] paged SWA physical slot IDs loaded in one burst by Core 2.
            ax.dsl.load(swa_page_indices[:, :kv_rows], r=sh_swa_pages)
            # I32[T] valid SWA window lengths loaded once by Core 2.
            ax.dsl.load(swa_topk_lengths, r=sh_swa_lens)
        if valid_lengths is not None:
            sh_valid_lens = ax.dsl.create_tensor((rows,), valid_lengths.dtype, ax.MemoryType.SHARED_OCM)
            pub_qr.append(sh_valid_lens)
            if core == 0:
                # I32[T] host-bounded visible compressed lengths loaded once by Core 0.
                ax.dsl.load(valid_lengths, r=sh_valid_lens)
        if extra_topk_lengths is not None:
            sh_extra_lens = ax.dsl.create_tensor((rows,), extra_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
            pub_qr.append(sh_extra_lens)
            if core == 1:
                # I32[T] active Top-K prefix lengths loaded once by Core 1.
                ax.dsl.load(extra_topk_lengths, r=sh_extra_lens)
        # FP32[M,2,D] staged verification carry stored on WDMA concurrently with WqB CONV.
        ax.dsl.store(raw_dest, r=verify_carry[seg])
        # U8[M*(D+D/32)] peer SWA payload and scales unpacked into LOCAL_OCM in one burst.
        sw_pkt = ax.dsl.load(cache_u8[packet_row, : sw_bytes + ss_bytes]).reshape(-1)
        sw = sw_pkt[:sw_bytes].view(cache_fp8.dtype).reshape(m, dim)
        ss = sw_pkt[sw_bytes:].reshape(m, dim // 32)
        # U8[M,D] peer SWA payload staged into SHARED_OCM for request-level reuse.
        ax.dsl.add(sw.view(ax.uint8), ZERO_U8, r=sh_sw.view(ax.uint8)[seg])
        # U8[M,D/32] peer SWA scales staged into SHARED_OCM for request-level reuse.
        ax.dsl.add(ss, ZERO_U8, r=sh_ss[seg])
        # U8[B_iq] contiguous peer MXFP4 index query payload and E8M0 scales unpacked during WqB CONV.
        peer_iq_bytes = ax.dsl.load(cache_u8[packet_row, iqp_byte_off : iqs_byte_off + iqs_bytes]).reshape(-1)
        peer_iqp = peer_iq_bytes[:iqp_bytes].reshape(batch, m_req, index_heads, index_dim // 2)
        peer_iqs = peer_iq_bytes[iqp_bytes:].reshape(batch, m_req, index_heads, index_dim // 32)
        if index_heads % 8 == 0 and top_k % 8 == 0:
            pkt_w0 = iw_byte_off // 4
            pkt_w1 = hi_byte_off // 4 + m * top_k
            # FP32[W_pkt] contiguous (iw, hs, hi) 32-bit packet words unpacked in one burst.
            pkt_words = ax.dsl.load(cache_fp32[packet_row, pkt_w0:pkt_w1]).reshape(-1)
            iw_n = m * index_heads
            hs_n = m * top_k
            peer_iw = pkt_words[:iw_n].reshape(batch, m_req, index_heads, 1)
            peer_hs = pkt_words[iw_n : iw_n + hs_n].reshape(m, top_k)
            peer_hi = pkt_words[iw_n + hs_n :].view(ax.int32).reshape(m, top_k)
        else:
            # FP32[B,m_req,H_idx,1] peer index head weights unpacked during WqB CONV.
            peer_iw = ax.dsl.load(cache_fp32[packet_row, iw_byte_off // 4 : hs_byte_off // 4]).reshape(
                batch, m_req, index_heads, 1
            )
            # FP32[M,K] peer historical Top-K scores unpacked during WqB CONV.
            peer_hs = ax.dsl.load(cache_fp32[packet_row, hs_byte_off // 4 : hi_byte_off // 4]).reshape(m, top_k)
            # I32[M,K] peer historical Top-K logical IDs unpacked during WqB CONV.
            peer_hi = (
                ax.dsl.load(cache_fp32[packet_row, hi_byte_off // 4 : hi_byte_off // 4 + m * top_k])
                .view(ax.int32)
                .reshape(m, top_k)
            )
        publish(*pub_qr)

        # Unrolled per-request new-pair scoring + single batched tail tournament & ascending sort (zero range loops).
        peer_positions = sh_positions[seg]
        # I32[M] causal uncompressed token counts for peer c's queries.
        peer_live = ax.dsl.add(peer_positions, ONE_I32)
        # I32[M] causal compressed pair counts for peer c's queries.
        peer_live = ax.dsl.div(peer_live, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        if valid_lengths is not None:
            # I32[M] host-bounded visible compressed pair counts.
            peer_live = ax.dsl.minimum(peer_live, sh_valid_lens[seg])
        # I32[M] visible pair counts bounded by slot capacity.
        peer_live = ax.dsl.minimum(peer_live, SLOT_CAPACITY)
        first_pos_2d = sh_positions[:m].reshape(batch, m_req)
        if m_req == 1:
            first_pos_all = first_pos_2d.reshape(batch)
        else:
            # I32[B] contiguous first step position per request via min across m_req.
            first_pos_all = ax.dsl.min(first_pos_2d, dim=-1)
        # I32[B] first new compressed pair logical ID for every request.
        hist_base_all = ax.dsl.div(
            first_pos_all, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1
        )

        masked_new_parts = []
        new_ids_rep_parts = []
        for b_i in range(batch):
            b_kp = new_kp[:, b_i : b_i + 1, :].reshape(pair_count, index_dim // 2)
            b_ks = new_ks[:, b_i : b_i + 1, :].reshape(pair_count, index_dim // 32)
            # BF16[m_req,H_idx,I] decoded peer index queries for request b_i.
            b_iq = ax.dsl.dequantize(
                peer_iqp[b_i : b_i + 1].reshape(m_req, index_heads, index_dim // 2).view(datatype.mxfp4_x2),
                peer_iqs[b_i : b_i + 1].reshape(m_req, index_heads, index_dim // 32).view(ax.mxe8m0),
                format=ax.mxfp4,
            )
            new_dot = linear(
                b_iq.reshape(m_req * index_heads, index_dim),
                b_kp.view(datatype.mxfp4_x2),
                b_ks.view(ax.mxe8m0),
                output_dtype=ax.fp32,
            )
            # FP32[m_req,H_idx,Pc] ReLU-activated per-head scores on new pairs.
            new_rect = ax.dsl.maximum(new_dot.reshape(m_req, index_heads, pair_count), ZERO_F32)
            # FP32[m_req,H_idx,Pc] head-weighted scores on new pairs.
            new_weighted = ax.dsl.mul(new_rect, peer_iw[b_i : b_i + 1].reshape(m_req, index_heads, 1))
            # FP32[m_req,Pc] summed new-pair scores across index heads.
            new_scores_b = ax.dsl.sum(new_weighted, dim=1, output_dtype=ax.fp32)
            hb_b = hist_base_all[b_i : b_i + 1]
            # I32[1,Pc] logical IDs of request b_i's newly completed compressed pairs.
            b_new_ids = ax.dsl.add(PAIR_OFFSETS, hb_b).reshape(1, pair_count)
            b_live = peer_live[b_i * m_req : (b_i + 1) * m_req].reshape(m_req, 1)
            # U8[m_req,Pc] saturated causal distance for new pairs.
            upper = ax.dsl.sub(b_live, b_new_ids, output_dtype=ax.uint8)
            # U8[m_req,Pc] causal new-pair visibility mask.
            new_keep = ax.dsl.minimum(upper, ONE_U8)
            # FP32[m_req,Pc] causally masked new-pair scores.
            masked_new_parts.append(ax.dsl.where(new_keep, new_scores_b, INDEX_MASK))
            for _ in range(m_req):
                new_ids_rep_parts.append(b_new_ids)
        # FP32[M,Pc] causally masked new-pair scores across all M owned queries.
        masked_new_all = ax.dsl.concat(*masked_new_parts, dim=0)
        # I32[M,Pc] per-query new-pair logical IDs across all M owned queries.
        new_ids_all = ax.dsl.concat(*new_ids_rep_parts, dim=0)

        if top_k > pair_count:
            keep_k = top_k - pair_count
            # FP32[M,2*Pc] batched tail tournament scores combining weakest Pc history and Pc new pairs.
            cand_tail = ax.dsl.concat(peer_hs[:, keep_k:], masked_new_all, dim=-1)
            # FP32[M,Pc] winning tail scores and I32[M,Pc] tail tournament offsets (k=Pc instead of 512).
            tail_scores, tail_order = ax.dsl.topk(cand_tail, k=pair_count)
            # I32[M,2*Pc] combined tail historical IDs and new-pair logical IDs.
            tail_ids_all = ax.dsl.concat(peer_hi[:, keep_k:], new_ids_all, dim=-1)
            tail_best = ax.dsl.create_tensor((m, pair_count), ax.int32)
            for j in range(m):
                j_sl = slice(j, j + 1)
                # I32[1,Pc] winning tail logical pair IDs for query j.
                ax.dsl.index_select(tail_ids_all[j_sl].reshape(-1), tail_order[j_sl], dim=0, r=tail_best[j_sl])
            # BF16[M,Pc] non-zero tail score-bit difference against -inf.
            tail_delta = ax.dsl.sub(tail_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
            # BF16[M,Pc] unit-clamped tail difference.
            tail_unit = ax.dsl.clip(tail_delta, min=-1, max=1)
            # U8[M,Pc] finite tail winner flags.
            tail_valid = ax.dsl.mul(tail_unit, tail_unit, output_dtype=ax.uint8)
            # I32[M,Pc] tail winner IDs with invalid entries set to -1.
            tail_padded = ax.dsl.where(tail_valid, tail_best, NEG_ONE_I32)
            # I32[M,K] all K merged winner IDs with -1 padding.
            padded_ids = ax.dsl.concat(peer_hi[:, :keep_k], tail_padded, dim=-1)
            # I32[M,K] negative-ID indicator (-1 for padded entries, 0 for valid IDs).
            pad_neg = ax.dsl.clip(padded_ids, min=-1, max=0)
            # U8[M,K] finite-winner validity flags across all K entries.
            valid_pick = ax.dsl.add(pad_neg, ONE_I32, output_dtype=ax.uint8)
        else:
            # FP32[M,K+Pc] combined historical Top-K and new-pair scores.
            cand_s = ax.dsl.concat(peer_hs, masked_new_all, dim=-1)
            # FP32[M,K] merged Top-K scores and I32[M,K] winner offsets.
            top_scores, order = ax.dsl.topk(cand_s, k=top_k)
            # I32[M,K+Pc] combined historical Top-K and new-pair logical IDs.
            cand_i_all = ax.dsl.concat(peer_hi, new_ids_all, dim=-1)
            best = ax.dsl.create_tensor((m, top_k), ax.int32)
            for j in range(m):
                j_sl = slice(j, j + 1)
                # I32[1,K] merged Top-K logical pair IDs for query j.
                ax.dsl.index_select(cand_i_all[j_sl].reshape(-1), order[j_sl], dim=0, r=best[j_sl])
            # BF16[M,K] non-zero score-bit difference against -inf.
            delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
            # BF16[M,K] unit-clamped difference.
            unit = ax.dsl.clip(delta, min=-1, max=1)
            # U8[M,K] finite-winner validity flags.
            valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
            # I32[M,K] winner IDs with invalid entries set to -1.
            padded_ids = ax.dsl.where(valid_pick, best, NEG_ONE_I32)

        # FP32[M,K] negated IDs in FP32 for cast-free ascending Top-K sort.
        reverse_keys = ax.dsl.sub(ZERO_F32, padded_ids, output_dtype=ax.fp32)
        # FP32[M,K] FP32 sort keys placing invalid entries last.
        sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD_F32)
        # FP32[M,K] sorted keys and I32[M,K] ascending permutation indices across all M rows.
        _, sort_order = ax.dsl.topk(sort_keys, k=top_k)
        picks = ax.dsl.create_tensor((m, top_k), ax.int32)
        for j in range(m):
            j_sl = slice(j, j + 1)
            # I32[1,K] ascending logical pair IDs with -1 padding last.
            ax.dsl.index_select(padded_ids[j_sl].reshape(-1), sort_order[j_sl], dim=0, r=picks[j_sl])
        if selected is not None:
            # I32[M,K] selected logical IDs stored to DDR overlapped with attention.
            ax.dsl.store(picks, r=selected[seg])
        sh_sel = ax.dsl.create_tensor((rows, top_k), ax.int32, ax.MemoryType.SHARED_OCM)
        if paged_sel:
            # I32[M,K] negative-ID indicator for padded Top-K lanes.
            pick_clip = ax.dsl.clip(picks, min=-1, max=0)
            # U8[M,K] valid selection mask.
            keep_sel = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
            # I32[M,K] address-safe logical IDs.
            safe_sel = ax.dsl.mul(picks, keep_sel, output_dtype=ax.int32)
            # I32[M,K] request-shifted flat slot offsets.
            safe_flat = ax.dsl.add(safe_sel, REQ_SLOT_BASE.reshape(m, 1))
            # I32[M,K] mapped physical KV slots gathered from slots_src_mb.
            physical = ax.dsl.index_select(slots_src_mb, safe_flat.reshape(-1), dim=0).reshape(m, top_k)
            # I32[M,K] physical slots with -1 padding.
            own_sel = ax.dsl.where(keep_sel, physical, NEG_ONE_I32)
            # I32[M,K] selected physical KV slots stored to DDR overlapped with attention.
            ax.dsl.store(own_sel, r=selected_slots[seg])
            # I32[M,K] selected physical slots staged into SHARED_OCM.
            ax.dsl.add(own_sel, ZERO_I32, r=sh_sel[seg])
        else:
            # I32[M,K] selected logical IDs staged into SHARED_OCM.
            ax.dsl.add(picks, ZERO_I32, r=sh_sel[seg])

        publish(sh_sel)

        if batch == 2:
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
                # E4M3[127,D] unique historical SWA payload gathered ONCE for request hb via vector tensor descriptor.
                swa_desc.load((safe_hist, 0), r=sh_hist_pay[hb : hb + 1].reshape(history_size, dim))
                # U8[127,D/32] unique historical SWA scales gathered ONCE for request hb via vector tensor descriptor.
                swa_scale_desc.load((safe_hist, 0), r=sh_hist_sc[hb : hb + 1].reshape(history_size, dim // 32))
            publish(sh_hist_pay, sh_hist_sc, sh_hist_mask)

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
                    # I32[1] causal uncompressed token count.
                    length = ax.dsl.add(sh_positions[g_row], ONE_I32)
                    # I32[1] causal compressed pair count.
                    length = ax.dsl.div(length, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
                    if valid_lengths is not None:
                        # I32[1] host-bounded visible compressed length.
                        length = ax.dsl.minimum(length, sh_valid_lens[g_row])
                    # I32[1] visible pair count bounded by slot capacity.
                    length = ax.dsl.minimum(length, SLOT_CAPACITY)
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
                    if b_i > 0:
                        # I32[K] request-shifted flat slot table offsets.
                        safe = ax.dsl.add(safe, REQ_SLOT_BASE[b_i * m_req : b_i * m_req + 1])
                    # I32[K] mapped physical main KV slots.
                    phys = ax.dsl.index_select(slots_src_mb, safe, dim=0)
                # BF16[1,K] invalid compressed key flags.
                m_drop = ax.dsl.sub(ONE_U8, extra_mask.reshape(1, top_k), output_dtype=ax.bf16)
                # BF16[1,K] additive compressed key mask bias.
                m_bias = ax.dsl.mul(m_drop, MASKED_LOGIT)
                b_toks.append((ti_l, t_step, g_idx, g_row, phys, extra_mask, m_bias))
            req_tokens.append((b_i, b_toks))

        # Double-buffered 3-stage pipeline + once-per-request transposed SWA keys.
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
        # U8[K,D/2] 1-ahead prefetched NVFP4 main payload for initial query via vector tensor descriptor.
        main_desc.load((first_phys, 0), r=m_pay_bufs[0])
        # E4M3[K,D/16] 1-ahead prefetched NVFP4 main scales for initial query via vector tensor descriptor.
        main_scale_desc.load((first_phys, 0), r=m_sc_bufs[0])

        tok_seq = 0
        woa_panels = []
        wob_a_rows, wob_b_rows = (1024, 256) if rows >= 64 else (640, 640)
        for req_idx, (b_i, b_toks) in enumerate(req_tokens):
            n_tok = len(b_toks)
            if batch >= 4:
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
                # E4M3[127,D] unique historical SWA payload gathered ONCE per request via vector tensor descriptor.
                swa_desc.load((safe_hist, 0), r=win_pay[:history_size])
                # U8[127,D/32] unique historical SWA scales gathered ONCE per request via vector tensor descriptor.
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
                    # U8[K,D/2] 1-ahead gathered NVFP4 main payload for next query via vector tensor descriptor.
                    main_desc.load((n_phys, 0), r=m_pay_bufs[next_slot])
                    # E4M3[K,D/16] 1-ahead gathered NVFP4 main scales for next query via vector tensor descriptor.
                    main_scale_desc.load((n_phys, 0), r=m_sc_bufs[next_slot])
                elif has_next_req:
                    n_phys = req_tokens[req_idx + 1][1][0][4]
                    # U8[K,D/2] 1-ahead gathered NVFP4 main payload for next request via vector tensor descriptor.
                    main_desc.load((n_phys, 0), r=m_pay_bufs[next_slot])
                    # E4M3[K,D/16] 1-ahead gathered NVFP4 main scales for next request via vector tensor descriptor.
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

    rev_h_np = np.arange(126 - h.start, 126 - h.stop, -1, dtype=np.int32)
    cur_off = 144
    if batch == 1:
        off_rev_h = cur_off
        cur_off += ((len(rev_h_np) + 7) // 8) * 8
        off_rev_w = cur_off
        cur_off += ((kv_rows + 7) // 8) * 8
    if owns_pair and batch == 1 and m == 1:
        off_rec_ids = cur_off
        cur_off += (((1 + rows) + 7) // 8) * 8
    off_pair_offs = cur_off
    cur_off += ((pair_count + 7) // 8) * 8
    off_win = cur_off
    cur_off += ((kv_rows + 7) // 8) * 8
    if extra_topk_lengths is not None:
        off_extra = cur_off
        cur_off += ((top_k + 7) // 8) * 8
    if batch > 1:
        off_req_slot = cur_off
        cur_off += ((m + 7) // 8) * 8
        off_b_loop = cur_off
        cur_off += 40

    c_i32_np = np.zeros(cur_off, dtype=np.int32)
    c_i32_np[0] = 0
    c_i32_np[8] = 1
    c_i32_np[16] = -1
    c_i32_np[24] = np.array([2.0], dtype=np.float32).view(np.int32)[0]
    c_i32_np[32] = np.array([dim**-0.5], dtype=np.float32).view(np.int32)[0]
    c_i32_np[40:42] = ROPE_FORWARD_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[48:50] = ROPE_INVERSE_SIGNS.astype(np.float32).reshape(-1).view(np.int32)
    c_i32_np[56] = np.array([-(1 << 24)], dtype=np.float32).view(np.int32)[0]
    c_i32_np[64] = np.array([-np.inf], dtype=np.float32).view(np.int32)[0]
    c_i32_np[72] = capacity
    if batch == 1:
        c_i32_np[off_rev_h : off_rev_h + len(rev_h_np)] = rev_h_np
        c_i32_np[off_rev_w : off_rev_w + kv_rows] = np.arange(kv_rows - 1, -1, -1, dtype=np.int32)
    if owns_pair:
        c_i32_np[112] = np.array([1e-20], dtype=np.float32).view(np.int32)[0]
        c_i32_np[120] = np.array([1 / dim], dtype=np.float32).view(np.int32)[0]
        c_i32_np[128] = np.array([1 / index_dim], dtype=np.float32).view(np.int32)[0]
        if batch == 1 and m == 1:
            c_i32_np[off_rec_ids : off_rec_ids + 1 + rows] = np.arange(1 + rows, dtype=np.int32)
    c_i32_np[off_pair_offs : off_pair_offs + pair_count] = np.arange(pair_count, dtype=np.int32)
    c_i32_np[off_win : off_win + kv_rows] = np.arange(kv_rows, dtype=np.int32)
    if extra_topk_lengths is not None:
        c_i32_np[off_extra : off_extra + top_k] = np.arange(top_k, dtype=np.int32)
    if batch > 1:
        c_i32_np[off_req_slot : off_req_slot + m] = np.repeat(np.arange(batch, dtype=np.int32) * capacity, m_req)
        c_i32_np[off_b_loop] = batch
        c_i32_np[off_b_loop + 8] = m
        c_i32_np[off_b_loop + 16] = m_req
        c_i32_np[off_b_loop + 24] = b_comp_start
        c_i32_np[off_b_loop + 32] = b_comp_len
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
    ZERO_F32 = ZERO_I32.view(ax.fp32)
    ONE_I32 = CONST_I32[8:9]
    NEG_ONE_I32 = CONST_I32[16:17]
    TWO_F32 = CONST_I32[24:25].view(ax.fp32)
    QUERY_SCALE = CONST_I32[32:33].view(ax.fp32)
    ROPE_SIGNS = CONST_I32[40:42].view(ax.fp32).reshape(1, 1, 1, 2)
    ROPE_INV_SIGNS = CONST_I32[48:50].view(ax.fp32).reshape(1, 1, 1, 2)
    SORT_PAD_F32 = CONST_I32[56:57].view(ax.fp32)
    INDEX_MASK_BITS = CONST_I32[64:65]
    INDEX_MASK = INDEX_MASK_BITS.view(ax.fp32)
    SLOT_CAPACITY = CONST_I32[72:73]
    if batch == 1:
        ZERO_BF16 = CONST_BF16[0:1].view(ax.bf16)
        REV_HIST_SLICE = CONST_I32[off_rev_h : off_rev_h + len(rev_h_np)]
        REV_WIN_ORDER = CONST_I32[off_rev_w : off_rev_w + kv_rows]
    MASKED_LOGIT = CONST_BF16[16:17].view(ax.bf16)
    if owns_pair:
        EPSILON = CONST_I32[112:113].view(ax.fp32)
        INV_KV_WIDTH = CONST_I32[120:121].view(ax.fp32)
        INV_INDEX_WIDTH = CONST_I32[128:129].view(ax.fp32)
        if batch == 1 and m == 1:
            REC_IDS = CONST_I32[off_rec_ids : off_rec_ids + 1 + rows].reshape(1, 1 + rows, 1)
    if batch > 1:
        REQ_SLOT_BASE = CONST_I32[off_req_slot : off_req_slot + m]
        BATCH_LIMIT = CONST_I32[off_b_loop : off_b_loop + 1]
        M_LIMIT = CONST_I32[off_b_loop + 8 : off_b_loop + 9]
        M_REQ_I32 = CONST_I32[off_b_loop + 16 : off_b_loop + 17]
        B_COMP_START = CONST_I32[off_b_loop + 24 : off_b_loop + 25]
        B_COMP_LEN = CONST_I32[off_b_loop + 32 : off_b_loop + 33]
    PAIR_OFFSETS = CONST_I32[off_pair_offs : off_pair_offs + pair_count]
    WINDOW_OFFSETS = CONST_I32[off_win : off_win + kv_rows]
    if extra_topk_lengths is not None:
        EXTRA_OFFSETS = CONST_I32[off_extra : off_extra + top_k]

    q_shared = ax.dsl.create_tensor((rows, q_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    # BF16[M,Q] peer normalized query latents loaded into SHARED_OCM first so WqB starts without delay.
    ax.dsl.load(
        cache_bf16[packet_row, q_byte_off // 2 : q_byte_off // 2 + m * q_dim].reshape(m, q_dim), r=q_shared[seg]
    )
    if batch == 1:
        records = ax.dsl.create_tensor((1 + rows, 2, dim), ax.fp32, ax.MemoryType.SHARED_OCM)
        raw_dest = records[1 + seg.start : 1 + seg.stop]
    else:
        records = ax.dsl.create_tensor((rows, 2, dim), ax.fp32, ax.MemoryType.SHARED_OCM)
        sh_carry = ax.dsl.create_tensor((batch, 2, dim), ax.fp32, ax.MemoryType.SHARED_OCM)
        raw_dest = records[seg]
    # FP32[M,2,D] peer raw value/gate records loaded into SHARED_OCM.
    ax.dsl.load(
        cache_fp32[packet_row, raw_byte_off // 4 : raw_byte_off // 4 + m * 2 * dim].reshape(m, 2, dim),
        r=raw_dest,
    )
    sh_sinks = ax.dsl.create_tensor((heads_r,), ax.bf16, ax.MemoryType.SHARED_OCM)
    sh_positions = ax.dsl.create_tensor((rows,), positions.dtype, ax.MemoryType.SHARED_OCM)
    sh_cos = ax.dsl.create_tensor((rows, 1, cos.shape[-1], 1), cos.dtype, ax.MemoryType.SHARED_OCM)
    sh_sin = ax.dsl.create_tensor((rows, 1, sin.shape[-1], 1), sin.dtype, ax.MemoryType.SHARED_OCM)
    sh_pair_indices = ax.dsl.create_tensor(pair_indices.shape, pair_indices.dtype, ax.MemoryType.SHARED_OCM)
    early_list = [q_shared, records, sh_sinks, sh_positions, sh_cos, sh_sin, sh_pair_indices]
    if batch > 1:
        early_list.append(sh_carry)
    if core == 0:
        if batch == 1:
            # FP32[1,2,D] preceding carry record loaded at row 0 of SHARED_OCM.
            ax.dsl.load(carry.reshape(1, 2, dim), r=records[:1])
        else:
            # FP32[B,2,D] per-request preceding carry records loaded into SHARED_OCM.
            ax.dsl.load(carry, r=sh_carry)
        # BF16[Hr] rank attention sink logits loaded once by Core 0 into SHARED_OCM.
        load_sink_bf16(sink, r=sh_sinks)
        # I32[T] step positions loaded once by Core 0 into SHARED_OCM.
        ax.dsl.load(positions, r=sh_positions)
    elif core == 1:
        # FP32[T,1,P,1] rotary cosines loaded once by Core 1 into SHARED_OCM.
        ax.dsl.load(cos.reshape(rows, 1, -1, 1), r=sh_cos)
        # FP32[T,1,P,1] rotary sines loaded once by Core 1 into SHARED_OCM.
        ax.dsl.load(sin.reshape(rows, 1, -1, 1), r=sh_sin)
    elif core == 3:
        # I32[pair_shape] pair record indices loaded once by Core 3 into SHARED_OCM.
        ax.dsl.load(pair_indices, r=sh_pair_indices)
    if valid_lengths is not None:
        sh_valid_lens = ax.dsl.create_tensor((rows,), valid_lengths.dtype, ax.MemoryType.SHARED_OCM)
        early_list.append(sh_valid_lens)
        if core == 2:
            # I32[T] host-bounded visible compressed lengths loaded once by Core 2.
            ax.dsl.load(valid_lengths, r=sh_valid_lens)
    if extra_topk_lengths is not None:
        sh_extra_lens = ax.dsl.create_tensor((rows,), extra_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
        early_list.append(sh_extra_lens)
        if core == 3:
            # I32[T] active Top-K prefix lengths loaded once by Core 3.
            ax.dsl.load(extra_topk_lengths, r=sh_extra_lens)
    sh_swa_pages = ax.dsl.create_tensor((rows, kv_rows), swa_page_indices.dtype, ax.MemoryType.SHARED_OCM)
    sh_swa_lens = ax.dsl.create_tensor((rows,), swa_topk_lengths.dtype, ax.MemoryType.SHARED_OCM)
    early_list.extend((sh_swa_pages, sh_swa_lens))
    if core == 2:
        # I32[T,128] paged SWA physical slot IDs loaded in one contiguous burst by Core 2.
        ax.dsl.load(swa_page_indices[:, :kv_rows], r=sh_swa_pages)
        # I32[T] valid SWA window lengths loaded once by Core 2.
        ax.dsl.load(swa_topk_lengths, r=sh_swa_lens)
    if shocm_slots:
        slot_step = (total_slots + 3) // 4
        slot_sl = slice(core * slot_step, min((core + 1) * slot_step, total_slots))
        sh_slots = ax.dsl.create_tensor((total_slots,), ax.int32, ax.MemoryType.SHARED_OCM)
        if slot_sl.start < slot_sl.stop:
            # I32[Sc] contiguous slot-table shard preloaded into SHARED_OCM avoiding 4B DDR AxGather.
            ax.dsl.load(slots_1d[slot_sl], r=sh_slots[slot_sl])
        early_list.append(sh_slots)
    pub_early = tuple(early_list)
    publish(*pub_early, wait_for=())

    qb_panels = []
    q_oc_len = local_heads * dim
    if len(wqb.shape) == 3:
        ic_tile = q_dim // wqb.shape[0]
        s_blks = []
        for ic_block in range(wqb.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # E8M0[OCc,Kb/32] owned 4-head WqB IC-block scales preloaded ahead of uninterrupted weight streaming.
            s_blks.append(ax.dsl.load(sqb[b_sl, q_cols, :]).reshape(q_oc_len, sqb.shape[-1]))
        for ic_block in range(wqb.shape[0]):
            b_sl = slice(ic_block, ic_block + 1)
            # MXFP4[OCc,Kb/2] owned 4-head WqB IC-block weights streamed uninterrupted per panel.
            w_blk = ax.dsl.load(wqb[b_sl, q_cols, :]).reshape(q_oc_len, wqb.shape[-1])
            qb_panels.append((slice(ic_block * ic_tile, (ic_block + 1) * ic_tile), w_blk, s_blks[ic_block]))
    else:
        # MXFP4[OCc,Q/2] owned 4-head WqB weights streamed into LOCAL_OCM.
        w_blk = ax.dsl.load(wqb[q_cols])
        # E8M0[OCc,Q/32] owned 4-head WqB scales streamed into LOCAL_OCM.
        s_blk = ax.dsl.load(sqb[q_cols])
        qb_panels.append((slice(0, q_dim), w_blk, s_blk))

    if owns_pair:
        pair_row = slice(pair, pair + 1)
        # BF16[D] compressor RMSNorm weights.
        nc_ocm = ax.dsl.load(nc)
        # MXFP4[I,D/2] index key projection weights.
        wk_ocm = ax.dsl.load(wk)
        # E8M0[I,D/32] index key projection scales.
        sk_ocm = ax.dsl.load(sk)
        # BF16[I] index key RMSNorm weights.
        nk_ocm = ax.dsl.load(nk)
        if batch == 1:
            # FP32[1,1,P,1] compressed rotary cosines.
            co = ax.dsl.load(ccos[pair_row]).reshape(1, 1, -1, 1)
            # FP32[1,1,P,1] compressed rotary sines.
            sn_raw = ax.dsl.load(csin[pair_row]).reshape(1, 1, -1, 1)
        else:
            # FP32[Bc,1,P,1] per-request compressed rotary cosines for owned pair slice.
            co_all = ax.dsl.load(ccos[b_comp_sl, pair_row, :]).reshape(b_comp_len, 1, -1, 1)
            # FP32[Bc,1,P,1] per-request compressed rotary sines for owned pair slice.
            sn_raw_all = ax.dsl.load(csin[b_comp_sl, pair_row, :]).reshape(b_comp_len, 1, -1, 1)
    publish(wait_for=pub_early)
    all_sinks = sh_sinks
    all_positions = sh_positions
    first_position = all_positions[:1]
    peer_positions = all_positions[seg]
    cosine = sh_cos
    sine = sh_sin
    if valid_lengths is not None:
        peer_valid_len = sh_valid_lens[seg]
    if extra_topk_lengths is not None:
        own_extra_lens = sh_extra_lens[seg]
    own_swa_pages = sh_swa_pages[seg]
    own_swa_lens = sh_swa_lens[seg]
    if batch > 1:
        # I32[M,128] address-safe SWA physical slots prepared in 1 op.
        safe_swa_pages = ax.dsl.maximum(own_swa_pages, ZERO_I32)

    slots_src = sh_slots if shocm_slots else slots_1d
    if batch == 1:
        new_kp = ax.dsl.create_tensor((pair_count, index_dim // 2), ax.uint8, ax.MemoryType.SHARED_OCM)
        new_ks = ax.dsl.create_tensor((pair_count, index_dim // 32), ax.uint8, ax.MemoryType.SHARED_OCM)
    else:
        new_kp = ax.dsl.create_tensor((pair_count, batch, index_dim // 2), ax.uint8, ax.MemoryType.SHARED_OCM)
        new_ks = ax.dsl.create_tensor((pair_count, batch, index_dim // 32), ax.uint8, ax.MemoryType.SHARED_OCM)
    pub_comp = [new_kp, new_ks]
    if owns_pair and batch == 1:
        indices = sh_pair_indices[pair_row].reshape(2)
        if m == 1:
            # I32[2,1+T,1] row index differences against the two completing record indices.
            rec_diff = ax.dsl.sub(REC_IDS, indices.reshape(2, 1, 1))
            # I32[2,1+T,1] clamped index differences in [-1, 1].
            rec_abs = ax.dsl.clip(rec_diff, min=-1, max=1)
            # I32[2,1+T,1] non-zero indicator (0 when matched, 1 otherwise).
            rec_neq = ax.dsl.mul(rec_abs, rec_abs)
            # U8[2,1+T,1] exact record match selector mask on TENG avoiding SDMA AxGather stall.
            rec_eq = ax.dsl.sub(ONE_I32, rec_neq, output_dtype=ax.uint8)
            # FP32[2,1+T,2*D] selected pair record rows masked on TENG.
            rec_masked = ax.dsl.where(rec_eq, records.reshape(1, 1 + rows, 2 * dim), ZERO_F32)
            # FP32[2,2,D] chronological pair records gathered purely on TENG.
            paired_raw = ax.dsl.sum(rec_masked, dim=1, output_dtype=ax.fp32).reshape(2, 2, dim)
        else:
            # FP32[2,2,D] chronological pair records gathered from SHARED_OCM keeping Compute Chunk 0 compact on V8.
            paired_raw = ax.dsl.index_select(records, indices, dim=0)
        paired = compress_pair(
            paired_raw[:1, :1].reshape(1, dim),
            paired_raw[:1, 1:].reshape(1, dim),
            paired_raw[1:, :1].reshape(1, dim),
            paired_raw[1:, 1:].reshape(1, dim),
        )
        compressed = rmsnorm(paired, nc_ocm, INV_KV_WIDTH, EPSILON)
        key = linear(compressed, wk_ocm, sk_ocm, output_dtype=ax.bf16)
        key = rmsnorm(key, nk_ocm, INV_INDEX_WIDTH, EPSILON)
        # FP32[1,1,P,2] signed compressed rotary sines.
        sn = ax.dsl.mul(sn_raw, ROPE_SIGNS)
        rope(key, co, sn, r=key)
        rope(compressed, co, sn, r=compressed)
        # U8[1,I/2] packed MXFP4 index key and U8[1,I/32] E8M0 scale quantized in LOCAL_OCM.
        packed_index, index_step = ax.dsl.quantize(key, format=ax.mxfp4)
        # U8[1,I/2] newly compressed MXFP4 index key staged into SHARED_OCM on TENG.
        ax.dsl.add(packed_index.view(ax.uint8), ZERO_U8, r=new_kp[pair_row])
        # U8[1,I/32] newly compressed E8M0 index key scale staged into SHARED_OCM on TENG.
        ax.dsl.add(index_step.view(ax.uint8), ZERO_U8, r=new_ks[pair_row])
        # U8[1,D/2] NVFP4 main key payload and E4M3[1,D/16] scales quantized in LOCAL_OCM.
        packed_main, main_step = ax.dsl.quantize(compressed, format=ax.nvfp4)
        pair_pos = all_positions[2 * pair : 2 * pair + 1]
        # I32[1] logical compressed pair position.
        logical_pair = ax.dsl.div(pair_pos, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        if shocm_slots:
            # I32[1] destination physical compressed slot gathered on TENG from SHARED_OCM.
            dest_slot = ax.dsl.index_select(slots_src, logical_pair, dim=0)
        else:
            # I32[1] destination physical compressed slot loaded via single-slice dynamic_ld.
            dest_slot = ax.dsl.dynamic_ld(slots, logical_pair, dim=(0,), output_shape=(1,))
    elif owns_pair and batch > 1:
        kp_sub = new_kp[pair_row, b_comp_sl].reshape(b_comp_len, index_dim // 2)
        ks_sub = new_ks[pair_row, b_comp_sl].reshape(b_comp_len, index_dim // 32)
        pair_idx_own = sh_pair_indices[:, pair_row, :].reshape(batch, 2)
        pair_pos_all = all_positions[p_pair * m : (p_pair + 1) * m].reshape(batch, m_req)[:, :1].reshape(batch)
        # FP32[Bc,1,P,2] signed compressed rotary sines across owned request slice.
        sn_all = ax.dsl.mul(sn_raw_all, ROPE_SIGNS)
        peer_recs = [records[p * m : (p + 1) * m].reshape(batch, m_req, 2, dim) for p in range(4)]

        def compress_batch_pair(b_off, kp_acc, ks_acc):
            # I32[1] request index in [0, B).
            b_idx = ax.dsl.add(B_COMP_START, b_off)
            # FP32[1,2,D] preceding carry record for request b.
            r_carry = ax.dsl.index_select(sh_carry, b_idx, dim=0)
            rec_parts = [r_carry]
            for pr_t in peer_recs:
                # FP32[m_req,2,D] peer raw records for request b.
                rec_parts.append(ax.dsl.index_select(pr_t, b_idx, dim=0).reshape(m_req, 2, dim))
            # FP32[1+4*m_req,2,D] chronological records for request b.
            req_recs = ax.dsl.concat(*rec_parts, dim=0)
            # I32[2] pair record indices for request b.
            indices = ax.dsl.index_select(pair_idx_own, b_idx, dim=0).reshape(2)
            # FP32[2,2,D] completing pair raw records for request b.
            paired_raw = ax.dsl.index_select(req_recs, indices, dim=0)
            paired = compress_pair(
                paired_raw[:1, :1].reshape(1, dim),
                paired_raw[:1, 1:].reshape(1, dim),
                paired_raw[1:, :1].reshape(1, dim),
                paired_raw[1:, 1:].reshape(1, dim),
            )
            compressed = rmsnorm(paired, nc_ocm, INV_KV_WIDTH, EPSILON)
            key = linear(compressed, wk_ocm, sk_ocm, output_dtype=ax.bf16)
            key = rmsnorm(key, nk_ocm, INV_INDEX_WIDTH, EPSILON)
            # FP32[1,1,P,1] rotary cosines for request b's pair.
            co_b = ax.dsl.index_select(co_all, b_off, dim=0)
            # FP32[1,1,P,2] signed rotary sines for request b's pair.
            sn_b = ax.dsl.index_select(sn_all, b_off, dim=0)
            rope(key, co_b, sn_b, r=key)
            rope(compressed, co_b, sn_b, r=compressed)
            # U8[1,I/2] packed MXFP4 index key and U8[1,I/32] E8M0 scale.
            packed_index, index_step = ax.dsl.quantize(key, format=ax.mxfp4)
            # U8[Bc,I/2] newly compressed index key scattered into SHARED_OCM.
            ax.dsl.select_scatter(packed_index.view(ax.uint8), b_off, dim=0, r=kp_acc)
            # U8[Bc,I/32] newly compressed index scale scattered into SHARED_OCM.
            ax.dsl.select_scatter(index_step.view(ax.uint8), b_off, dim=0, r=ks_acc)
            # U8[1,D/2] NVFP4 main key payload and E4M3[1,D/16] scales.
            packed_main, main_step = ax.dsl.quantize(compressed, format=ax.nvfp4)
            # I32[1] first token position of this compressed pair for request b.
            pair_pos = ax.dsl.index_select(pair_pos_all, b_idx, dim=0)
            # I32[1] logical compressed pair position.
            logical_pair = ax.dsl.div(pair_pos, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            # I32[1] flat slot-table base offset for request b.
            s_base = ax.dsl.mul(b_idx, SLOT_CAPACITY)
            # I32[1] request-shifted flat slot offset.
            flat_pair = ax.dsl.add(logical_pair, s_base)
            if shocm_slots:
                # I32[1] destination physical slot gathered from SHARED_OCM.
                dest_slot = ax.dsl.index_select(slots_src, flat_pair, dim=0)
            else:
                # I32[1] destination physical slot loaded via dynamic_ld.
                dest_slot = ax.dsl.dynamic_ld(slots_1d, flat_pair, dim=(0,), output_shape=(1,))
            main_out = packed_main.view(ax.uint8) if main.dtype == ax.uint8 else packed_main
            idx_out = packed_index.view(ax.uint8) if index.dtype == ax.uint8 else packed_index
            idx_sc_out = index_step.view(ax.uint8) if index_scale.dtype == ax.uint8 else index_step
            # U8[P,D/2] updated main key cache committed for request b.
            ax.dsl.select_scatter(main_out, dest_slot, dim=0, r=main.view(ax.uint8))
            # E4M3[P,D/16] updated main key scales committed for request b.
            ax.dsl.select_scatter(main_step, dest_slot, dim=0, r=main_scale)
            # U8[P,I/2] updated index key cache committed for request b.
            ax.dsl.select_scatter(idx_out, dest_slot, dim=0, r=index)
            # U8[P,I/32] updated index key scales committed for request b.
            ax.dsl.select_scatter(idx_sc_out, dest_slot, dim=0, r=index_scale)
            return kp_acc, ks_acc

        b_comp_iter = ax.dsl.create_tensor((1,), ax.int32)
        # (U8[Bc,I/2], U8[Bc,I/32]) newly compressed index keys staged across owned requests.
        kp_sub, ks_sub = ax.dsl.range(b_comp_iter, ZERO_I32, B_COMP_LEN, ONE_I32, compress_batch_pair, kp_sub, ks_sub)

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
    pub_comp.append(qr_shared)

    # U8[M*(D+D/32)] peer SWA payload and scales unpacked into LOCAL_OCM in one contiguous SDMA burst.
    sw_pkt = ax.dsl.load(cache_u8[packet_row, : sw_bytes + ss_bytes]).reshape(-1)
    sw = sw_pkt[:sw_bytes].view(cache_fp8.dtype).reshape(m, dim)
    ss = sw_pkt[sw_bytes:].reshape(m, dim // 32)

    # U8[B_iq] contiguous peer MXFP4 index query payload and E8M0 scales unpacked in one SDMA burst.
    peer_iq_bytes = ax.dsl.load(cache_u8[packet_row, iqp_byte_off : iqs_byte_off + iqs_bytes]).reshape(-1)
    peer_iqp = peer_iq_bytes[:iqp_bytes].reshape(m, index_heads, index_dim // 2)
    peer_iqs = peer_iq_bytes[iqp_bytes:].reshape(m, index_heads, index_dim // 32)
    if index_heads % 8 == 0 and top_k % 8 == 0:
        pkt_w0 = iw_byte_off // 4
        pkt_w1 = hi_byte_off // 4 + m * top_k
        # FP32[W_pkt] contiguous (iw, hs, hi) 32-bit packet words unpacked in one single SDMA burst.
        pkt_words = ax.dsl.load(cache_fp32[packet_row, pkt_w0:pkt_w1]).reshape(-1)
        iw_n = m * index_heads
        hs_n = m * top_k
        peer_iw = pkt_words[:iw_n].reshape(m, index_heads, 1)
        peer_hs = pkt_words[iw_n : iw_n + hs_n].reshape(m, top_k)
        peer_hi = pkt_words[iw_n + hs_n :].view(ax.int32).reshape(m, top_k)
    else:
        # FP32[M,H_idx,1] peer index head weights unpacked concurrently with WqB CONV.
        peer_iw = ax.dsl.load(cache_fp32[packet_row, iw_byte_off // 4 : hs_byte_off // 4]).reshape(m, index_heads, 1)
        # FP32[M,K] peer historical Top-K scores unpacked concurrently with WqB CONV.
        peer_hs = ax.dsl.load(cache_fp32[packet_row, hs_byte_off // 4 : hi_byte_off // 4]).reshape(m, top_k)
        # I32[M,K] peer historical Top-K logical IDs unpacked via cache_fp32 avoiding __rtv_cache_i32.
        peer_hi = (
            ax.dsl.load(cache_fp32[packet_row, hi_byte_off // 4 : hi_byte_off // 4 + m * top_k])
            .view(ax.int32)
            .reshape(m, top_k)
        )

    pipelined_woa = (
        batch == 1
        and m == 2
        and wob_two_blocks
        and local_groups == 2
        and woa.shape[0] == 2 * group_width
        and group_width % 512 == 0
    )
    woa_step = 128 if woa_stride >= 256 and woa_stride % 128 == 0 else 256
    woa_slices = []
    if pipelined_woa:
        sub_w = group_width // 4
        woa_grp_scales = []
        for group in range(2):
            g_base = group * group_width + core * sub_w
            woa_grp_scales.append((g_base, slice(g_base, g_base + sub_w)))
            for left in range(g_base, g_base + sub_w, 128):
                woa_slices.append((group, slice(left, left + 128)))
    else:
        for group in range(group_begin, group_end):
            start = max(own_start, group * group_width)
            stop = min(own_stop, (group + 1) * group_width)
            for left in range(start, stop, woa_step):
                woa_slices.append((group, slice(left, min(left + woa_step, stop))))
    woa_blocks = []
    n_pre_woa = (
        0 if (pipelined_woa or batch > 1) else min(len(woa_slices), (2 if m == 2 else 1) if woa_step == 128 else 1)
    )
    if batch == 1 and not pipelined_woa and own_start < own_stop:
        # E8M0[OCc,Kg/32] entire owned WoA scale shard loaded in one contiguous dual-SDMA burst.
        soa_own = ax.dsl.load(soa[own_start:own_stop])
    for grp, blk in woa_slices[:n_pre_woa]:
        # MXFP4[OCg,Kg/2] leading compact WoA panel queued ahead of barrier.
        woa_w0 = ax.dsl.load(woa[blk])
        woa_s0 = soa_own[blk.start - own_start : blk.stop - own_start]
        woa_blocks.append((grp, blk, woa_w0, woa_s0))

    # FP32[M,2,D] staged verification carry stored on WDMA concurrently with WqB CONV.
    ax.dsl.store(raw_dest, r=verify_carry[seg])
    if owns_pair and batch == 1:
        main_out = packed_main.view(ax.uint8) if main.dtype == ax.uint8 else packed_main
        idx_out = packed_index.view(ax.uint8) if index.dtype == ax.uint8 else packed_index
        idx_sc_out = index_step.view(ax.uint8) if index_scale.dtype == ax.uint8 else index_step
        # U8[P,D/2] updated main key cache committed ahead of barrier.
        ax.dsl.select_scatter(main_out, dest_slot, dim=0, r=main.view(ax.uint8))
        # E4M3[P,D/16] updated main key scales committed ahead of barrier.
        ax.dsl.select_scatter(main_step, dest_slot, dim=0, r=main_scale)
        # U8[P,I/2] updated index key cache committed ahead of barrier.
        ax.dsl.select_scatter(idx_out, dest_slot, dim=0, r=index)
        # U8[P,I/32] updated index key scales committed ahead of barrier.
        ax.dsl.select_scatter(idx_sc_out, dest_slot, dim=0, r=index_scale)
    pub_comp.extend((main, main_scale))

    if batch == 1:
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
        pub_comp.append(window)
        publish(*pub_comp)
    else:
        # I32[M] destination SWA physical slots.
        dest_swa = ax.dsl.load(swa_out_cache_loc[seg])
        # E4M3[SW,D] updated SWA payload cache overlapped with WqB CONV and Top-K.
        ax.dsl.select_scatter(sw, dest_swa, dim=0, r=swa)
        # U8[SW,D/32] updated SWA scale cache overlapped with WqB CONV and Top-K.
        ax.dsl.select_scatter(ss, dest_swa, dim=0, r=swa_scale)
        pub_comp.extend((swa, swa_scale))
        publish(*pub_comp)

    if batch > 1:
        # I32[M] causal uncompressed token counts for peer c's queries.
        peer_live = ax.dsl.add(peer_positions, ONE_I32)
        # I32[M] causal compressed pair counts for peer c's queries.
        peer_live = ax.dsl.div(peer_live, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
        if valid_lengths is not None:
            # I32[M] host-bounded visible compressed pair counts.
            peer_live = ax.dsl.minimum(peer_live, peer_valid_len)
        # I32[M] visible pair counts bounded by slot capacity.
        peer_live = ax.dsl.minimum(peer_live, SLOT_CAPACITY)

        first_pos_all = all_positions[:m].reshape(batch, m_req)[:, :1].reshape(batch)
        iqp_batched = peer_iqp.reshape(batch, m_req, index_heads, index_dim // 2)
        iqs_batched = peer_iqs.reshape(batch, m_req, index_heads, index_dim // 32)
        iw_batched = peer_iw.reshape(batch, m_req, index_heads, 1)
        hs_batched = peer_hs.reshape(batch, m_req, top_k)
        hi_batched = peer_hi.reshape(batch, m_req, top_k)
        live_batched = peer_live.reshape(batch, m_req)
        picks_buf = ax.dsl.create_tensor((m, top_k), ax.int32)
        own_sel_buf = ax.dsl.create_tensor((m, top_k), ax.int32)

        def merge_batch_full(b_idx, p_acc, sel_acc):
            kp_parts = []
            ks_parts = []
            for pr in range(pair_count):
                # U8[1,I/2] newly compressed index key pr for request b.
                kp_parts.append(ax.dsl.index_select(new_kp[pr : pr + 1].reshape(batch, index_dim // 2), b_idx, dim=0))
                # U8[1,I/32] newly compressed index scale pr for request b.
                ks_parts.append(ax.dsl.index_select(new_ks[pr : pr + 1].reshape(batch, index_dim // 32), b_idx, dim=0))
            # U8[2*m_req,I/2] newly compressed index keys for request b.
            b_kp = ax.dsl.concat(*kp_parts, dim=0)
            # U8[2*m_req,I/32] newly compressed index scales for request b.
            b_ks = ax.dsl.concat(*ks_parts, dim=0)
            # U8[m_req,H_idx,I/2] peer index query payload for request b.
            b_iqp = ax.dsl.index_select(iqp_batched, b_idx, dim=0).reshape(m_req, index_heads, index_dim // 2)
            # U8[m_req,H_idx,I/32] peer index query scales for request b.
            b_iqs = ax.dsl.index_select(iqs_batched, b_idx, dim=0).reshape(m_req, index_heads, index_dim // 32)
            # FP32[m_req,H_idx,1] peer index head weights for request b.
            b_iw = ax.dsl.index_select(iw_batched, b_idx, dim=0).reshape(m_req, index_heads, 1)
            # FP32[m_req,K] peer historical Top-K scores for request b.
            b_hs = ax.dsl.index_select(hs_batched, b_idx, dim=0).reshape(m_req, top_k)
            # I32[m_req,K] peer historical Top-K IDs for request b.
            b_hi = ax.dsl.index_select(hi_batched, b_idx, dim=0).reshape(m_req, top_k)
            # I32[m_req] visible pair counts for request b.
            b_live = ax.dsl.index_select(live_batched, b_idx, dim=0).reshape(m_req)
            # BF16[m_req,H_idx,I] decoded peer index queries for request b.
            b_iq = ax.dsl.dequantize(b_iqp.view(datatype.mxfp4_x2), b_iqs.view(ax.mxe8m0), format=ax.mxfp4)
            new_dot = linear(
                b_iq.reshape(m_req * index_heads, index_dim),
                b_kp.view(datatype.mxfp4_x2),
                b_ks.view(ax.mxe8m0),
                output_dtype=ax.fp32,
            )
            # FP32[m_req,H_idx,2*m_req] ReLU-activated per-head scores on new pairs.
            new_rect = ax.dsl.maximum(new_dot.reshape(m_req, index_heads, pair_count), ZERO_F32)
            # FP32[m_req,H_idx,2*m_req] head-weighted scores on new pairs.
            new_weighted = ax.dsl.mul(new_rect, b_iw)
            # FP32[m_req,2*m_req] summed new-pair scores across index heads.
            new_scores_b = ax.dsl.sum(new_weighted, dim=1, output_dtype=ax.fp32)
            # I32[1] first step position for request b.
            fp_b = ax.dsl.index_select(first_pos_all, b_idx, dim=0)
            # I32[1] first new compressed pair logical ID for request b.
            hist_base = ax.dsl.div(fp_b, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
            # I32[1,2*m_req] logical IDs of request b's newly completed compressed pairs.
            new_ids = ax.dsl.add(PAIR_OFFSETS, hist_base).reshape(1, pair_count)
            # I32[m_req,2*m_req] causal upper-bound check for new pairs.
            upper = ax.dsl.sub(b_live.reshape(m_req, 1), new_ids)
            # I32[1,2*m_req] nonnegative lower-bound check.
            lower = ax.dsl.sub(new_ids, hist_base.reshape(1, 1))
            # I32[m_req,2*m_req] binary upper-bound indicator.
            upper_ok = ax.dsl.clip(upper, min=0, max=1)
            # I32[1,2*m_req] shifted lower-bound difference.
            lower_shifted = ax.dsl.add(lower, ONE_I32)
            # I32[1,2*m_req] binary lower-bound indicator.
            lower_ok = ax.dsl.clip(lower_shifted, min=0, max=1)
            # U8[m_req,2*m_req] causal new-pair visibility mask.
            new_keep = ax.dsl.mul(upper_ok, lower_ok, output_dtype=ax.uint8)
            # FP32[m_req,2*m_req] causally masked new-pair scores.
            masked_new = ax.dsl.where(new_keep, new_scores_b, INDEX_MASK)
            # FP32[m_req,K+2*m_req] combined historical Top-K and new-pair scores.
            cand_s = ax.dsl.concat(b_hs, masked_new, dim=-1)
            # FP32[m_req,K] merged Top-K scores and I32[m_req,K] winner offsets.
            top_scores, order = ax.dsl.topk(cand_s, k=top_k)
            best = ax.dsl.create_tensor((m_req, top_k), ax.int32)
            for q_idx in range(m_req):
                q_sl = slice(q_idx, q_idx + 1)
                # I32[1,K+2*m_req] combined historical Top-K and new-pair logical IDs.
                cand_i = ax.dsl.concat(b_hi[q_sl], new_ids, dim=-1)
                # I32[1,K] merged Top-K logical key IDs.
                ax.dsl.index_select(cand_i.reshape(-1), order[q_sl], dim=0, r=best[q_sl])
            # BF16[m_req,K] non-zero score-bit difference against -inf.
            delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
            # BF16[m_req,K] unit-clamped difference.
            unit = ax.dsl.clip(delta, min=-1, max=1)
            # U8[m_req,K] finite-winner validity flags.
            valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
            # I32[m_req,K] winner IDs with invalid entries set to -1.
            padded_ids = ax.dsl.where(valid_pick, best, NEG_ONE_I32)
            # FP32[m_req,K] negated IDs in FP32 for cast-free ascending Top-K sort.
            reverse_keys = ax.dsl.sub(ZERO_F32, padded_ids, output_dtype=ax.fp32)
            # FP32[m_req,K] FP32 sort keys placing invalid entries last.
            sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD_F32)
            # FP32[m_req,K] sorted keys and I32[m_req,K] ascending permutation indices.
            _, sort_order = ax.dsl.topk(sort_keys, k=top_k)
            picks_b = ax.dsl.create_tensor((m_req, top_k), ax.int32)
            for q_idx in range(m_req):
                q_sl = slice(q_idx, q_idx + 1)
                # I32[1,K] ascending logical key IDs with -1 padding last.
                ax.dsl.index_select(padded_ids[q_sl].reshape(-1), sort_order[q_sl], dim=0, r=picks_b[q_sl])
            if paged_sel:
                # I32[m_req,K] negative-ID indicator for padded Top-K lanes.
                pick_clip = ax.dsl.clip(picks_b, min=-1, max=0)
                # U8[m_req,K] valid selection mask.
                keep_sel = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
                # I32[m_req,K] address-safe logical IDs.
                safe_sel = ax.dsl.mul(picks_b, keep_sel, output_dtype=ax.int32)
                # I32[1] flat slot-table base offset for request b.
                s_base = ax.dsl.mul(b_idx, SLOT_CAPACITY)
                # I32[m_req,K] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe_sel, s_base)
                # I32[m_req,K] mapped physical KV slots gathered from slots_src.
                physical = ax.dsl.index_select(slots_src, safe_flat.reshape(-1), dim=0).reshape(m_req, top_k)
                # I32[m_req,K] physical slots with -1 padding.
                sel_b = ax.dsl.where(keep_sel, physical, NEG_ONE_I32)
            else:
                sel_b = picks_b
            if m_req == 1:
                row0 = b_idx
            else:
                # I32[1] request-base local query row index.
                row0 = ax.dsl.mul(b_idx, M_REQ_I32)
            for q_idx in range(m_req):
                q_sl = slice(q_idx, q_idx + 1)
                if q_idx == 0:
                    q_row = row0
                else:
                    # I32[1] second query row index for request b.
                    q_row = ax.dsl.add(row0, ONE_I32)
                # I32[M,K] logical IDs scattered into local picks buffer.
                ax.dsl.select_scatter(picks_b[q_sl], q_row, dim=0, r=p_acc)
                # I32[M,K] active selections scattered into local selection buffer.
                ax.dsl.select_scatter(sel_b[q_sl], q_row, dim=0, r=sel_acc)
            return p_acc, sel_acc

        b_merge_iter = ax.dsl.create_tensor((1,), ax.int32)
        # (I32[M,K], I32[M,K]) merged logical and physical selections across all B requests.
        picks_buf, own_sel_buf = ax.dsl.range(
            b_merge_iter, ZERO_I32, BATCH_LIMIT, ONE_I32, merge_batch_full, picks_buf, own_sel_buf
        )
        if selected is not None:
            # I32[M,K] selected logical IDs stored to DDR in one burst.
            ax.dsl.store(picks_buf, r=selected[seg])
        if paged_sel:
            # I32[M,K] selected physical KV slots stored to DDR in one burst.
            ax.dsl.store(own_sel_buf, r=selected_slots[seg])

        contexts = ax.dsl.create_tensor((rows, heads_r, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
        own_qr = qr_shared[seg]
        own_cos = cosine[seg]
        own_inv_sin = inverse_sine[seg]
        own_ctx = contexts[seg]
        all_sinks_col = all_sinks.reshape(heads_r, 1)

        def run_query_full(j_idx, ctx_acc):
            local_mask = ax.dsl.create_tensor((key_count,), ax.uint8)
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
            # I32[K] active selected slots or logical IDs for owned query j.
            sel_ids = ax.dsl.index_select(own_sel_buf, j_idx, dim=0).reshape(top_k)
            if paged_sel:
                # I32[K] negative-slot indicator.
                id_clip = ax.dsl.clip(sel_ids, min=-1, max=0)
                # U8[K] valid physical selection mask in LOCAL_OCM.
                extra_mask = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8, r=extra_mask_out)
            else:
                # I32[1] visible compressed pair count for owned query j.
                length = ax.dsl.index_select(peer_live, j_idx, dim=0)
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
            # I32[K] address-safe main IDs.
            safe = ax.dsl.mul(sel_ids, extra_mask, output_dtype=ax.int32)
            if paged_sel:
                phys = safe
            else:
                # I32[1] request slot-table base offset.
                s_base = ax.dsl.index_select(REQ_SLOT_BASE, j_idx, dim=0)
                # I32[K] request-shifted flat slot offsets.
                safe_flat = ax.dsl.add(safe, s_base)
                # I32[K] mapped physical main KV slots for owned query j.
                phys = ax.dsl.index_select(slots_src, safe_flat, dim=0)

            keys = ax.dsl.create_tensor((key_count, dim), ax.bf16)
            swa_dest = keys[:kv_rows]
            # I32[128] SWA read indices for owned query j.
            sw_idx = ax.dsl.index_select(safe_swa_pages, j_idx, dim=0).reshape(kv_rows)
            # E4M3[128,D] SWA payload gathered for owned query j via vector tensor descriptor.
            sw_pay = swa_desc.load((sw_idx, 0))
            # U8[128,D/32] SWA scales gathered for owned query j via vector tensor descriptor.
            sw_sc = swa_scale_desc.load((sw_idx, 0))
            pay_bytes = sw_pay.view(ax.uint8)
            mask_col = sw_mask.reshape(kv_rows, 1)
            # U8[128,D] masked SWA payload bytes.
            ax.dsl.mul(pay_bytes, mask_col, output_dtype=ax.uint8, r=pay_bytes)
            # U8[128,D/32] masked SWA scale bytes.
            ax.dsl.mul(sw_sc, mask_col, output_dtype=ax.uint8, r=sw_sc)
            # BF16[128,D] decoded SWA keys in LOCAL_OCM.
            ax.dsl.dequantize(sw_pay, sw_sc, format=ax.mxfp8_e4m3, r=swa_dest)

            # U8[K,D/2] gathered NVFP4 main key payload for owned query j via vector tensor descriptor.
            m_pay = main_desc.load((phys, 0))
            # E4M3[K,D/16] gathered NVFP4 main key scales for owned query j via vector tensor descriptor.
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
        # BF16[M,Hr,D] CSA-2 Full contexts computed across all M owned queries.
        (own_ctx,) = ax.dsl.range(j_iter, ZERO_I32, M_LIMIT, ONE_I32, run_query_full, own_ctx)
        publish(contexts)

        woa_blocks_b = []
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
                woa_blocks_b.append((group, block, woa_w, woa_s_grp[rel_s]))
        group_ic = woa.shape[-1]
        flat_contexts = contexts.reshape(rows, heads_r * dim)
        grouped = ax.dsl.create_tensor((rows, woa.shape[0]), ax.bf16, ax.MemoryType.SHARED_OCM)
        for group, block, woa_w, woa_s in woa_blocks_b:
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

    # BF16[M,H_idx,I] decoded peer index queries.
    peer_iq = ax.dsl.dequantize(peer_iqp.view(datatype.mxfp4_x2), peer_iqs.view(ax.mxe8m0), format=ax.mxfp4)
    new_dot = linear(
        peer_iq.reshape(m * index_heads, index_dim),
        new_kp.view(datatype.mxfp4_x2),
        new_ks.view(ax.mxe8m0),
        output_dtype=ax.fp32,
    )
    # FP32[M,H_idx,2*M] ReLU-activated per-head scores on new pairs.
    new_rect = ax.dsl.maximum(new_dot.reshape(m, index_heads, pair_count), ZERO_F32)
    # FP32[M,H_idx,2*M] head-weighted scores on new pairs.
    new_weighted = ax.dsl.mul(new_rect, peer_iw)
    # FP32[M,2*M] summed new-pair scores across index heads.
    new_scores_all = ax.dsl.sum(new_weighted, dim=1, output_dtype=ax.fp32)

    # I32[1] first new compressed pair logical ID = positions[0] // 2.
    hist_base = ax.dsl.div(first_position, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
    # I32[1,2*M] logical IDs of the 2*m newly completed compressed pairs.
    new_ids = ax.dsl.add(PAIR_OFFSETS, hist_base).reshape(1, pair_count)
    # I32[M] causal uncompressed token counts for peer c's queries.
    peer_live = ax.dsl.add(peer_positions, ONE_I32)
    # I32[M] causal compressed pair counts for peer c's queries.
    peer_live = ax.dsl.div(peer_live, TWO_F32, high_precision=True, output_dtype=ax.int32, output_rounding=1)
    if valid_lengths is not None:
        # I32[M] host-bounded visible compressed pair counts.
        peer_live = ax.dsl.minimum(peer_live, peer_valid_len)
    # I32[M] visible pair counts bounded by slot capacity.
    peer_live = ax.dsl.minimum(peer_live, SLOT_CAPACITY)
    # I32[M,2*M] causal upper-bound check for new pairs across all M owned queries.
    upper = ax.dsl.sub(peer_live.reshape(m, 1), new_ids)
    # I32[1,2*M] nonnegative lower-bound check against hist_base >= 0.
    lower = ax.dsl.sub(new_ids, hist_base.reshape(1, 1))
    # I32[M,2*M] binary upper-bound indicator.
    upper_ok = ax.dsl.clip(upper, min=0, max=1)
    # I32[1,2*M] shifted lower-bound difference.
    lower_shifted = ax.dsl.add(lower, ONE_I32)
    # I32[1,2*M] binary lower-bound indicator.
    lower_ok = ax.dsl.clip(lower_shifted, min=0, max=1)
    # U8[M,2*M] causal new-pair visibility mask.
    new_keep = ax.dsl.mul(upper_ok, lower_ok, output_dtype=ax.uint8)
    # FP32[M,2*M] causally masked new-pair scores.
    masked_new = ax.dsl.where(new_keep, new_scores_all, INDEX_MASK)
    if m == 1 and top_k > pair_count:
        keep_k = top_k - pair_count
        # FP32[M,4*M] tail tournament scores combining the weakest 2*M historical entries and 2*M new pairs.
        cand_tail = ax.dsl.concat(peer_hs[:, keep_k:], masked_new, dim=-1)
        # FP32[M,2*M] winning tail scores and I32[M,2*M] tail tournament offsets (k=2*M instead of k=512).
        tail_scores, tail_order = ax.dsl.topk(cand_tail, k=pair_count)
        tail_best = ax.dsl.create_tensor((m, pair_count), ax.int32)
        for j in range(m):
            j_sl = slice(j, j + 1)
            # I32[1,4*M] combined tail historical IDs and new-pair logical IDs.
            tail_i = ax.dsl.concat(peer_hi[j_sl, keep_k:], new_ids, dim=-1)
            # I32[1,2*M] winning tail logical key IDs.
            ax.dsl.index_select(tail_i.reshape(-1), tail_order[j_sl], dim=0, r=tail_best[j_sl])
        # BF16[M,2*M] non-zero tail score-bit difference against -inf.
        tail_delta = ax.dsl.sub(tail_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
        # BF16[M,2*M] unit-clamped tail difference.
        tail_unit = ax.dsl.clip(tail_delta, min=-1, max=1)
        # U8[M,2*M] finite tail winner flags.
        tail_valid = ax.dsl.mul(tail_unit, tail_unit, output_dtype=ax.uint8)
        # I32[M,2*M] tail winner IDs with invalid entries set to -1.
        tail_padded = ax.dsl.where(tail_valid, tail_best, NEG_ONE_I32)
        # I32[M,K] all K merged winner IDs with -1 padding.
        padded_ids = ax.dsl.concat(peer_hi[:, :keep_k], tail_padded, dim=-1)
        # I32[M,K] negative-ID indicator (-1 for padded entries, 0 for valid IDs).
        pad_neg = ax.dsl.clip(padded_ids, min=-1, max=0)
        # U8[M,K] finite-winner validity flags across all K entries.
        valid_pick = ax.dsl.add(pad_neg, ONE_I32, output_dtype=ax.uint8)
    else:
        # FP32[M,K+2*M] combined historical Top-K and new-pair scores.
        cand_s = ax.dsl.concat(peer_hs, masked_new, dim=-1)
        # FP32[M,K] merged Top-K scores and I32[M,K] winner offsets.
        top_scores, order = ax.dsl.topk(cand_s, k=top_k)
        best = ax.dsl.create_tensor((m, top_k), ax.int32)
        for j in range(m):
            j_sl = slice(j, j + 1)
            # I32[1,K+2*M] combined historical Top-K and new-pair logical IDs.
            cand_i = ax.dsl.concat(peer_hi[j_sl], new_ids, dim=-1)
            # I32[1,K] merged Top-K logical key IDs.
            ax.dsl.index_select(cand_i.reshape(-1), order[j_sl], dim=0, r=best[j_sl])
        # BF16[M,K] non-zero score-bit difference against -inf.
        delta = ax.dsl.sub(top_scores.view(ax.int32), INDEX_MASK_BITS, output_dtype=ax.bf16)
        # BF16[M,K] unit-clamped difference.
        unit = ax.dsl.clip(delta, min=-1, max=1)
        # U8[M,K] finite-winner validity flags.
        valid_pick = ax.dsl.mul(unit, unit, output_dtype=ax.uint8)
        # I32[M,K] winner IDs with invalid entries set to -1.
        padded_ids = ax.dsl.where(valid_pick, best, NEG_ONE_I32)
    # FP32[M,K] negated IDs in FP32 for cast-free ascending Top-K sort.
    reverse_keys = ax.dsl.sub(ZERO_F32, padded_ids, output_dtype=ax.fp32)
    # FP32[M,K] FP32 sort keys placing invalid entries last without INT32<->FP32 cast jobs.
    sort_keys = ax.dsl.where(valid_pick, reverse_keys, SORT_PAD_F32)
    # FP32[M,K] sorted keys and I32[M,K] ascending permutation indices.
    _, sort_order = ax.dsl.topk(sort_keys, k=top_k)
    picks = ax.dsl.create_tensor((m, top_k), ax.int32)
    for j in range(m):
        j_sl = slice(j, j + 1)
        # I32[1,K] ascending logical key IDs with -1 padding last.
        ax.dsl.index_select(padded_ids[j_sl].reshape(-1), sort_order[j_sl], dim=0, r=picks[j_sl])
    if selected is not None:
        # I32[M,K] selected logical IDs stored to DDR.
        ax.dsl.store(picks, r=selected[seg])
    if paged_sel:
        # I32[M,K] negative-ID indicator for padded Top-K lanes.
        pick_clip = ax.dsl.clip(picks, min=-1, max=0)
        # U8[M,K] valid selection mask.
        keep_sel = ax.dsl.add(pick_clip, ONE_I32, output_dtype=ax.uint8)
        # I32[M,K] address-safe logical IDs.
        safe_sel = ax.dsl.mul(picks, keep_sel, output_dtype=ax.int32)
        # I32[M,K] mapped physical KV slots gathered purely on TENG when slots are in SHARED_OCM.
        physical = ax.dsl.index_select(slots_src, safe_sel.reshape(-1), dim=0).reshape(m, top_k)
        # I32[M,K] physical slots with -1 padding kept privately in LOCAL_OCM.
        own_sel = ax.dsl.where(keep_sel, physical, NEG_ONE_I32)
        # I32[M,K] selected physical KV slots stored to DDR.
        ax.dsl.store(own_sel, r=selected_slots[seg])
    else:
        own_sel = picks

    kv_meta = []
    phys_list = []
    for j in range(m):
        g_idx = core * m + j
        g_row = slice(g_idx, g_idx + 1)
        j_row = slice(j, j + 1)
        local_mask = ax.dsl.create_tensor((key_count,), ax.uint8)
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
        # U8[128] newest-first combined SWA validity mask.
        sw_mask_rev = ax.dsl.mul(present, usable, output_dtype=ax.uint8)
        # U8[128] chronological oldest-first SWA validity mask aligned with shared window.
        sw_mask = ax.dsl.index_select(sw_mask_rev, REV_WIN_ORDER, dim=0, r=local_mask[:kv_rows])

        extra_mask_out = local_mask[kv_rows:]
        ids = own_sel[j_row].reshape(-1)
        if paged_sel:
            # I32[K] negative-slot indicator.
            id_clip = ax.dsl.clip(ids, min=-1, max=0)
            # U8[K] valid physical selection mask in LOCAL_OCM.
            extra_mask = ax.dsl.add(id_clip, ONE_I32, output_dtype=ax.uint8, r=extra_mask_out)
        else:
            length = peer_live[j_row]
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
        # I32[K] address-safe main IDs.
        safe = ax.dsl.mul(ids, extra_mask, output_dtype=ax.int32)
        if paged_sel:
            phys = safe
        else:
            # I32[K] mapped physical main KV slots gathered on TENG when slots are in SHARED_OCM.
            phys = ax.dsl.index_select(slots_src, safe, dim=0)
        phys_list.append(phys)
        kv_meta.append((g_idx, g_row, local_mask, sw_mask, extra_mask))
    if m == 1:
        all_phys = phys_list[0]
    else:
        # I32[M*K] batched physical main KV slots across all M owned queries.
        all_phys = ax.dsl.concat(*phys_list, dim=0)

    # U8[M*K,D/2] batched NVFP4 main key payload gathered via vector tensor descriptor.
    all_m_pay = main_desc.load((all_phys, 0))
    # E4M3[M*K,D/16] batched NVFP4 main key scales gathered via vector tensor descriptor.
    all_m_sc = main_scale_desc.load((all_phys, 0))

    if pipelined_woa:
        woa_s_loaded = {}
        for grp, (g_base, s_sl) in enumerate(woa_grp_scales):
            # E8M0[OCg,Kg/32] entire group WoA scale shard loaded in one contiguous burst.
            woa_s_loaded[grp] = (g_base, ax.dsl.load(soa[s_sl]))
        for grp, blk in woa_slices[n_pre_woa:]:
            g_base, s_grp = woa_s_loaded[grp]
            # MXFP4[OCg,Kg/2] trailing compact 128-row WoA panel streamed uninterrupted during QK/PV.
            woa_w = ax.dsl.load(woa[blk])
            woa_blocks.append((grp, blk, woa_w, s_grp[blk.start - g_base : blk.stop - g_base]))
    else:
        for grp, blk in woa_slices[n_pre_woa:]:
            # MXFP4[OCg,Kg/2] trailing compact 128-row WoA panel streamed uninterrupted during QK/PV.
            woa_w = ax.dsl.load(woa[blk])
            woa_s = soa_own[blk.start - own_start : blk.stop - own_start]
            woa_blocks.append((grp, blk, woa_w, woa_s))
    if wob_two_blocks:
        oc_a = slice(oc_cols.start, oc_cols.start + 640)
        oc_b = slice(oc_cols.start + 640, oc_cols.stop)
        # MXFP4[640,Kb/2] WoB IC-block 0 first compact 640-OC panel preloaded during QK/PV.
        wob_w0_a = ax.dsl.load(wob[:1, oc_a, :].reshape(640, wob.shape[-1]))
        # MXFP4[640,Kb/2] WoB IC-block 0 second compact 640-OC panel preloaded during QK/PV.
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
            linear(group_context, woa_w, woa_s, output_dtype=ax.bf16, r=grouped[:, block])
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
