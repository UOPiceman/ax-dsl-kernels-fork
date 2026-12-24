"""Wave-10 V2 High-MFU Prefill MoE for DeepSeek-V4.1-Flash (4xAX8860 NVFP4-G16).

Full adoption of MR !10033 Prefill MoE breakthroughs adapted for NVFP4-G16 (E4M3 + scale2=1/64):
  1. Shared Expert OCM preload ONCE (eliminates 8x DDR weight re-reads across 2048 tokens)
     + 4x 512-row overlapped chunks + `clipped_silu` / `sqrt_softplus` U24 LUT fusion.
  2. Paired-core tail sharing: Cores (0,1) and (2,3) combine their 64-col Gate/Up tails in
     SHARED_OCM and execute OC=256 NMC (93.4% CONV EU peak vs 23% at OC=64).
  3. Core-private SHARED_OCM scale & weighted-gate buffers (`gate_scales_sh`, `up_scales_sh`,
     `weighted_gate_sh`) keep LOCAL_OCM unfragmented and overlap `clipped_silu(gate)*prob`
     on TENG/DAU while `Up` runs on CONV.
  4. Cross-bucket `step_bucket` pipelining: primes bucket 0 and overlaps bucket i+1 input
     gather + tail DMA with bucket i Down projections; single 256-col `index_add`.

Preserves 100% identical weight tensor shapes/layouts and IO contracts with Wave-9.
Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar, value
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import expert_slot_map
from models.deepseek_v4_1_flash.kernels import linear_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import scale_group_of

GATE_CLIP_LIMIT = 10.0
DOWN_PANEL_OC = 256
TOP_K_EXPERTS = 6


def _nmc_matmul(x_tile, w_tile, s_tile, dst_bf16, scale2, *, add_assign: bool = True):
    """Issue one BF16-NMC quantized matmul (OC=256 unlocks 93.4% AX8860 CONV EU peak)."""
    mm_kw = dict(
        transposed=True,
        w_scale=s_tile,
        output_dtype=ax.bf16,
        output_add_assign=add_assign,
        r=dst_bf16,
    )
    if scale2 is not None:
        mm_kw["w_scale2"] = scale2
    ax.dsl.matmul(x_tile, w_tile, **mm_kw)


def _clipped_silu_lut(x_bf16, limit_fp32, *, r=None):
    """Compute FP32 silu(min(x, 10)) via private SSA to trigger axnn unary_lut_float fusion."""
    capped = ax.dsl.minimum(x_bf16, limit_fp32, output_dtype=ax.fp32)
    return ax.dsl.silu(capped, output_dtype=ax.fp32, r=r)


def _select_experts_from_sqrt(scores_sqrt, bias, valid, ids_out, probs_out):
    """Top-6 expert selection from pre-computed sqrt(softplus(logits)) (zero redundant sqrt)."""
    _, keys = ax.dsl.topk(scores_sqrt + bias, k=TOP_K_EXPERTS)
    weights = ax.dsl.gather(scores_sqrt, keys, dim=1)
    weights = ax.dsl.div(weights, ax.dsl.sum(weights, dim=1, keepdim=True) + scalar(1e-20))
    ax.dsl.mul(weights, scalar(1.5), r=probs_out)
    active = value(valid).reshape(-1, 1)
    one_i32 = scalar(1, ax.int32)
    masked_keys = ax.dsl.mul(keys + one_i32, active, output_dtype=ax.int32)
    ax.dsl.sub(masked_keys, one_i32, r=ids_out)


def _preload_shared_gate_up_ocm(w_full, sc_full, sh_offset: int, core: int):
    """Preload Shared Expert Gate/Up ONCE into OCM: 128-pair main in LOCAL_OCM + 16-pair tail in SHARED_OCM."""
    blocks, _, step = w_full.shape
    hidden = blocks * step
    grp = scale_group_of(sc_full)
    sc_step = step // grp
    shard = slice(core, core + 1)

    main_w = ax.dsl.create_tensor((256, hidden), w_full.dtype)
    main_s = ax.dsl.create_tensor((256, hidden // grp), sc_full.dtype)
    tail_w = ax.dsl.create_tensor((2, 4, 16, hidden), w_full.dtype, ax.MemoryType.SHARED_OCM)
    tail_s = ax.dsl.create_tensor((2, 4, 16, hidden // grp), sc_full.dtype, ax.MemoryType.SHARED_OCM)

    for b_idx in range(blocks):
        b = slice(b_idx, b_idx + 1)
        k_sl = slice(b_idx * step, (b_idx + 1) * step)
        s_sl = slice(b_idx * sc_step, (b_idx + 1) * sc_step)
        # Main 128 Gate + 128 Up rows in LOCAL_OCM (OC=256 NMC!)
        ax.dsl.move(w_full[b, sh_offset : sh_offset + 128].reshape(128, step), r=main_w[:128, k_sl])
        ax.dsl.move(w_full[b, sh_offset + 144 : sh_offset + 272].reshape(128, step), r=main_w[128:, k_sl])
        ax.dsl.move(sc_full[b, sh_offset : sh_offset + 128].reshape(128, sc_step), r=main_s[:128, s_sl])
        ax.dsl.move(sc_full[b, sh_offset + 144 : sh_offset + 272].reshape(128, sc_step), r=main_s[128:, s_sl])
        # Tail 16 Gate + 16 Up rows shared across 4 cores -> OC=128 in SHARED_OCM
        ax.dsl.move(w_full[b, sh_offset + 128 : sh_offset + 144].reshape(1, 1, 16, step), r=tail_w[:1, shard, :, k_sl])
        ax.dsl.move(w_full[b, sh_offset + 272 : sh_offset + 288].reshape(1, 1, 16, step), r=tail_w[1:, shard, :, k_sl])
        ax.dsl.move(
            sc_full[b, sh_offset + 128 : sh_offset + 144].reshape(1, 1, 16, sc_step),
            r=tail_s[:1, shard, :, s_sl],
        )
        ax.dsl.move(
            sc_full[b, sh_offset + 272 : sh_offset + 288].reshape(1, 1, 16, sc_step),
            r=tail_s[1:, shard, :, s_sl],
        )

    publish(tail_w, tail_s)
    return main_w, main_s, tail_w.reshape(128, hidden), tail_s.reshape(128, hidden // grp)


def _run_shared_router_chunk(
    c_idx: int, n_chunks: int, chunk: int, hidden: int, width: int, ns: int, grp: int,
    x, valid, pair_input, pair_middle, r_w, main_w, main_s, tail_w, tail_s, sd_w, sd_s,
    bias_v, router_cols, owned, main_cols, main_out, tail_out, sw_gate, sw_up,
    ids, probs, accumulator, *, scale2, sd_scale2, zero_bf16, gate_limit,
):
    c_start = c_idx * chunk
    c_sl = slice(c_start, c_start + chunk)
    tok_rows = slice(c_start + owned.start, c_start + owned.stop)
    t_len = owned.stop - owned.start
    router_channels = router_cols.stop - router_cols.start
    k_tile_sh = 640

    logits = ax.dsl.create_tensor((chunk, router_channels), ax.fp32)
    for k0 in range(0, hidden, 1024):
        ax.dsl.matmul(
            pair_input[:, k0 : k0 + 1024], r_w[:, k0 : k0 + 1024],
            transposed=True, output_dtype=ax.fp32, output_add_assign=(k0 > 0), r=logits,
        )
    scores_sqrt = ax.dsl.create_tensor((chunk, bias_v.shape[0]), ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.sqrt(ax.dsl.softplus(logits), r=scores_sqrt[:, router_cols])

    for k0 in range(0, hidden, k_tile_sh):
        k1 = k0 + k_tile_sh
        _nmc_matmul(pair_input[:, k0:k1], main_w[:, k0:k1], main_s[:, k0 // grp : k1 // grp], main_out, scale2)
    for r0 in range(0, chunk, t_len):
        r_sl = slice(r0, r0 + t_len)
        _clipped_silu_lut(main_out[r_sl, :128], gate_limit, r=sw_gate)
        ax.dsl.clip(main_out[r_sl, 128:], min=-GATE_CLIP_LIMIT, max=GATE_CLIP_LIMIT, r=sw_up)
        ax.dsl.mul(sw_gate, sw_up, output_dtype=ax.bf16, r=pair_middle[r_sl, main_cols])

    for k0 in range(0, hidden, k_tile_sh):
        k1 = k0 + k_tile_sh
        _nmc_matmul(pair_input[owned, k0:k1], tail_w[:, k0:k1], tail_s[:, k0 // grp : k1 // grp], tail_out, scale2)
    if c_idx + 1 < n_chunks:
        next_start = (c_idx + 1) * chunk
        ax.dsl.load(x[next_start + owned.start : next_start + owned.stop], r=pair_input[owned])

    tail_act = _clipped_silu_lut(tail_out[:, :64], gate_limit)
    tail_up_buf = sw_up[:, :64]
    ax.dsl.clip(tail_out[:, 64:], min=-GATE_CLIP_LIMIT, max=GATE_CLIP_LIMIT, r=tail_up_buf)
    for part in range(4):
        p_c, d_c = slice(part * 16, (part + 1) * 16), slice(part * ns + 128, (part + 1) * ns)
        ax.dsl.mul(tail_act[:, p_c], tail_up_buf[:, p_c], output_dtype=ax.bf16, r=pair_middle[owned, d_c])

    publish(scores_sqrt, pair_middle)
    _select_experts_from_sqrt(scores_sqrt[owned], bias_v, valid[tok_rows], ids[tok_rows], probs[tok_rows])
    if c_idx + 1 < n_chunks:
        ax.dsl.expand(zero_bf16, shape=main_out.shape, r=main_out)
        ax.dsl.expand(zero_bf16, shape=tail_out.shape, r=tail_out)
    for oc0 in range(0, width, DOWN_PANEL_OC):
        oc_sl = slice(oc0, min(oc0 + DOWN_PANEL_OC, width))
        _nmc_matmul(pair_middle, sd_w[oc_sl], sd_s[oc_sl], accumulator[c_sl, oc_sl], sd_scale2, add_assign=False)
    if c_idx + 1 < n_chunks:
        publish(pair_input)


def route_and_init_accumulator_macro(
    x,
    valid,
    router,
    router_scale,
    bias,
    shared_down_weights,
    columns: slice,
    *,
    router_bf16,
):
    """Wave-10 V2 SP4 Router (unary_lut_float) + OCM-Preloaded Shared Expert in 4x 512-row overlapped chunks."""
    rows, hidden = x.shape
    width = columns.stop - columns.start
    core = ax.program_id(0)
    ids = ax.dsl.create_tensor((rows, TOP_K_EXPERTS), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor(
        (rows * TOP_K_EXPERTS,), ax.fp32, ax.MemoryType.SHARED_OCM
    ).reshape(rows, TOP_K_EXPERTS)
    accumulator = ax.dsl.create_tensor((rows + 1, width), ax.bf16, name="token_acc")

    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    zero_fp32 = ax.dsl.zeros((1,), ax.fp32)
    gate_limit = ax.dsl.full((1,), ax.fp32, fill_value=GATE_CLIP_LIMIT)
    ax.dsl.expand(zero_bf16, shape=accumulator[rows:].shape, r=accumulator[rows:])

    bias_v = value(bias)
    shared_width = shared_down_weights[0].shape[1]  # 576
    router_cols = token_slice(core, 4, bias_v.shape[0])
    router_channels = router_cols.stop - router_cols.start
    ns = shared_width // 4  # 144

    # Preload Shared Gate/Up + Shared Down + Router BF16 ONCE in OCM (zero per-chunk DDR re-reads!).
    w_full, sc_full = (value(bank[core : core + 1]).reshape(*bank.shape[1:]) for bank in (router, router_scale))
    scale2 = linear_opt.scale2_of(sc_full)
    grp = scale_group_of(sc_full)
    sh_offset = 0 if w_full.shape[1] == 2 * ns else router_channels
    main_w, main_s, tail_w, tail_s = _preload_shared_gate_up_ocm(w_full, sc_full, sh_offset, core)
    sd_w_src = shared_down_weights[0][columns] if shared_down_weights[0].shape[0] > width else shared_down_weights[0]
    sd_s_src = shared_down_weights[1][columns] if shared_down_weights[1].shape[0] > width else shared_down_weights[1]
    sd_w, sd_s = ax.dsl.load(sd_w_src), ax.dsl.load(sd_s_src)
    sd_scale2 = linear_opt.scale2_of(sd_s)
    r_w = ax.dsl.load(router_bf16[router_cols, :])

    # 8x 256-row overlapped chunks (<= 3.5 MiB SHARED_OCM, 1x OCM weight preload for all 2048 rows).
    chunk = min(rows, 256)
    owned = token_slice(core, 4, chunk)  # 64 rows/core
    t_len = owned.stop - owned.start
    pair_input = ax.dsl.create_tensor((chunk, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    pair_middle = ax.dsl.create_tensor((chunk, shared_width), ax.bf16, ax.MemoryType.SHARED_OCM)
    main_out = ax.dsl.create_tensor((chunk, 256), ax.bf16)
    tail_out = ax.dsl.create_tensor((t_len, 128), ax.bf16)
    sw_gate = ax.dsl.create_tensor((t_len, 128), ax.fp32)
    sw_up = ax.dsl.create_tensor((t_len, 128), ax.bf16)
    ax.dsl.expand(zero_bf16, shape=main_out.shape, r=main_out)
    ax.dsl.expand(zero_bf16, shape=tail_out.shape, r=tail_out)
    ax.dsl.expand(zero_fp32, shape=sw_gate.shape, r=sw_gate)
    ax.dsl.expand(zero_bf16, shape=sw_up.shape, r=sw_up)
    main_cols = slice(core * ns, core * ns + 128)

    # Prime chunk 0 input load across 4 cores.
    ax.dsl.load(x[owned], r=pair_input[owned])
    publish(pair_input)

    n_chunks = rows // chunk
    for c_idx in range(n_chunks):
        _run_shared_router_chunk(
            c_idx, n_chunks, chunk, hidden, width, ns, grp,
            x, valid, pair_input, pair_middle, r_w, main_w, main_s, tail_w, tail_s, sd_w, sd_s,
            bias_v, router_cols, owned, main_cols, main_out, tail_out, sw_gate, sw_up,
            ids, probs, accumulator, scale2=scale2, sd_scale2=sd_scale2, zero_bf16=zero_bf16, gate_limit=gate_limit,
        )

    publish(ids, probs)
    return ids, probs, accumulator


def _prime_routed_bucket(
    next_idx, inputs_sh, pair_w_sh, pair_s_sh, *,
    jobs, id_map, offset_map, lane_ids, slot_map, probs, x,
    expert_gate_up, expert_gate_up_scale, rows: int, lanes: int,
    owned_lanes, shard, gate_start: int, up_start: int,
    gate_blocks: int, gate_k: int, gate_scale_k: int,
):
    """Gather next bucket inputs + paired 64-col Gate/Up tails into SHARED_OCM."""
    one_i32 = scalar(1, ax.int32)
    slots_per_tok = scalar(probs.shape[1], ax.int32)
    pad_row_i32 = scalar(rows, ax.int32)
    code = ax.dsl.index_select(jobs, next_idx, dim=0)
    eid = ax.dsl.index_select(id_map, code, dim=0)
    off = ax.dsl.index_select(offset_map, code, dim=0)
    places = ax.dsl.add(off, lane_ids, output_dtype=ax.int32)
    slot_tags = ax.dsl.index_select(slot_map, eid, dim=0)[:, :rows].reshape(rows)
    token_ids, live_u32 = ax.dsl.nonzero(slot_tags)
    last_live = ax.dsl.sub(ax.dsl.cast(live_u32, dtype=ax.int32), one_i32, output_dtype=ax.int32)
    padded = ax.dsl.clip(ax.dsl.sub(places, last_live, output_dtype=ax.int32), min=0, max=1)
    live_places = ax.dsl.minimum(places, last_live)
    tokens = ax.dsl.index_select(token_ids, live_places, dim=0)
    tags = ax.dsl.index_select(slot_tags, tokens, dim=0)
    slot_zero = ax.dsl.sub(ax.dsl.cast(tags, dtype=ax.int32), one_i32, output_dtype=ax.int32)
    prob_idx = ax.dsl.add(ax.dsl.mul(tokens, slots_per_tok, output_dtype=ax.int32), slot_zero, output_dtype=ax.int32)
    prob_fp32 = ax.dsl.index_select(probs.reshape(-1), prob_idx, dim=0).reshape(lanes, 1)
    sink_off = ax.dsl.mul(ax.dsl.sub(pad_row_i32, tokens, output_dtype=ax.int32), padded, output_dtype=ax.int32)
    targets = ax.dsl.add(tokens, sink_off, output_dtype=ax.int32)

    ax.dsl.index_select(x, tokens[owned_lanes], dim=0, r=inputs_sh[owned_lanes])
    publish(inputs_sh)

    g_tail = slice(gate_start + 512, gate_start + 576)
    u_tail = slice(up_start + 512, up_start + 576)
    ax.dsl.dynamic_ld(
        expert_gate_up[:, :, g_tail], eid, dim=(0,),
        r=pair_w_sh[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_k),
    )
    ax.dsl.dynamic_ld(
        expert_gate_up[:, :, u_tail], eid, dim=(0,),
        r=pair_w_sh[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_k),
    )
    ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, g_tail], eid, dim=(0,),
        r=pair_s_sh[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_scale_k),
    )
    ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, u_tail], eid, dim=(0,),
        r=pair_s_sh[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_scale_k),
    )
    publish(pair_w_sh, pair_s_sh)
    return eid, prob_fp32, targets


def _run_bucket_gate_up(
    inputs_sh, eid, prob_fp32, pair_w_sh, pair_s_sh, *,
    core: int, shard, lanes: int, half_lanes: int, intermediate: int,
    inner, gate_start: int, up_start: int, gate_blocks: int, gate_k: int, gate_scale_k: int,
    expert_gate_up, expert_gate_up_scale, gate_scale2, zero_bf16, gate_limit,
):
    """Execute paired-core OC=256 tail + 2x OC=256 main Gate/Up + 5x OC=256 Down."""
    routed_mid = ax.dsl.create_tensor((lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
    sc_sh_shape = (4, gate_blocks, 512, gate_scale_k)
    gate_sc_sh = ax.dsl.create_tensor(sc_sh_shape, expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM)
    up_sc_sh = ax.dsl.create_tensor(sc_sh_shape, expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM)
    wgate_sh = ax.dsl.create_tensor((4, lanes, 256), ax.fp32, ax.MemoryType.SHARED_OCM)

    # 1. Paired-core tail sharing: OC=256 (93.4% CONV EU peak!) on half_lanes rows per core.
    first_core = (core // 2) * 2
    peers = slice(first_core, first_core + 2)
    first_row = (core % 2) * half_lanes
    t_rows = slice(first_row, first_row + half_lanes)
    pair_acc = ax.dsl.create_tensor((half_lanes, 256), ax.bf16)
    ax.dsl.expand(zero_bf16, shape=pair_acc.shape, r=pair_acc)
    for blk in range(gate_blocks):
        b = slice(blk, blk + 1)
        k_sl = slice(blk * gate_k, (blk + 1) * gate_k)
        _nmc_matmul(
            inputs_sh[t_rows, k_sl],
            pair_w_sh[:, b, peers].reshape(256, gate_k),
            pair_s_sh[:, b, peers].reshape(256, gate_scale_k),
            pair_acc,
            gate_scale2,
        )
    for partner in range(2):
        beg = 128 * partner
        dst = 576 * (first_core + partner) + 512
        tg = _clipped_silu_lut(pair_acc[:, beg : beg + 64], gate_limit)
        tu = ax.dsl.clip(pair_acc[:, beg + 64 : beg + 128], min=-GATE_CLIP_LIMIT, max=GATE_CLIP_LIMIT)
        tmid = ax.dsl.mul(tg, tu, output_dtype=ax.fp32)
        ax.dsl.mul(tmid, prob_fp32[t_rows], output_dtype=ax.bf16, r=routed_mid[t_rows, dst : dst + 64])

    # 2. Main 512 Gate/Up cols (2 x OC=256 NMC), scales & weighted_gate in SHARED_OCM.
    g_main = slice(gate_start, gate_start + 512)
    u_main = slice(up_start, up_start + 512)
    sc_r_shape = (1, gate_blocks, 512, gate_scale_k)
    ax.dsl.dynamic_ld(expert_gate_up_scale[:, :, g_main], eid, dim=(0,), r=gate_sc_sh[shard].reshape(*sc_r_shape))
    ax.dsl.dynamic_ld(expert_gate_up_scale[:, :, u_main], eid, dim=(0,), r=up_sc_sh[shard].reshape(*sc_r_shape))
    g_sc = gate_sc_sh[shard].reshape(gate_blocks, 512, gate_scale_k)
    u_sc = up_sc_sh[shard].reshape(gate_blocks, 512, gate_scale_k)
    wgate = wgate_sh[shard].reshape(lanes, 256)

    for oc_off in (0, 256):
        loc_oc = slice(oc_off, oc_off + 256)
        gate_acc = ax.dsl.create_tensor((lanes, 256), ax.bf16)
        ax.dsl.expand(zero_bf16, shape=gate_acc.shape, r=gate_acc)
        g_oc = slice(gate_start + oc_off, gate_start + oc_off + 256)
        for blk in range(gate_blocks):
            b = slice(blk, blk + 1)
            k_sl = slice(blk * gate_k, (blk + 1) * gate_k)
            gw = ax.dsl.dynamic_ld(
                expert_gate_up[:, b, g_oc], eid, dim=(0,), output_shape=(1, 1, 256, gate_k)
            ).reshape(256, gate_k)
            _nmc_matmul(inputs_sh[:, k_sl], gw, g_sc[b, loc_oc].reshape(256, gate_scale_k), gate_acc, gate_scale2)
        g_act = _clipped_silu_lut(gate_acc, gate_limit)
        ax.dsl.mul(g_act, prob_fp32, output_dtype=ax.fp32, r=wgate)

        up_acc = ax.dsl.create_tensor((lanes, 256), ax.bf16)
        ax.dsl.expand(zero_bf16, shape=up_acc.shape, r=up_acc)
        u_oc = slice(up_start + oc_off, up_start + oc_off + 256)
        for blk in range(gate_blocks):
            b = slice(blk, blk + 1)
            k_sl = slice(blk * gate_k, (blk + 1) * gate_k)
            uw = ax.dsl.dynamic_ld(
                expert_gate_up[:, b, u_oc], eid, dim=(0,), output_shape=(1, 1, 256, gate_k)
            ).reshape(256, gate_k)
            _nmc_matmul(inputs_sh[:, k_sl], uw, u_sc[b, loc_oc].reshape(256, gate_scale_k), up_acc, gate_scale2)
        u_clip = ax.dsl.clip(up_acc, min=-GATE_CLIP_LIMIT, max=GATE_CLIP_LIMIT)
        dst_first = inner.start + oc_off
        ax.dsl.mul(wgate, u_clip, output_dtype=ax.bf16, r=routed_mid[:, dst_first : dst_first + 256])

    return routed_mid, gate_sc_sh, up_sc_sh, wgate_sh


def _run_bucket_down_scatter(
    out, routed_mid, inputs_sh, gate_sc_sh, up_sc_sh, wgate_sh, eid, targets, *,
    shard, lanes: int, outputs, down_blocks: int, down_k: int, down_width: int,
    down_scale_k: int, down_scale_bytes: int, down_scale_flat, expert_down, down_scale2, zero_bf16,
):
    # 3. Down (5 x OC=256 NMC) + single 256-col index_add (4x fewer scatter jobs!).
    down_scales = ax.dsl.dynamic_ld(
        down_scale_flat[:, :, shard], eid, dim=(0,),
        output_shape=(1, down_blocks, 1, down_scale_bytes),
    ).reshape(down_blocks, down_width, down_scale_k)
    panel0 = ax.dsl.create_tensor((lanes, DOWN_PANEL_OC), ax.bf16)
    ax.dsl.expand(zero_bf16, shape=panel0.shape, r=panel0)
    publish(routed_mid, inputs_sh, gate_sc_sh, up_sc_sh, wgate_sh)

    for p_idx, oc_s in enumerate(range(outputs.start, outputs.stop, DOWN_PANEL_OC)):
        oc_e = oc_s + DOWN_PANEL_OC
        loc_col = slice(oc_s - outputs.start, oc_e - outputs.start)
        panel = panel0 if p_idx == 0 else ax.dsl.create_tensor((lanes, DOWN_PANEL_OC), ax.bf16)
        if p_idx > 0:
            ax.dsl.expand(zero_bf16, shape=panel.shape, r=panel)
        for blk in range(down_blocks):
            b = slice(blk, blk + 1)
            k_sl = slice(blk * down_k, (blk + 1) * down_k)
            dw = ax.dsl.dynamic_ld(
                expert_down[:, b, oc_s:oc_e], eid, dim=(0,), output_shape=(1, 1, DOWN_PANEL_OC, down_k)
            ).reshape(DOWN_PANEL_OC, down_k)
            _nmc_matmul(
                routed_mid[:, k_sl], dw,
                down_scales[b, loc_col].reshape(DOWN_PANEL_OC, down_scale_k), panel, down_scale2,
            )
        ax.dsl.index_add(panel, targets, dim=0, r=out[:, loc_col])
    return out


def _build_active_bucket_schedule(ids, experts: int, rank: int, rows: int, lanes: int):
    """Compact all active (expert, bucket_offset) jobs for this EP rank."""
    zero_i32 = scalar(0, ax.int32)
    slot_map = expert_slot_map(ids, experts, first_expert=rank * experts)
    activity = ax.dsl.sum(ax.dsl.minimum(slot_map, scalar(1, ax.uint8)), dim=1, output_dtype=ax.int32)
    buckets = ((rows + lanes - 1) // lanes + 7) // 8 * 8
    offsets = np.arange(buckets, dtype=np.int32) * lanes
    remaining = ax.dsl.sub(activity.reshape(experts, 1), ax.dsl.from_numpy(offsets.reshape(1, buckets)))
    jobs, active_count = ax.dsl.nonzero(ax.dsl.maximum(remaining, zero_i32).reshape(-1))
    id_map = ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets))
    offset_map = ax.dsl.from_numpy(np.tile(offsets, experts))
    return slot_map, jobs, active_count, id_map, offset_map


def routed_macro_prefill_nmc(
    x, ids, probs, gate_weights, down_weights, accumulator, rank: int, *, lanes: int = 128,
):
    """Wave-10 V2 Cross-Bucket Pipelined Prefill MoE (MR !10033 paired-core tail + SHARED_OCM overlap)."""
    assert lanes in (64, 128), f"Unsupported lanes={lanes}"
    rows, hidden = x.shape
    expert_gate_up, expert_gate_up_scale = gate_weights
    expert_down, expert_down_scale = down_weights
    experts, gate_blocks, gate_up_width, gate_k = expert_gate_up.shape
    gate_scale_k = expert_gate_up_scale.shape[-1]
    down_blocks, down_k = expert_down.shape[1], expert_down.shape[-1]
    down_scale_k = expert_down_scale.shape[-1]
    intermediate, core = gate_up_width // 2, ax.program_id(0)
    shard, inner, outputs = slice(core, core + 1), token_slice(core, 4, intermediate), token_slice(core, 4, hidden)
    gate_start, up_start, down_width = 2 * inner.start, 2 * inner.start + 576, outputs.stop - outputs.start
    down_scale_bytes = down_width * down_scale_k
    down_scale_flat = expert_down_scale.reshape(experts, down_blocks, 4, down_scale_bytes)
    gate_scale2, down_scale2 = linear_opt.scale2_of(expert_gate_up_scale), linear_opt.scale2_of(expert_down_scale)
    zero_bf16, gate_limit = ax.dsl.zeros((1,), ax.bf16), ax.dsl.full((1,), ax.fp32, fill_value=GATE_CLIP_LIMIT)
    zero_i32, one_i32 = scalar(0, ax.int32), scalar(1, ax.int32)
    lane_ids = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
    half_lanes, owned_lanes = lanes // 2, token_slice(core, 4, lanes)

    slot_map, jobs, active_count, id_map, offset_map = _build_active_bucket_schedule(ids, experts, rank, rows, lanes)

    prime_kw = dict(
        jobs=jobs, id_map=id_map, offset_map=offset_map, lane_ids=lane_ids, slot_map=slot_map,
        probs=probs, x=x, expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
        rows=rows, lanes=lanes, owned_lanes=owned_lanes, shard=shard, gate_start=gate_start,
        up_start=up_start, gate_blocks=gate_blocks, gate_k=gate_k, gate_scale_k=gate_scale_k,
    )
    gu_kw = dict(
        core=core, shard=shard, lanes=lanes, half_lanes=half_lanes, intermediate=intermediate,
        inner=inner, gate_start=gate_start, up_start=up_start, gate_blocks=gate_blocks,
        gate_k=gate_k, gate_scale_k=gate_scale_k, expert_gate_up=expert_gate_up,
        expert_gate_up_scale=expert_gate_up_scale, gate_scale2=gate_scale2, zero_bf16=zero_bf16, gate_limit=gate_limit,
    )
    dn_kw = dict(
        shard=shard, lanes=lanes, outputs=outputs, down_blocks=down_blocks, down_k=down_k,
        down_width=down_width, down_scale_k=down_scale_k, down_scale_bytes=down_scale_bytes,
        down_scale_flat=down_scale_flat, expert_down=expert_down, down_scale2=down_scale2, zero_bf16=zero_bf16,
    )
    _prime_bucket = lambda ni, i_sh, pw, ps: _prime_routed_bucket(ni, i_sh, pw, ps, **prime_kw)
    def _consume_bucket(out, i_sh, eid, pr, tg, pw, ps):
        rm, gs, us, wg = _run_bucket_gate_up(i_sh, eid, pr, pw, ps, **gu_kw)
        return _run_bucket_down_scatter(out, rm, i_sh, gs, us, wg, eid, tg, **dn_kw)

    def step_bucket(loop_idx, out, inputs_sh, eid, prob_fp32, targets, pair_w_sh, pair_s_sh):
        out = _consume_bucket(out, inputs_sh, eid, prob_fp32, targets, pair_w_sh, pair_s_sh)
        next_idx = ax.dsl.add(loop_idx, one_i32, output_dtype=ax.int32)
        n_eid, n_prob, n_targets = _prime_bucket(next_idx, inputs_sh, pair_w_sh, pair_s_sh)
        return out, inputs_sh, n_eid, n_prob, n_targets, pair_w_sh, pair_s_sh

    def nonempty(n, out):
        inputs_sh = ax.dsl.create_tensor((lanes, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        pair_w_sh = ax.dsl.create_tensor(
            (1, gate_blocks, 4, 128, gate_k), expert_gate_up.dtype, ax.MemoryType.SHARED_OCM
        )
        pair_s_sh = ax.dsl.create_tensor(
            (1, gate_blocks, 4, 128, gate_scale_k), expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM
        )
        eid0, prob0, tgt0 = _prime_bucket(zero_i32, inputs_sh, pair_w_sh, pair_s_sh)
        last = ax.dsl.sub(ax.dsl.cast(n, dtype=ax.int32), one_i32, output_dtype=ax.int32)
        out, inputs_sh, eid_f, prob_f, tgt_f, pair_w_sh, pair_s_sh = ax.dsl.range(
            zero_i32, zero_i32, last, one_i32,
            step_bucket, out, inputs_sh, eid0, prob0, tgt0, pair_w_sh, pair_s_sh,
        )
        out = _consume_bucket(out, inputs_sh, eid_f, prob_f, tgt_f, pair_w_sh, pair_s_sh)
        return n, out

    def empty(n, out):
        return n, out

    _, total = ax.dsl.if_op(active_count, None, nonempty, empty, active_count, accumulator)
    return total
