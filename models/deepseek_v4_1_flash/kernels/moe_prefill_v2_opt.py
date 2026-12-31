"""DDR-Accumulate MoE Prefill Kernel (v2) for DeepSeek-V4.1-Flash (4xAX8860, NVFP4/MXFP4).

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels edits).

Why v2 breaks the T=2048 weight-load wall:
  Baseline keeps BF16 token_acc[T+1, 1280] in 7 MiB Private OCM (5.00 MiB at T=2048),
  blocking T=4096 (10.0 MiB) / T=8192 (20.0 MiB) and starving Private OCM during Shared
  Expert and routed Down. Moving token accumulation to DDR partial_ddr[T+1, 5120] frees
  5.00 MiB/core Private OCM and amortizes the 1.911 GB/layer local expert weights across
  T=4096 (-47% weight passes) or T=8192 (-66% weight passes) tokens.

ASCII Dataflow (T=4096 or T=8192, lanes=128):
  x_packet[4, local*D+...] (DDR)
    |
    +--> [1] Shared Expert (512-row chunks, 0 MiB OCM acc -> 0 ddr_swap)
    |          -> store directly into partial_ddr[:T, cols] + zero sink row T
    |
    +--> [2] Routing & SlotMap in SHARED_OCM (native TENG ax.dsl.nonzero compaction)
    |
    +--> [3] Routed Expert Loop (128-row buckets):
               - Cooperative x_packet gather -> inputs[128, 5120] (SHARED_OCM)
               - Pair-tail (OC=256) + 512-ch main Gate/Up (scales in Private OCM)
                 -> routed_middle[128, 2304] (SHARED_OCM)
               - Overlapped DDR acc gather: old_acc = index_select(partial_ddr[:, cols], targets)
                 (2560 B/row bursts across both SDMAs, ~99% peak SDMA BW)
               - Down: 4x contiguous [1280, 576] dynamic_ld -> linear(output_add_assign=True, r=old_acc)
               - DDR acc scatter: select_scatter(old_acc, targets, dim=0, r=partial_ddr[:, cols])
                 Invariant: live lanes in one expert bucket have strictly distinct token IDs;
                 padded lanes redirect to discard sink row T (0 write races).
"""

from __future__ import annotations

from math import gcd

import numpy as np

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from .mega_nvfp4.common_nvfp4 import (
    clipped_silu,
    linear,
    publish,
    ring_all_gather,
    ring_reduce_scatter,
    scale_group_of,
)

BUCKET_LANES = 128
DOWN_OC_TILE = 256
SHARED_CHUNK_ROWS = 512
SHARED_GATE_UP_IC_TILE = 640
SHARED_INNER_TOTAL = 576
ROUTED_INNER_TOTAL = 2304
ROUTED_INNER_PER_CORE = 576


def _load_shared_weights(
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    core: int, cols: slice, hidden: int,
):
    """Load shared-expert main Gate/Up (Private OCM), 16-pair tails (SHARED_OCM), and Down shard."""
    shard = slice(core, core + 1)
    scale_cols = hidden // scale_group_of(shared_gate_up_scale)
    main_w = ax.dsl.create_tensor((256, hidden), shared_gate_up.dtype)
    main_s = ax.dsl.create_tensor((256, scale_cols), shared_gate_up_scale.dtype)
    tail_w = ax.dsl.create_tensor((2, 4, 16, hidden), shared_gate_up.dtype, ax.MemoryType.SHARED_OCM)
    tail_s = ax.dsl.create_tensor((2, 4, 16, scale_cols), shared_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM)

    shared_k, shared_sk = shared_gate_up.shape[-1], shared_gate_up_scale.shape[-1]
    for blk in range(shared_gate_up.shape[1]):
        b, k = slice(blk, blk + 1), slice(blk * shared_k, (blk + 1) * shared_k)
        ax.dsl.load(shared_gate_up[shard, b, :128].reshape(128, shared_k), r=main_w[:128, k])
        ax.dsl.load(shared_gate_up[shard, b, 144:272].reshape(128, shared_k), r=main_w[128:, k])
        ax.dsl.load(shared_gate_up[shard, b, 128:144].reshape(1, 1, 16, shared_k), r=tail_w[:1, shard, :, k])
        ax.dsl.load(shared_gate_up[shard, b, 272:].reshape(1, 1, 16, shared_k), r=tail_w[1:, shard, :, k])
    for blk in range(shared_gate_up_scale.shape[1]):
        b, k = slice(blk, blk + 1), slice(blk * shared_sk, (blk + 1) * shared_sk)
        ax.dsl.load(shared_gate_up_scale[shard, b, :128].reshape(128, shared_sk), r=main_s[:128, k])
        ax.dsl.load(shared_gate_up_scale[shard, b, 144:272].reshape(128, shared_sk), r=main_s[128:, k])
        ax.dsl.load(shared_gate_up_scale[shard, b, 128:144].reshape(1, 1, 16, shared_sk), r=tail_s[:1, shard, :, k])
        ax.dsl.load(shared_gate_up_scale[shard, b, 272:].reshape(1, 1, 16, shared_sk), r=tail_s[1:, shard, :, k])
    publish(tail_w, tail_s)

    down_w = ax.dsl.load(shared_down[cols])
    down_s = ax.dsl.load(shared_down_scale[cols])
    return main_w, main_s, tail_w.reshape(128, hidden), tail_s.reshape(128, scale_cols), down_w, down_s


def _run_shared_expert_to_ddr(
    x_packet, shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale, partial_ddr,
    *, rows: int, hidden: int, core: int, cols: slice, zero_bf16, gate_limit,
) -> None:
    """Compute Shared Expert in bounded 512-row chunks and write BF16[rows+1, D/4] directly to DDR."""
    local_rows = rows // 4
    chunk_rows = min(SHARED_CHUNK_ROWS, local_rows)
    chunks_per_peer, total_chunks = local_rows // chunk_rows, 4 * (local_rows // chunk_rows)
    sub_len = chunk_rows // 4
    sub_rows = slice(core * sub_len, (core + 1) * sub_len)
    col_width = cols.stop - cols.start

    main_w, main_s, tail_w, tail_s, down_w, down_s = _load_shared_weights(
        shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale, core, cols, hidden
    )
    chunk_in = ax.dsl.create_tensor((chunk_rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    chunk_mid = ax.dsl.create_tensor((chunk_rows, SHARED_INNER_TOTAL), ax.bf16, ax.MemoryType.SHARED_OCM)
    main_out = ax.dsl.create_tensor((chunk_rows, 256), ax.bf16)
    tail_out = ax.dsl.create_tensor((sub_len, 128), ax.bf16)
    sw_gate = ax.dsl.create_tensor((sub_len, 128), ax.fp32)
    sw_up = ax.dsl.create_tensor((sub_len, 128), ax.bf16)
    chunk_out = ax.dsl.create_tensor((chunk_rows, col_width), ax.bf16)
    main_cols = slice(core * 144, core * 144 + 128)

    def _peer_view(cidx: int):
        peer, off = cidx // chunks_per_peer, (cidx % chunks_per_peer) * chunk_rows
        return x_packet[peer : peer + 1, : local_rows * hidden].reshape(local_rows, hidden)[off : off + chunk_rows]

    ax.dsl.load(_peer_view(0)[sub_rows], r=chunk_in[sub_rows])
    publish(chunk_in)
    for cidx in range(total_chunks):
        row_sl = slice(cidx * chunk_rows, (cidx + 1) * chunk_rows)
        ax.dsl.expand(zero_bf16, shape=main_out.shape, r=main_out)
        ax.dsl.expand(zero_bf16, shape=tail_out.shape, r=tail_out)
        linear(chunk_in, main_w, main_s, k_tile=SHARED_GATE_UP_IC_TILE, output_dtype=ax.bf16, output_add_assign=True, r=main_out)
        for r0 in range(0, chunk_rows, sub_len):
            tile = slice(r0, r0 + sub_len)
            clipped_silu(main_out[tile, :128], gate_limit, r=sw_gate)
            ax.dsl.clip(main_out[tile, 128:], min=-10, max=10, r=sw_up)
            ax.dsl.mul(sw_gate, sw_up, output_dtype=ax.bf16, r=chunk_mid[tile, main_cols])
        linear(chunk_in[sub_rows], tail_w, tail_s, k_tile=SHARED_GATE_UP_IC_TILE, output_dtype=ax.bf16, output_add_assign=True, r=tail_out)
        if cidx + 1 < total_chunks:
            ax.dsl.load(_peer_view(cidx + 1)[sub_rows], r=chunk_in[sub_rows])
        tail_act = clipped_silu(tail_out[:, :64], gate_limit)
        ax.dsl.clip(tail_out[:, 64:], min=-10, max=10, r=sw_up[:, :64])
        for part in range(4):
            p_cols = slice(part * 16, (part + 1) * 16)
            ax.dsl.mul(tail_act[:, p_cols], sw_up[:, p_cols], output_dtype=ax.bf16, r=chunk_mid[sub_rows, part * 144 + 128 : (part + 1) * 144])
        publish(chunk_mid)
        for start in range(0, col_width, DOWN_OC_TILE):
            oc = slice(start, min(start + DOWN_OC_TILE, col_width))
            linear(chunk_mid, down_w[oc], down_s[oc], output_dtype=ax.bf16, r=chunk_out[:, oc])
        ax.dsl.store(chunk_out, r=partial_ddr[row_sl, cols])
        if cidx + 1 < total_chunks:
            publish(chunk_in)

    # Zero trailing discard sink row (index=rows) written by padded routed lanes.
    ax.dsl.store(ax.dsl.expand(zero_bf16, shape=(1, col_width)), r=partial_ddr[rows : rows + 1, cols])


def _build_routing_tables(
    id_packet, prob_packet, *, rows: int, hidden: int, experts: int, rank: int, core: int, zero_i32, one_tag,
):
    """Build SHARED_OCM expert-major slot_map and active (expert, bucket) jobs via native ax.dsl.nonzero."""
    local_rows = rows // 4
    buckets = rows // BUCKET_LANES
    offsets = np.arange(buckets, dtype=np.int32) * BUCKET_LANES
    shard = slice(core, core + 1)
    region = slice(core * local_rows, (core + 1) * local_rows)
    id_start = local_rows * hidden // 2
    routes_per_peer = local_rows * EXPERTS_PER_TOKEN
    prob_start = id_start + routes_per_peer

    ids = ax.dsl.create_tensor((rows, EXPERTS_PER_TOKEN), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor((rows * EXPERTS_PER_TOKEN,), ax.fp32, ax.MemoryType.SHARED_OCM).reshape(rows, EXPERTS_PER_TOKEN)
    ax.dsl.load(id_packet[shard, id_start:prob_start].reshape(local_rows, EXPERTS_PER_TOKEN), r=ids[region])
    ax.dsl.load(prob_packet[shard, prob_start : prob_start + routes_per_peer].reshape(local_rows, EXPERTS_PER_TOKEN), r=probs[region])
    publish(ids, probs)

    flat = ax.dsl.create_tensor(((experts + 2) * rows,), ax.uint8, ax.MemoryType.SHARED_OCM)
    if core == 0:
        expert_offset = ax.dsl.full((1,), ax.int32, fill_value=1 - rank * experts)
        row_stride = ax.dsl.full((1,), ax.int32, fill_value=rows)
        token_ids = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32).reshape(-1, 1))
        zero_tag = ax.dsl.zeros((1,), ax.uint8)
        slot_tags_const = [ax.dsl.full((rows,), ax.uint8, fill_value=s + 1) for s in range(EXPERTS_PER_TOKEN)]
        local_ids = ax.dsl.clip(ax.dsl.add(ids, expert_offset), min=0, max=experts + 1)
        route_offsets = ax.dsl.add(ax.dsl.mul(local_ids, row_stride), token_ids)
        ax.dsl.expand(zero_tag, shape=flat.shape, r=flat)
        for slot, tags in enumerate(slot_tags_const):
            ax.dsl.scatter(tags, route_offsets[:, slot : slot + 1].reshape(rows), dim=0, r=flat)
    publish(flat)

    slot_map = flat.reshape(experts + 2, rows)[1 : experts + 1]
    activity = ax.dsl.sum(ax.dsl.minimum(slot_map, one_tag), dim=1, output_dtype=ax.int32)
    occupied = ax.dsl.maximum(ax.dsl.sub(activity.reshape(experts, 1), ax.dsl.from_numpy(offsets.reshape(1, buckets))), zero_i32)
    # I32[E*B] active (expert, bucket) descriptors and U32[1] active bucket count (native nonzero).
    jobs, active_count = ax.dsl.nonzero(occupied.reshape(-1))
    return slot_map, probs, jobs, active_count


def _build_bucket_constants(rows: int, hidden: int, experts: int, x_packet_cols: int) -> dict:
    """Create static index constants reused across all native-nonzero routed expert buckets."""
    local_rows = rows // 4
    buckets = rows // BUCKET_LANES
    line_width = gcd(hidden, x_packet_cols)
    pieces = hidden // line_width
    peer_lines = x_packet_cols // line_width
    source_rank, local_row = np.divmod(np.arange(rows, dtype=np.int32), local_rows)
    offsets = np.arange(buckets, dtype=np.int32) * BUCKET_LANES
    return {
        "line_width": line_width,
        "pieces": pieces,
        "zero_bf16": ax.dsl.zeros((1,), ax.bf16),
        "gate_limit": ax.dsl.full((1,), ax.fp32, fill_value=10),
        "zero_i32": ax.dsl.zeros((1,), ax.int32),
        "one_i32": ax.dsl.ones((1,), ax.int32),
        "one_tag": ax.dsl.ones((1,), ax.uint8),
        "slots_per_tok": ax.dsl.full((1,), ax.int32, fill_value=EXPERTS_PER_TOKEN),
        "padding_row": ax.dsl.full((1,), ax.int32, fill_value=rows),
        "lane_ids": ax.dsl.from_numpy(np.arange(BUCKET_LANES, dtype=np.int32)),
        "first_line": ax.dsl.from_numpy(source_rank * peer_lines + local_row * pieces),
        "line_offsets": ax.dsl.from_numpy(np.arange(pieces, dtype=np.int32)),
        "expert_ids": ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets)),
        "bucket_starts": ax.dsl.from_numpy(np.tile(offsets, experts)),
    }


def _prepare_next_bucket(
    next_index, inputs, pair_w, pair_s, *,
    jobs, slot_map, probs, x_packet, expert_gate_up, expert_gate_up_scale,
    rows: int, core: int, consts: dict,
):
    """Compact next bucket tokens via native ax.dsl.nonzero, cooperatively gather x_packet, prefetch tail weights."""
    shard = slice(core, core + 1)
    bucket_rows = slice(core * (BUCKET_LANES // 4), (core + 1) * (BUCKET_LANES // 4))
    gate_blocks, gate_k = expert_gate_up.shape[1], expert_gate_up.shape[-1]
    gate_sk = expert_gate_up_scale.shape[-1]
    gate_tail = slice(2 * core * ROUTED_INNER_PER_CORE + 512, 2 * core * ROUTED_INNER_PER_CORE + 576)
    up_tail = slice(gate_tail.start + ROUTED_INNER_PER_CORE, gate_tail.stop + ROUTED_INNER_PER_CORE)

    code = ax.dsl.index_select(jobs, next_index, dim=0)
    expert = ax.dsl.index_select(consts["expert_ids"], code, dim=0)
    offset = ax.dsl.index_select(consts["bucket_starts"], code, dim=0)
    slot_tags = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
    # I32[T] active token indices and U32[1] count via native TENG nonzero (full-row silicon-safe).
    token_ids, count = ax.dsl.nonzero(slot_tags)
    last_live = ax.dsl.sub(count.view(ax.int32), consts["one_i32"], output_dtype=ax.int32)
    places = ax.dsl.add(offset, consts["lane_ids"])
    padded = ax.dsl.clip(ax.dsl.sub(places, last_live), min=0, max=1)
    tokens = ax.dsl.index_select(token_ids, ax.dsl.minimum(places, last_live), dim=0)

    slot = ax.dsl.sub(ax.dsl.index_select(slot_tags, tokens, dim=0), consts["one_i32"], output_dtype=ax.int32)
    prob_idx = ax.dsl.add(ax.dsl.mul(tokens, consts["slots_per_tok"]), slot)
    probability = ax.dsl.index_select(probs.reshape(-1), prob_idx, dim=0).reshape(BUCKET_LANES, 1)
    targets = ax.dsl.add(tokens, ax.dsl.mul(ax.dsl.sub(consts["padding_row"], tokens), padded))

    base = ax.dsl.index_select(consts["first_line"], tokens[bucket_rows], dim=0)
    lines = ax.dsl.add(base.reshape(-1, 1), consts["line_offsets"])
    dest = inputs[bucket_rows].reshape(bucket_rows.stop - bucket_rows.start, consts["pieces"], consts["line_width"])
    ax.dsl.index_select(x_packet.reshape(-1, consts["line_width"]), lines, dim=0, r=dest)
    publish(inputs)

    ax.dsl.dynamic_ld(expert_gate_up[:, :, gate_tail], expert, dim=(0,), r=pair_w[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_k))
    ax.dsl.dynamic_ld(expert_gate_up[:, :, up_tail], expert, dim=(0,), r=pair_w[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_k))
    ax.dsl.dynamic_ld(expert_gate_up_scale[:, :, gate_tail], expert, dim=(0,), r=pair_s[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_sk))
    ax.dsl.dynamic_ld(expert_gate_up_scale[:, :, up_tail], expert, dim=(0,), r=pair_s[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_sk))
    publish(pair_w, pair_s)
    return inputs, expert, probability, targets, pair_w, pair_s


def _compute_pair_tail(
    inputs, probability, pair_weight, pair_scale, routed_middle, *, core: int, zero_bf16, gate_limit,
) -> None:
    """Compute paired 64-ch tail Gate/Up at OC=256 (M=64 per partner core) into SHARED_OCM."""
    gate_blocks, gate_k, gate_sk = pair_weight.shape[1], pair_weight.shape[-1], pair_scale.shape[-1]
    half_lanes = BUCKET_LANES // 2
    pair_acc = ax.dsl.expand(zero_bf16, shape=(half_lanes, 256))
    first_core = (core // 2) * 2
    peers = slice(first_core, first_core + 2)
    tail_rows = slice((core % 2) * half_lanes, ((core % 2) + 1) * half_lanes)

    for blk in range(gate_blocks):
        b, k = slice(blk, blk + 1), slice(blk * gate_k, (blk + 1) * gate_k)
        linear(
            inputs[tail_rows, k], pair_weight[:, b, peers].reshape(256, gate_k),
            pair_scale[:, b, peers].reshape(256, gate_sk), output_dtype=ax.bf16, output_add_assign=True, r=pair_acc,
        )
    for partner in range(2):
        begin, dst = 128 * partner, ROUTED_INNER_PER_CORE * (first_core + partner) + 512
        tg = clipped_silu(pair_acc[:, begin : begin + 64], gate_limit)
        tu = ax.dsl.clip(pair_acc[:, begin + 64 : begin + 128], min=-10, max=10)
        tmid = ax.dsl.mul(tg, tu, output_dtype=ax.fp32)
        ax.dsl.mul(tmid, probability[tail_rows], output_dtype=ax.bf16, r=routed_middle[tail_rows, dst : dst + 64])


def _compute_main_gate_up(
    inputs, expert, probability, expert_gate_up, expert_gate_up_scale, routed_middle,
    *, core: int, zero_bf16, gate_limit,
) -> None:
    """Compute 512 main Gate/Up channels with scales & weighted_gate resident in Private OCM."""
    inner_start = core * ROUTED_INNER_PER_CORE
    gate_start, up_start = 2 * inner_start, 2 * inner_start + ROUTED_INNER_PER_CORE
    gate_blocks, gate_k, gate_sk = expert_gate_up.shape[1], expert_gate_up.shape[-1], expert_gate_up_scale.shape[-1]

    gate_scales = ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, gate_start : gate_start + 512], expert, dim=(0,), output_shape=(1, gate_blocks, 512, gate_sk),
    ).reshape(gate_blocks, 512, gate_sk)
    up_scales = ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, up_start : up_start + 512], expert, dim=(0,), output_shape=(1, gate_blocks, 512, gate_sk),
    ).reshape(gate_blocks, 512, gate_sk)
    weighted_gate = ax.dsl.create_tensor((BUCKET_LANES, 256), ax.fp32)

    for start in (0, 256):
        local_oc = slice(start, start + 256)
        gate_acc = ax.dsl.expand(zero_bf16, shape=(BUCKET_LANES, 256))
        oc_g = slice(gate_start + start, gate_start + start + 256)
        for blk in range(gate_blocks):
            b, k = slice(blk, blk + 1), slice(blk * gate_k, (blk + 1) * gate_k)
            gw = ax.dsl.dynamic_ld(expert_gate_up[:, b, oc_g], expert, dim=(0,), output_shape=(1, 1, 256, gate_k)).reshape(256, gate_k)
            linear(inputs[:, k], gw, gate_scales[b, local_oc].reshape(256, gate_sk), output_dtype=ax.bf16, output_add_assign=True, r=gate_acc)
        ax.dsl.mul(clipped_silu(gate_acc, gate_limit), probability, output_dtype=ax.fp32, r=weighted_gate)

        up_acc = ax.dsl.expand(zero_bf16, shape=(BUCKET_LANES, 256))
        oc_u = slice(up_start + start, up_start + start + 256)
        for blk in range(gate_blocks):
            b, k = slice(blk, blk + 1), slice(blk * gate_k, (blk + 1) * gate_k)
            uw = ax.dsl.dynamic_ld(expert_gate_up[:, b, oc_u], expert, dim=(0,), output_shape=(1, 1, 256, gate_k)).reshape(256, gate_k)
            linear(inputs[:, k], uw, up_scales[b, local_oc].reshape(256, gate_sk), output_dtype=ax.bf16, output_add_assign=True, r=up_acc)
        dst_col = inner_start + start
        ax.dsl.mul(weighted_gate, ax.dsl.clip(up_acc, min=-10, max=10), output_dtype=ax.bf16, r=routed_middle[:, dst_col : dst_col + 256])


def _compute_down_ddr_acc(
    routed_middle, expert, targets, down_scales, expert_down, acc_tile, out_ddr, *, cols: slice,
) -> None:
    """Accumulate Down directly onto prefetched acc_tile (4x contiguous loads) and scatter to DDR."""
    down_blocks, down_k, down_sk = expert_down.shape[1], expert_down.shape[-1], down_scales.shape[-1]
    col_width = cols.stop - cols.start

    for blk in range(down_blocks):
        b, k = slice(blk, blk + 1), slice(blk * down_k, (blk + 1) * down_k)
        # Contiguous [1280, 576] FP4 block load (360 KiB) cuts Down SDMA descriptors 5x (20 -> 4).
        dw = ax.dsl.dynamic_ld(expert_down[:, b, cols], expert, dim=(0,), output_shape=(1, 1, col_width, down_k)).reshape(col_width, down_k)
        ds = down_scales[b].reshape(col_width, down_sk)
        for start in range(0, col_width, DOWN_OC_TILE):
            lc = slice(start, start + DOWN_OC_TILE)
            linear(routed_middle[:, k], dw[lc], ds[lc], output_dtype=ax.bf16, output_add_assign=True, r=acc_tile[:, lc])
    ax.dsl.select_scatter(acc_tile, targets, dim=0, r=out_ddr[:, cols])


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_experts_prefill_v2(
    x_packet, id_packet, prob_packet,
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    expert_gate_up, expert_gate_up_scale, expert_down, expert_down_scale,
    partial_ddr, rank,
):
    """DDR-Accumulate EP4 MoE Prefill supporting T=2048/4096/8192 with 0 MiB OCM token_acc.

    IO Contract:
      partial_ddr: BF16[rows + 1, hidden] in DDR (row `rows` is a 10 KiB discard sink row).
      Caller consumes `partial_ddr[:rows]` for Ring ReduceScatter.
    """
    rows_plus1, hidden = partial_ddr.shape
    rows = rows_plus1 - 1
    assert rows % 4 == 0 and rows % BUCKET_LANES == 0
    core = ax.program_id(0)
    shard = slice(core, core + 1)
    cols = slice(core * (hidden // 4), (core + 1) * (hidden // 4))
    experts = expert_gate_up.shape[0]
    gate_blocks, gate_k, gate_sk = expert_gate_up.shape[1], expert_gate_up.shape[-1], expert_gate_up_scale.shape[-1]
    down_blocks, down_sk, down_width = expert_down.shape[1], expert_down_scale.shape[-1], cols.stop - cols.start
    down_scale_flat = expert_down_scale.reshape(experts, down_blocks, 4, down_width * down_sk)
    consts = _build_bucket_constants(rows, hidden, experts, x_packet.shape[1])

    _run_shared_expert_to_ddr(
        x_packet, shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale, partial_ddr,
        rows=rows, hidden=hidden, core=core, cols=cols, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"],
    )
    slot_map, probs, jobs, active_count = _build_routing_tables(
        id_packet, prob_packet, rows=rows, hidden=hidden, experts=experts, rank=rank, core=core,
        zero_i32=consts["zero_i32"], one_tag=consts["one_tag"],
    )

    def step_bucket(next_index, out_ddr, *state):
        if len(state) == 6:
            inputs, expert, probability, targets, pair_w, pair_s = state
            routed_middle = ax.dsl.create_tensor((BUCKET_LANES, ROUTED_INNER_TOTAL), ax.bf16, ax.MemoryType.SHARED_OCM)
            acc_tile = ax.dsl.index_select(out_ddr[:, cols], targets, dim=0)
            _compute_pair_tail(inputs, probability, pair_w, pair_s, routed_middle, core=core, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"])
            _compute_main_gate_up(inputs, expert, probability, expert_gate_up, expert_gate_up_scale, routed_middle, core=core, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"])
            down_scales = ax.dsl.dynamic_ld(
                down_scale_flat[:, :, shard], expert, dim=(0,), output_shape=(1, down_blocks, 1, down_width * down_sk)
            ).reshape(down_blocks, down_width, down_sk)
            publish(routed_middle, inputs)
            _compute_down_ddr_acc(routed_middle, expert, targets, down_scales, expert_down, acc_tile, out_ddr, cols=cols)
            if next_index is None:
                return out_ddr
        else:
            inputs, pair_w, pair_s = state
        nxt = _prepare_next_bucket(
            next_index, inputs, pair_w, pair_s, jobs=jobs, slot_map=slot_map, probs=probs, x_packet=x_packet,
            expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale, rows=rows, core=core, consts=consts,
        )
        return (out_ddr, *nxt)

    def run_buckets(n, out_ddr):
        inputs = ax.dsl.create_tensor((BUCKET_LANES, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        pair_w = ax.dsl.create_tensor((1, gate_blocks, 4, 128, gate_k), expert_gate_up.dtype, ax.MemoryType.SHARED_OCM)
        pair_s = ax.dsl.create_tensor((1, gate_blocks, 4, 128, gate_sk), expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM)
        out_ddr, *first = step_bucket(consts["zero_i32"], out_ddr, inputs, pair_w, pair_s)
        idx_var = ax.dsl.create_tensor((1,), ax.int32)
        out_ddr, *last = ax.dsl.range(idx_var, consts["one_i32"], n.view(ax.int32), consts["one_i32"], step_bucket, out_ddr, *first)
        step_bucket(None, out_ddr, *last)

    ax.dsl.if_op(active_count, partial_ddr, run_buckets, None, active_count, partial_ddr)
    return partial_ddr


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_mega_prefill_v2(
    moe_x, moe_i32,
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    expert_gate_up, expert_gate_up_scale, expert_down, expert_down_scale,
    moe_partial_ddr, sync_buf,
    v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1, v2_cw_2, v2_ccw_2,
    rank, local_rows, hidden, sig_base=1,
):
    """Fused 4-chip EP4 Prefill MoE v2 (T=4096/8192): AG2 -> moe_experts_prefill_v2 -> RS2."""
    core = ax.program_id(0)
    rows = 4 * local_rows
    x_elems = local_rows * hidden
    id_start = x_elems // 2
    prob_stop = id_start + 2 * local_rows * EXPERTS_PER_TOKEN
    streams = (ax.parallel.stream(), ax.parallel.stream()) if core == 0 else None

    ring_all_gather(
        ((moe_x, [(0, x_elems)]), (moe_i32, [(id_start, prob_stop)])),
        streams, (v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1), rank, core, sig_val=sig_base,
    )
    moe_experts_prefill_v2.func(
        x_packet=moe_x, id_packet=moe_i32, prob_packet=moe_i32.view(ax.fp32),
        shared_gate_up=shared_gate_up, shared_gate_up_scale=shared_gate_up_scale,
        shared_down=shared_down, shared_down_scale=shared_down_scale,
        expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
        expert_down=expert_down, expert_down_scale=expert_down_scale,
        partial_ddr=moe_partial_ddr, rank=rank,
    )
    ring_reduce_scatter(
        moe_partial_ddr[:rows], sync_buf, streams,
        (v2_cw_0, v2_ccw_0, v2_cw_1, v2_cw_2, v2_ccw_1, v2_ccw_2), rank, core, sig_val=sig_base + 1,
    )
    return moe_partial_ddr


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_mega_prefill_v2_nonzero(
    moe_x, moe_i32,
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    expert_gate_up, expert_gate_up_scale, expert_down, expert_down_scale,
    moe_partial, sync_buf,
    v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1, v2_cw_2, v2_ccw_2,
    rank, local_rows, hidden, sig_base=1,
):
    """Fused 4-chip EP4 Prefill MoE v2 + Native Nonzero (T=4096/8192): AG2 -> moe_experts_prefill_v2 -> RS2.

    Uses canonical parameter name `moe_partial` (BF16[4*local_rows+1, hidden]) so existing
    SET_IMM/SIG_IMM patch tables and runtime bindings work seamlessly without ABI changes.
    """
    core = ax.program_id(0)
    rows = 4 * local_rows
    x_elems = local_rows * hidden
    id_start = x_elems // 2
    prob_stop = id_start + 2 * local_rows * EXPERTS_PER_TOKEN
    streams = (ax.parallel.stream(), ax.parallel.stream()) if core == 0 else None

    ring_all_gather(
        ((moe_x, [(0, x_elems)]), (moe_i32, [(id_start, prob_stop)])),
        streams, (v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1), rank, core, sig_val=sig_base,
    )
    moe_experts_prefill_v2.func(
        x_packet=moe_x, id_packet=moe_i32, prob_packet=moe_i32.view(ax.fp32),
        shared_gate_up=shared_gate_up, shared_gate_up_scale=shared_gate_up_scale,
        shared_down=shared_down, shared_down_scale=shared_down_scale,
        expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
        expert_down=expert_down, expert_down_scale=expert_down_scale,
        partial_ddr=moe_partial, rank=rank,
    )
    ring_reduce_scatter(
        moe_partial[:rows], sync_buf, streams,
        (v2_cw_0, v2_ccw_0, v2_cw_1, v2_cw_2, v2_ccw_1, v2_ccw_2), rank, core, sig_val=sig_base + 1,
    )
    return moe_partial
