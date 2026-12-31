"""T=16384 Superchunk DDR-Accumulate MoE Prefill Kernel (HYB 256+128, Native Nonzero).

Self-contained kernel module for T=16384 EP4 MoE Prefill (4xAX8860, NVFP4/MXFP4).
Imports only read-only primitives from upstream ax-kernels and existing dsv41 kernels.

Key design points over T=4096/T=8192 moe_prefill_v2_opt:
  1. 2D flat expand: zero-init flat[(experts + 2) * rows] via 2D expand
     shape=(experts + 2, rows) so inner repeat stays at 16384 (outer broadcast via 0-stride),
     avoiding the 1D AxExpand 401407 element limit.
  2. Chunked 1-BODY ReduceScatter: ring_reduce_scatter_chunked splits each 20.0 MiB
     half-slice (2048x5120 BF16) into two 10.0 MiB (1024-row) shmem_get_accumulate
     transfers per round per direction (<= 16 MiB DMA_LINE_BYTES, strictly 0 branch ops).
  3. Weight-reusing HYB(256+128) two-loop execution:
     - Loop 1 (lanes=256): executes window [256*k, 256*(k+1)) iff activity[e] >= 256*k + 129
       (129..256 live tokens share one 19.9 MiB expert weight load -> compute-bound).
     - Loop 2 (lanes=128): executes trailing [256*n256, activity) iff 1 <= rem <= 128
       (avoids 256-lane padding overhead on small experts).
     - Core-local 256-OC Gate/Up pair tail in Private OCM keeps peak live SHARED_OCM
       at 5.53 MiB (< 6.0 MiB, swap_bytes == 0).

ASCII Dataflow (HYB 256+128, T=16384, D=5120, E=96):
  x_packet[4, local*D+...] (160.75 MiB symmetric AXSHMEM)
    |
    +--> [1] ring_all_gather (16 MiB chunked shmem_get, 1-BODY)
    +--> [2] Shared Expert (32 x 512-row chunks -> partial_ddr[:16384, cols] + zero sink row)
    +--> [3] Routing & SlotMap in SHARED_OCM (2D flat expand + native ax.dsl.nonzero):
               slot_map[96,16384] U8 (1.53 MiB) + probs[16384,6] FP32 (0.375 MiB)
               -> jobs_256 (activity >= 256*k + 129) & jobs_128 (1 <= rem <= 128)
    +--> [4] Loop 1 (lanes=256, inputs_256 + routed_middle_256 = 3.625 MiB SHARED_OCM)
    +--> [5] Loop 2 (lanes=128, OC=256 pair-tail runner, <= 5.125 MiB SHARED_OCM)
    +--> [6] ring_reduce_scatter_chunked (2 x 10.0 MiB shmem_get_accumulate/round, 1-BODY)
"""

from __future__ import annotations

from math import gcd

import numpy as np

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from .mega_nvfp4.common_nvfp4 import (
    CHIP_NUM,
    DMA_LINE_BYTES,
    clipped_silu,
    linear,
    publish,
    ring_all_gather,
)
from .moe_prefill_v2_opt import (
    BUCKET_LANES,
    ROUTED_INNER_PER_CORE,
    ROUTED_INNER_TOTAL,
    _compute_down_ddr_acc,
    _compute_main_gate_up,
    _compute_pair_tail,
    _run_shared_expert_to_ddr,
)

HYB_LARGE_LANES = 256
HYB_SMALL_LANES = 128

__all__ = [
    "HYB_LARGE_LANES",
    "HYB_SMALL_LANES",
    "moe_experts_prefill_v2_t16384_hyb",
    "moe_mega_prefill_v2_t16384_hyb",
    "ring_reduce_scatter_chunked",
]


def _emit_rs_direction_stream(
    stream, direction: int, blks: list[list], ready_sig, round_sigs, sync_dst, sync_src, rank: int, sig_val: int
) -> None:
    """Emit one directional (CW or CCW) chunked ReduceScatter stream on core 0."""
    prev_pe = (rank - direction) % CHIP_NUM
    next_pe = (rank + direction) % CHIP_NUM
    with stream:
        ax.parallel.shmem_put(dst=sync_dst, src=sync_src, pe=next_pe)
        ax.parallel.shmem_signal_update(ready_sig, sig_val, ax.SigOp.SET, pe=next_pe)
        ax.parallel.signal_wait(ready_sig, sig_val)
        for round_idx, sig in enumerate(round_sigs):
            dest = (rank + direction * (CHIP_NUM - 2 - round_idx)) % CHIP_NUM
            for blk in blks[dest]:
                ax.parallel.shmem_get_accumulate(dst=blk, src=blk, pe=prev_pe)
            if sig is not None:
                ax.parallel.shmem_signal_update(sig, sig_val, ax.SigOp.SET, pe=next_pe)
                ax.parallel.signal_wait(sig, sig_val)


def _build_rs_chunk_blocks(
    partial_3d, rows_per_chip: int, hidden: int, elem_bytes: int
) -> tuple[list[list], list[list]]:
    """Pre-materialize per-rank CW/CCW slice lists with every chunk <= DMA_LINE_BYTES."""
    if rows_per_chip >= 2 and rows_per_chip % 2 == 0:
        half = rows_per_chip // 2
        row_bytes = hidden * elem_bytes
        max_rows = DMA_LINE_BYTES // row_bytes
        assert max_rows >= 1, f"Single row ({row_bytes} B) exceeds DMA_LINE_BYTES"
        n_chunks = (half * row_bytes + DMA_LINE_BYTES - 1) // DMA_LINE_BYTES
        step = min(max_rows, max(1, (half + n_chunks - 1) // n_chunks))
        if step >= 32:
            step = (step // 32) * 32
        while step * row_bytes > DMA_LINE_BYTES:
            step -= 32
        cw_blks = [
            [partial_3d[r : r + 1, p : min(p + step, half), :] for p in range(0, half, step)]
            for r in range(CHIP_NUM)
        ]
        ccw_blks = [
            [partial_3d[r : r + 1, p : min(p + step, rows_per_chip), :] for p in range(half, rows_per_chip, step)]
            for r in range(CHIP_NUM)
        ]
        return cw_blks, ccw_blks

    half_cols = (hidden // 2) // 16 * 16
    cw_blks = [[partial_3d[r : r + 1, :, 0:half_cols]] for r in range(CHIP_NUM)]
    ccw_blks = [[partial_3d[r : r + 1, :, half_cols:hidden]] for r in range(CHIP_NUM)]
    return cw_blks, ccw_blks


def ring_reduce_scatter_chunked(
    partial, sync_buf, streams, signals, rank, core, *, sig_val: int = 1
) -> None:
    """Bidirectional 4-chip ring ReduceScatter chunked to <= DMA_LINE_BYTES (16 MiB) per transfer.

    In-place on BF16[4*M, D]; leaves rank's reduced slice in partial[rank*M:(rank+1)*M, :].
    Compile-time chunk unrolling keeps the NeuLink program strictly 1-BODY (0 branch ops)
    while avoiding 24-bit DMA_LINE_BYTES overflow when M/2 * D * 2 B > 16 MiB (e.g., T=16384).
    """
    ready_cw, ready_ccw, cw_r1, cw_r2, ccw_r1, ccw_r2 = signals
    publish(partial)
    if core != 0:
        publish(partial)
        return

    s_cw, s_ccw = streams
    rows_total, hidden = partial.shape
    rows_per_chip = rows_total // CHIP_NUM
    elem_bytes = partial.dtype.num_bits // 8
    partial_3d = partial.reshape(CHIP_NUM, rows_per_chip, hidden)
    sync_dsts = [sync_buf[r : r + 1, 0:16] for r in range(CHIP_NUM)]
    sync_srcs = [partial_3d[r : r + 1, 0:1, 0:16].reshape(1, 16) for r in range(CHIP_NUM)]

    cw_blks, ccw_blks = _build_rs_chunk_blocks(partial_3d, rows_per_chip, hidden, elem_bytes)
    slice_specs = (
        (s_cw, 1, cw_blks, ready_cw, (cw_r1, cw_r2, None)),
        (s_ccw, -1, ccw_blks, ready_ccw, (ccw_r1, ccw_r2, None)),
    )
    for stream, direction, blks, ready_sig, round_sigs in slice_specs:
        _emit_rs_direction_stream(
            stream, direction, blks, ready_sig, round_sigs, sync_dsts[rank], sync_srcs[rank], rank, sig_val
        )
    publish(partial)


def _build_common_constants(rows: int, hidden: int, x_packet_cols: int) -> dict:
    """Create shared static scalar and x_packet gather constants."""
    local_rows = rows // 4
    line_width = gcd(hidden, x_packet_cols)
    pieces = hidden // line_width
    peer_lines = x_packet_cols // line_width
    source_rank, local_row = np.divmod(np.arange(rows, dtype=np.int32), local_rows)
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
        "first_line": ax.dsl.from_numpy(source_rank * peer_lines + local_row * pieces),
        "line_offsets": ax.dsl.from_numpy(np.arange(pieces, dtype=np.int32)),
    }


def _build_slot_map_and_probs(
    id_packet, prob_packet, *, rows: int, hidden: int, experts: int, rank: int, core: int, one_tag
):
    """Build SHARED_OCM expert-major slot_map (2D expand fix), probs, and per-expert activity."""
    local_rows = rows // 4
    shard = slice(core, core + 1)
    region = slice(core * local_rows, (core + 1) * local_rows)
    id_start = local_rows * hidden // 2
    routes_per_peer = local_rows * EXPERTS_PER_TOKEN
    prob_start = id_start + routes_per_peer

    ids = ax.dsl.create_tensor((rows, EXPERTS_PER_TOKEN), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor(
        (rows * EXPERTS_PER_TOKEN,), ax.fp32, ax.MemoryType.SHARED_OCM
    ).reshape(rows, EXPERTS_PER_TOKEN)
    ax.dsl.load(id_packet[shard, id_start:prob_start].reshape(local_rows, EXPERTS_PER_TOKEN), r=ids[region])
    ax.dsl.load(
        prob_packet[shard, prob_start : prob_start + routes_per_peer].reshape(local_rows, EXPERTS_PER_TOKEN),
        r=probs[region],
    )
    publish(ids, probs)

    flat = ax.dsl.create_tensor(((experts + 2) * rows,), ax.uint8, ax.MemoryType.SHARED_OCM)
    if core == 0:
        expert_offset = ax.dsl.full((1,), ax.int32, fill_value=1 - rank * experts)
        row_stride = ax.dsl.full((1,), ax.int32, fill_value=rows)
        token_ids = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32).reshape(-1, 1))
        # 2D expand keeps inner pixel_repeat at `rows` (16384), avoiding 1D AxExpand 401407 limit.
        zero_tag_2d = ax.dsl.zeros((1, 1), ax.uint8)
        slot_tags_const = [ax.dsl.full((rows,), ax.uint8, fill_value=s + 1) for s in range(EXPERTS_PER_TOKEN)]
        local_ids = ax.dsl.clip(ax.dsl.add(ids, expert_offset), min=0, max=experts + 1)
        route_offsets = ax.dsl.add(ax.dsl.mul(local_ids, row_stride), token_ids)
        ax.dsl.expand(zero_tag_2d, shape=(experts + 2, rows), r=flat.reshape(experts + 2, rows))
        for slot, tags in enumerate(slot_tags_const):
            ax.dsl.scatter(tags, route_offsets[:, slot : slot + 1].reshape(rows), dim=0, r=flat)
    publish(flat)

    slot_map = flat.reshape(experts + 2, rows)[1 : experts + 1]
    activity = ax.dsl.sum(ax.dsl.minimum(slot_map, one_tag), dim=1, output_dtype=ax.int32)
    return slot_map, probs, activity


def _prepare_next_bucket_b128(
    next_index, inputs, pair_w, pair_s, *,
    jobs, expert_ids, bucket_starts, lane_ids, slot_map, probs, x_packet,
    expert_gate_up, expert_gate_up_scale, rows: int, core: int, consts: dict,
):
    """Compact next B=128 bucket via native nonzero, gather x_packet, and prefetch pair tail."""
    shard = slice(core, core + 1)
    bucket_rows = slice(core * (BUCKET_LANES // 4), (core + 1) * (BUCKET_LANES // 4))
    gate_blocks, gate_k = expert_gate_up.shape[1], expert_gate_up.shape[-1]
    gate_sk = expert_gate_up_scale.shape[-1]
    gate_tail = slice(2 * core * ROUTED_INNER_PER_CORE + 512, 2 * core * ROUTED_INNER_PER_CORE + 576)
    up_tail = slice(gate_tail.start + ROUTED_INNER_PER_CORE, gate_tail.stop + ROUTED_INNER_PER_CORE)

    code = ax.dsl.index_select(jobs, next_index, dim=0)
    expert = ax.dsl.index_select(expert_ids, code, dim=0)
    offset = ax.dsl.index_select(bucket_starts, code, dim=0)
    slot_tags = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
    token_ids, count = ax.dsl.nonzero(slot_tags)
    last_live = ax.dsl.sub(count.view(ax.int32), consts["one_i32"], output_dtype=ax.int32)
    places = ax.dsl.add(offset, lane_ids)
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

    ax.dsl.dynamic_ld(
        expert_gate_up[:, :, gate_tail],
        expert,
        dim=(0,),
        r=pair_w[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_k),
    )
    ax.dsl.dynamic_ld(
        expert_gate_up[:, :, up_tail],
        expert,
        dim=(0,),
        r=pair_w[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_k),
    )
    ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, gate_tail],
        expert,
        dim=(0,),
        r=pair_s[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_sk),
    )
    ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, up_tail],
        expert,
        dim=(0,),
        r=pair_s[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_sk),
    )
    publish(pair_w, pair_s)
    return inputs, expert, probability, targets, pair_w, pair_s


def _compute_b128_bucket(
    inputs, expert, probability, targets, pair_w, pair_s, ddr_buf, *,
    expert_gate_up, expert_gate_up_scale, expert_down, down_scale_flat,
    core: int, cols: slice, consts: dict,
) -> None:
    """Compute Gate/Up (pair tail + 512 main) and DDR-accumulated Down for one 128-lane bucket."""
    shard = slice(core, core + 1)
    down_width = cols.stop - cols.start
    down_blocks, down_sk = expert_down.shape[1], down_scale_flat.shape[-1] // down_width
    routed_middle = ax.dsl.create_tensor((BUCKET_LANES, ROUTED_INNER_TOTAL), ax.bf16, ax.MemoryType.SHARED_OCM)
    acc_tile = ax.dsl.index_select(ddr_buf[:, cols], targets, dim=0)
    _compute_pair_tail(
        inputs, probability, pair_w, pair_s, routed_middle,
        core=core, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"],
    )
    _compute_main_gate_up(
        inputs, expert, probability, expert_gate_up, expert_gate_up_scale, routed_middle,
        core=core, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"],
    )
    down_scales = ax.dsl.dynamic_ld(
        down_scale_flat[:, :, shard], expert, dim=(0,), output_shape=(1, down_blocks, 1, down_width * down_sk)
    ).reshape(down_blocks, down_width, down_sk)
    publish(routed_middle, inputs)
    _compute_down_ddr_acc(routed_middle, expert, targets, down_scales, expert_down, acc_tile, ddr_buf, cols=cols)


def _make_b128_runner(
    *,
    jobs, expert_ids, bucket_starts, lane_ids, slot_map, probs, x_packet,
    expert_gate_up, expert_gate_up_scale, expert_down, down_scale_flat,
    rows: int, hidden: int, core: int, cols: slice, consts: dict,
):
    """Build if_op true-branch callable for HYB Loop 2 (lanes=128 tail buckets)."""
    gate_blocks, gate_k = expert_gate_up.shape[1], expert_gate_up.shape[-1]
    gate_sk = expert_gate_up_scale.shape[-1]

    def run_buckets(n_active, out_ddr):
        def step_bucket(next_index, ddr_buf, *state):
            if len(state) == 6:
                inputs, expert, probability, targets, pair_w, pair_s = state
                _compute_b128_bucket(
                    inputs, expert, probability, targets, pair_w, pair_s, ddr_buf,
                    expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
                    expert_down=expert_down, down_scale_flat=down_scale_flat,
                    core=core, cols=cols, consts=consts,
                )
                if next_index is None:
                    return ddr_buf
            else:
                inputs, pair_w, pair_s = state
            nxt = _prepare_next_bucket_b128(
                next_index, inputs, pair_w, pair_s,
                jobs=jobs, expert_ids=expert_ids, bucket_starts=bucket_starts, lane_ids=lane_ids,
                slot_map=slot_map, probs=probs, x_packet=x_packet,
                expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
                rows=rows, core=core, consts=consts,
            )
            return (ddr_buf, *nxt)

        inputs = ax.dsl.create_tensor((BUCKET_LANES, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        pair_w = ax.dsl.create_tensor((1, gate_blocks, 4, 128, gate_k), expert_gate_up.dtype, ax.MemoryType.SHARED_OCM)
        pair_s = ax.dsl.create_tensor(
            (1, gate_blocks, 4, 128, gate_sk), expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM
        )
        out_ddr, *first = step_bucket(consts["zero_i32"], out_ddr, inputs, pair_w, pair_s)
        idx_var = ax.dsl.create_tensor((1,), ax.int32)
        out_ddr, *last = ax.dsl.range(
            idx_var, consts["one_i32"], n_active.view(ax.int32), consts["one_i32"], step_bucket, out_ddr, *first
        )
        step_bucket(None, out_ddr, *last)

    return run_buckets


def _partner_tail_slices(core: int) -> list[tuple[int, int, slice, slice]]:
    """Return (partner_idx, partner_core, gate_slice, up_slice) for this core's OC=256 pair."""
    first_core = (core // 2) * 2
    slices = []
    for partner in range(2):
        pc = first_core + partner
        g_sl = slice(2 * pc * ROUTED_INNER_PER_CORE + 512, 2 * pc * ROUTED_INNER_PER_CORE + 576)
        u_sl = slice(g_sl.start + ROUTED_INNER_PER_CORE, g_sl.stop + ROUTED_INNER_PER_CORE)
        slices.append((partner, pc, g_sl, u_sl))
    return slices


def _compute_pair_tail_private_256(
    inputs_256, probability, pair_w, pair_s, routed_middle_256, *, core: int, zero_bf16, gate_limit
) -> None:
    """Compute paired 64-ch tail Gate/Up at full OC=256 from prefetched Private-OCM pair_w/s."""
    gate_blocks, gate_k, gate_sk = pair_w.shape[1], pair_w.shape[-1], pair_s.shape[-1]
    half_lanes = HYB_LARGE_LANES // 2
    tail_rows = slice((core % 2) * half_lanes, ((core % 2) + 1) * half_lanes)
    pair_acc = ax.dsl.expand(zero_bf16, shape=(half_lanes, 256))

    for blk in range(gate_blocks):
        b, k = slice(blk, blk + 1), slice(blk * gate_k, (blk + 1) * gate_k)
        linear(
            inputs_256[tail_rows, k], pair_w[:, b].reshape(256, gate_k), pair_s[:, b].reshape(256, gate_sk),
            output_dtype=ax.bf16, output_add_assign=True, r=pair_acc,
        )

    for partner, pc, _, _ in _partner_tail_slices(core):
        begin, dst = 128 * partner, ROUTED_INNER_PER_CORE * pc + 512
        tg = clipped_silu(pair_acc[:, begin : begin + 64], gate_limit)
        tu = ax.dsl.clip(pair_acc[:, begin + 64 : begin + 128], min=-10, max=10)
        tmid = ax.dsl.mul(tg, tu, output_dtype=ax.fp32)
        ax.dsl.mul(
            tmid, probability[tail_rows], output_dtype=ax.bf16, r=routed_middle_256[tail_rows, dst : dst + 64]
        )


def _compute_main_gate_up_256(
    inputs_256, expert, probability, expert_gate_up, expert_gate_up_scale, routed_middle_256,
    *, core: int, zero_bf16, gate_limit,
) -> None:
    """Compute 512 main Gate/Up channels for 256-lane buckets."""
    inner_start = core * ROUTED_INNER_PER_CORE
    gate_start, up_start = 2 * inner_start, 2 * inner_start + ROUTED_INNER_PER_CORE
    gate_blocks, gate_k = expert_gate_up.shape[1], expert_gate_up.shape[-1]
    gate_sk = expert_gate_up_scale.shape[-1]

    gate_scales = ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, gate_start : gate_start + 512], expert, dim=(0,),
        output_shape=(1, gate_blocks, 512, gate_sk),
    ).reshape(gate_blocks, 512, gate_sk)
    up_scales = ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, up_start : up_start + 512], expert, dim=(0,),
        output_shape=(1, gate_blocks, 512, gate_sk),
    ).reshape(gate_blocks, 512, gate_sk)
    weighted_gate = ax.dsl.create_tensor((HYB_LARGE_LANES, 256), ax.fp32)

    for start in (0, 256):
        local_oc = slice(start, start + 256)
        gate_acc = ax.dsl.expand(zero_bf16, shape=(HYB_LARGE_LANES, 256))
        oc_g = slice(gate_start + start, gate_start + start + 256)
        for blk in range(gate_blocks):
            b, k = slice(blk, blk + 1), slice(blk * gate_k, (blk + 1) * gate_k)
            gw = ax.dsl.dynamic_ld(
                expert_gate_up[:, b, oc_g], expert, dim=(0,), output_shape=(1, 1, 256, gate_k)
            ).reshape(256, gate_k)
            linear(
                inputs_256[:, k], gw, gate_scales[b, local_oc].reshape(256, gate_sk),
                output_dtype=ax.bf16, output_add_assign=True, r=gate_acc,
            )
        ax.dsl.mul(clipped_silu(gate_acc, gate_limit), probability, output_dtype=ax.fp32, r=weighted_gate)

        up_acc = ax.dsl.expand(zero_bf16, shape=(HYB_LARGE_LANES, 256))
        oc_u = slice(up_start + start, up_start + start + 256)
        for blk in range(gate_blocks):
            b, k = slice(blk, blk + 1), slice(blk * gate_k, (blk + 1) * gate_k)
            uw = ax.dsl.dynamic_ld(
                expert_gate_up[:, b, oc_u], expert, dim=(0,), output_shape=(1, 1, 256, gate_k)
            ).reshape(256, gate_k)
            linear(
                inputs_256[:, k], uw, up_scales[b, local_oc].reshape(256, gate_sk),
                output_dtype=ax.bf16, output_add_assign=True, r=up_acc,
            )
        dst_col = inner_start + start
        ax.dsl.mul(
            weighted_gate, ax.dsl.clip(up_acc, min=-10, max=10),
            output_dtype=ax.bf16, r=routed_middle_256[:, dst_col : dst_col + 256],
        )


def _prepare_next_bucket_256_nopub(
    next_index, inputs_256, pair_w, pair_s, *,
    jobs, expert_ids, bucket_starts, lane_ids, slot_map, probs, x_packet,
    expert_gate_up, expert_gate_up_scale, rows: int, core: int, consts: dict,
):
    """Compact next 256-lane bucket, gather x_packet, and prefetch Private-OCM pair_w/s (no pub)."""
    bucket_rows = slice(core * (HYB_LARGE_LANES // 4), (core + 1) * (HYB_LARGE_LANES // 4))
    code = ax.dsl.index_select(jobs, next_index, dim=0)
    expert = ax.dsl.index_select(expert_ids, code, dim=0)
    offset = ax.dsl.index_select(bucket_starts, code, dim=0)

    slot_tags = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
    token_ids, count = ax.dsl.nonzero(slot_tags)
    last_live = ax.dsl.sub(count.view(ax.int32), consts["one_i32"], output_dtype=ax.int32)
    places = ax.dsl.add(offset, lane_ids)
    padded = ax.dsl.clip(ax.dsl.sub(places, last_live), min=0, max=1)
    tokens = ax.dsl.index_select(token_ids, ax.dsl.minimum(places, last_live), dim=0)

    slot = ax.dsl.sub(ax.dsl.index_select(slot_tags, tokens, dim=0), consts["one_i32"], output_dtype=ax.int32)
    prob_idx = ax.dsl.add(ax.dsl.mul(tokens, consts["slots_per_tok"]), slot)
    probability = ax.dsl.index_select(probs.reshape(-1), prob_idx, dim=0).reshape(HYB_LARGE_LANES, 1)
    targets = ax.dsl.add(tokens, ax.dsl.mul(ax.dsl.sub(consts["padding_row"], tokens), padded))

    base = ax.dsl.index_select(consts["first_line"], tokens[bucket_rows], dim=0)
    lines = ax.dsl.add(base.reshape(-1, 1), consts["line_offsets"])
    dest = inputs_256[bucket_rows].reshape(HYB_LARGE_LANES // 4, consts["pieces"], consts["line_width"])
    ax.dsl.index_select(x_packet.reshape(-1, consts["line_width"]), lines, dim=0, r=dest)

    for partner, _, g_sl, u_sl in _partner_tail_slices(core):
        base_oc = 128 * partner
        ax.dsl.dynamic_ld(expert_gate_up[:, :, g_sl], expert, dim=(0,), r=pair_w[:, :, base_oc : base_oc + 64])
        ax.dsl.dynamic_ld(expert_gate_up[:, :, u_sl], expert, dim=(0,), r=pair_w[:, :, base_oc + 64 : base_oc + 128])
        ax.dsl.dynamic_ld(expert_gate_up_scale[:, :, g_sl], expert, dim=(0,), r=pair_s[:, :, base_oc : base_oc + 64])
        ax.dsl.dynamic_ld(
            expert_gate_up_scale[:, :, u_sl], expert, dim=(0,), r=pair_s[:, :, base_oc + 64 : base_oc + 128]
        )
    return inputs_256, expert, probability, targets, pair_w, pair_s


def _compute_hyb_256_bucket(
    next_index, in_buf, expert, probability, targets, pair_w, pair_s, ddr_buf, *,
    prep_kw: dict, expert_down, down_scale_flat, core: int, cols: slice, consts: dict,
):
    """Run Gate/Up, overlap next-bucket prepare with Down CONV, and publish next inputs."""
    shard = slice(core, core + 1)
    down_width = cols.stop - cols.start
    down_blocks, down_sk = expert_down.shape[1], down_scale_flat.shape[-1] // down_width
    mid_buf = ax.dsl.create_tensor((HYB_LARGE_LANES, ROUTED_INNER_TOTAL), ax.bf16, ax.MemoryType.SHARED_OCM)
    acc_tile = ax.dsl.index_select(ddr_buf[:, cols], targets, dim=0)
    _compute_pair_tail_private_256(
        in_buf, probability, pair_w, pair_s, mid_buf,
        core=core, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"],
    )
    _compute_main_gate_up_256(
        in_buf, expert, probability, prep_kw["expert_gate_up"], prep_kw["expert_gate_up_scale"], mid_buf,
        core=core, zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"],
    )
    down_scales = ax.dsl.dynamic_ld(
        down_scale_flat[:, :, shard], expert, dim=(0,), output_shape=(1, down_blocks, 1, down_width * down_sk)
    ).reshape(down_blocks, down_width, down_sk)
    # All 4 cores done reading in_buf -> next-bucket gather & pair_w/s overlap Down CONV.
    publish(mid_buf, in_buf)
    nxt = (
        _prepare_next_bucket_256_nopub(next_index, in_buf, pair_w, pair_s, **prep_kw)
        if next_index is not None
        else None
    )
    _compute_down_ddr_acc(mid_buf, expert, targets, down_scales, expert_down, acc_tile, ddr_buf, cols=cols)
    if nxt is None:
        return ddr_buf
    publish(in_buf)
    return (ddr_buf, *nxt)


def _make_hyb_256_runner(
    *,
    jobs, expert_ids, bucket_starts, lane_ids, slot_map, probs, x_packet,
    expert_gate_up, expert_gate_up_scale, expert_down, down_scale_flat,
    rows: int, hidden: int, core: int, cols: slice, consts: dict,
):
    """Build if_op true-branch callable for HYB Loop 1 (lanes=256, prepare overlapped with Down)."""
    gate_blocks, gate_k = expert_gate_up.shape[1], expert_gate_up.shape[-1]
    gate_sk = expert_gate_up_scale.shape[-1]
    prep_kw = dict(
        jobs=jobs, expert_ids=expert_ids, bucket_starts=bucket_starts, lane_ids=lane_ids,
        slot_map=slot_map, probs=probs, x_packet=x_packet,
        expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
        rows=rows, core=core, consts=consts,
    )

    def run_256(n_active, out_ddr):
        def step_bucket(next_index, ddr_buf, *state):
            if len(state) != 6:
                in_buf, pair_w, pair_s = state
                nxt = _prepare_next_bucket_256_nopub(next_index, in_buf, pair_w, pair_s, **prep_kw)
                publish(in_buf)
                return (ddr_buf, *nxt)
            in_buf, expert, probability, targets, pair_w, pair_s = state
            return _compute_hyb_256_bucket(
                next_index, in_buf, expert, probability, targets, pair_w, pair_s, ddr_buf,
                prep_kw=prep_kw, expert_down=expert_down, down_scale_flat=down_scale_flat,
                core=core, cols=cols, consts=consts,
            )

        inputs_256 = ax.dsl.create_tensor((HYB_LARGE_LANES, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        pair_w = ax.dsl.create_tensor((1, gate_blocks, 256, gate_k), expert_gate_up.dtype)
        pair_s = ax.dsl.create_tensor((1, gate_blocks, 256, gate_sk), expert_gate_up_scale.dtype)
        out_ddr, *first = step_bucket(consts["zero_i32"], out_ddr, inputs_256, pair_w, pair_s)
        idx_var = ax.dsl.create_tensor((1,), ax.int32)
        out_ddr, *last = ax.dsl.range(
            idx_var, consts["one_i32"], n_active.view(ax.int32), consts["one_i32"], step_bucket, out_ddr, *first
        )
        step_bucket(None, out_ddr, *last)

    return run_256


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_experts_prefill_v2_t16384_hyb(
    x_packet, id_packet, prob_packet,
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    expert_gate_up, expert_gate_up_scale, expert_down, expert_down_scale,
    partial_ddr, rank,
):
    """T=16384 HYB(256+128) Weight-Reusing 2-Loop EP4 MoE Prefill (OC=256 tail, <=5.53 MiB SHOCM)."""
    rows_plus1, hidden = partial_ddr.shape
    rows = rows_plus1 - 1
    assert rows % 4 == 0 and rows % HYB_LARGE_LANES == 0
    core = ax.program_id(0)
    cols = slice(core * (hidden // 4), (core + 1) * (hidden // 4))
    experts = expert_gate_up.shape[0]
    down_blocks, down_sk, down_width = expert_down.shape[1], expert_down_scale.shape[-1], cols.stop - cols.start
    down_scale_flat = expert_down_scale.reshape(experts, down_blocks, 4, down_width * down_sk)
    consts = _build_common_constants(rows, hidden, x_packet.shape[1])

    _run_shared_expert_to_ddr(
        x_packet, shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale, partial_ddr,
        rows=rows, hidden=hidden, core=core, cols=cols,
        zero_bf16=consts["zero_bf16"], gate_limit=consts["gate_limit"],
    )
    slot_map, probs, activity = _build_slot_map_and_probs(
        id_packet, prob_packet, rows=rows, hidden=hidden, experts=experts,
        rank=rank, core=core, one_tag=consts["one_tag"],
    )

    # Loop 1 (lanes=256): execute window [256*k, 256*(k+1)) iff activity[e] >= 256*k + 129.
    buckets_256 = rows // HYB_LARGE_LANES
    offsets_256_np = np.arange(buckets_256, dtype=np.int32) * HYB_LARGE_LANES
    thresh_256 = ax.dsl.from_numpy((offsets_256_np + HYB_SMALL_LANES).reshape(1, buckets_256))
    occ_256 = ax.dsl.maximum(ax.dsl.sub(activity.reshape(experts, 1), thresh_256), consts["zero_i32"])
    jobs_256, active_256 = ax.dsl.nonzero(occ_256.reshape(-1))

    # Loop 2 (lanes=128): execute trailing [256*n256, activity) iff 1 <= activity - 256*n256 <= 128.
    n256 = ax.dsl.sum(ax.dsl.clip(occ_256, min=0, max=1), dim=1, output_dtype=ax.int32)
    covered_256 = ax.dsl.mul(n256, ax.dsl.full((1,), ax.int32, fill_value=HYB_LARGE_LANES))
    occ_128 = ax.dsl.maximum(ax.dsl.sub(activity, covered_256), consts["zero_i32"])
    jobs_128, active_128 = ax.dsl.nonzero(occ_128)

    common_kw = dict(
        slot_map=slot_map, probs=probs, x_packet=x_packet,
        expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
        expert_down=expert_down, down_scale_flat=down_scale_flat,
        rows=rows, hidden=hidden, core=core, cols=cols, consts=consts,
    )
    run_256 = _make_hyb_256_runner(
        jobs=jobs_256,
        expert_ids=ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets_256)),
        bucket_starts=ax.dsl.from_numpy(np.tile(offsets_256_np, experts)),
        lane_ids=ax.dsl.from_numpy(np.arange(HYB_LARGE_LANES, dtype=np.int32)),
        **common_kw,
    )
    run_128 = _make_b128_runner(
        jobs=jobs_128,
        expert_ids=ax.dsl.from_numpy(np.arange(experts, dtype=np.int32)),
        bucket_starts=covered_256,
        lane_ids=ax.dsl.from_numpy(np.arange(HYB_SMALL_LANES, dtype=np.int32)),
        **common_kw,
    )
    ax.dsl.if_op(active_256, partial_ddr, run_256, None, active_256, partial_ddr)
    ax.dsl.if_op(active_128, partial_ddr, run_128, None, active_128, partial_ddr)
    return partial_ddr


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_mega_prefill_v2_t16384_hyb(
    moe_x, moe_i32,
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    expert_gate_up, expert_gate_up_scale, expert_down, expert_down_scale,
    moe_partial, sync_buf,
    v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1, v2_cw_2, v2_ccw_2,
    rank, local_rows, hidden, sig_base=1,
):
    """Fused 4-chip EP4 T=16384 Prefill MoE (HYB 256+128): AG2 -> HYB MoE -> chunked RS2.

    Uses canonical parameter name `moe_partial` (BF16[4*local_rows+1, hidden]) so SET_IMM and
    SIG_IMM patch tables and runtime bindings match T=4096/T=8192 without ABI changes.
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
    moe_experts_prefill_v2_t16384_hyb.func(
        x_packet=moe_x, id_packet=moe_i32, prob_packet=moe_i32.view(ax.fp32),
        shared_gate_up=shared_gate_up, shared_gate_up_scale=shared_gate_up_scale,
        shared_down=shared_down, shared_down_scale=shared_down_scale,
        expert_gate_up=expert_gate_up, expert_gate_up_scale=expert_gate_up_scale,
        expert_down=expert_down, expert_down_scale=expert_down_scale,
        partial_ddr=moe_partial, rank=rank,
    )
    ring_reduce_scatter_chunked(
        moe_partial[:rows], sync_buf, streams,
        (v2_cw_0, v2_ccw_0, v2_cw_1, v2_cw_2, v2_ccw_1, v2_ccw_2), rank, core, sig_val=sig_base + 1,
    )
    return moe_partial
