"""Route-K 4-chip dual-ring NeuLink collectives for DeepSeek-V4.1-Flash.

Adapted from ax_kernels.kimi_k3.collectives (which stays unmodified in npu-codebase):
- Uses AX8860-compilable AXDSL NeuLink primitives (`axd.shmem_put` -> `neulink_mv`,
  `axd.shmem_signal_update` -> `neulink_signal_update`, `axd.signal_wait` ->
  `neulink_signal_wait`).
- Pre-registers symmetric slot views in chip-invariant order before any per-rank
  indexing so remote NeuLink addresses match identically across all 4 chips in both
  4-process PyRun and compiled AX8860 CRun/BRun binaries.
- Enforces race-free NPU-core <-> NeuLink stage separation:
    * Stage A (`dual_ring_all_gather_bf16`, `dual_ring_reduce_scatter_exchange_bf16`):
      pure NeuLink C2C exchange over producer-populated symmetric DDR slots (zero copy).
    * Stage B (`reduce_slots_fp32_to_bf16`): 4-core deterministic `0 -> 1 -> 2 -> 3`
      FP32 sum + single BF16 round (N0 bitwise exact).
- Also exports `dual_ring_all_reduce_sum_bf16` and `dual_ring_reduce_scatter_sum_bf16`
  for fused single-kernel AX8860 compilation, plus exact PyTorch reference simulators.
"""

from __future__ import annotations

import torch

CARD_CHIPS = 4
ROW_TILE = 32


def dual_ring_all_gather_bf16(
    shared_slots,
    left_signal,
    right_signal,
    *,
    chip_id: int,
    card_size: int = CARD_CHIPS,
):
    """Pure NeuLink dual-ring AllGather over symmetric `[card_size, rows, D]` BF16 slots.

    Expects `shared_slots[chip_id]` to be populated by the preceding compute kernel
    (zero extra DDR copy, zero NPU-core <-> NeuLink ordering race).
    """
    import axnn.dsl as ax
    from axnn.dsl import parallel as axd

    row_count = shared_slots.shape[-2]
    split_row = (row_count + 1) // 2
    left_views = [shared_slots[c : c + 1, :split_row, :] for c in range(card_size)]
    right_views = (
        [shared_slots[c : c + 1, split_row:, :] for c in range(card_size)]
        if split_row < row_count
        else ()
    )

    if card_size > 1 and ax.program_id(0) == 0:
        left_peer = (chip_id - 1 + card_size) % card_size
        right_peer = (chip_id + 1) % card_size
        # Align with npu-codebase master (11ced3df3): assign each ring direction
        # its own ax.parallel.stream() so AX8860 lowers them to independent
        # NeuLink hardware subchannels (sub_ch_id 0 and 1) executing concurrently.
        with axd.stream():
            for step in range(card_size - 1):
                l_slot = (chip_id + step) % card_size
                axd.shmem_put(dst=left_views[l_slot], src=left_views[l_slot], pe=left_peer)
                axd.shmem_signal_update(left_signal, step + 1, ax.SigOp.SET, left_peer)
                axd.signal_wait(left_signal, step + 1)
        if split_row < row_count:
            with axd.stream():
                for step in range(card_size - 1):
                    r_slot = (chip_id - step + card_size) % card_size
                    axd.shmem_put(dst=right_views[r_slot], src=right_views[r_slot], pe=right_peer)
                    axd.shmem_signal_update(right_signal, step + 1, ax.SigOp.SET, right_peer)
                    axd.signal_wait(right_signal, step + 1)

    return shared_slots


def dual_ring_reduce_scatter_exchange_bf16(
    send_slots,
    recv_slots,
    recv_signals,
    *,
    chip_id: int,
    card_size: int = CARD_CHIPS,
):
    """Pure NeuLink Latin-square ReduceScatter exchange for DP4-Attention + EP4-MoE.

    `send_slots[dst]` holds this chip's EP4 MoE partial for chip `dst`'s DP4 tokens;
    `recv_slots[chip_id]` is pre-populated with local `send_slots[chip_id]`.
    Uses one dedicated signal per `delta = 1..card_size-1` (3 x 2B signals for 4 chips)
    so distinct peer senders can never overwrite each other's `SigOp.SET` notification
    and all `card_size - 1` puts pipeline concurrently across NeuLink C2C.
    Cuts post-MoE C2C traffic by 4x vs AllGather-based AllReduce.
    """
    import axnn.dsl as ax
    from axnn.dsl import parallel as axd

    recv_views = [recv_slots[c : c + 1, :, :] for c in range(card_size)]
    send_views = [send_slots[c : c + 1, :, :] for c in range(card_size)]
    sigs = recv_signals if isinstance(recv_signals, (list, tuple)) else (recv_signals,) * max(1, card_size - 1)

    if card_size > 1 and ax.program_id(0) == 0:
        # Align with npu-codebase master (11ced3df3): split peer puts/waits across
        # two independent ax.parallel.stream() subchannels when card_size > 2.
        deltas = list(range(1, card_size))
        mid = (len(deltas) + 1) // 2
        groups = (deltas[:mid], deltas[mid:]) if mid < len(deltas) else (deltas,)
        for group in groups:
            with axd.stream():
                for delta in group:
                    dst_pe = (chip_id + delta) % card_size
                    axd.shmem_put(dst=recv_views[chip_id], src=send_views[dst_pe], pe=dst_pe)
                    axd.shmem_signal_update(sigs[delta - 1], 1, ax.SigOp.SET, dst_pe)
                for delta in group:
                    axd.signal_wait(sigs[delta - 1], 1)

    return recv_slots


def reduce_slots_fp32_to_bf16(slots, out, *, card_size: int = CARD_CHIPS):
    """4-core deterministic 0 -> 1 -> ... -> card_size - 1 FP32 sum + single BF16 round."""
    import axnn.dsl as ax
    from axnn.dsl import parallel as axd

    core_id = ax.program_id(0)
    core_count = ax.num_programs(0)
    row_count = slots.shape[-2]
    rows_per_core = (row_count + core_count - 1) // core_count
    r0 = min(core_id * rows_per_core, row_count)
    r1 = min(r0 + rows_per_core, row_count)

    for t0 in range(r0, r1, ROW_TILE):
        t1 = min(t0 + ROW_TILE, r1)
        acc = ax.dsl.cast(ax.dsl.load(slots[0:1, t0:t1, :]), dtype=ax.fp32)
        for src_chip in range(1, card_size):
            src = ax.dsl.cast(ax.dsl.load(slots[src_chip : src_chip + 1, t0:t1, :]), dtype=ax.fp32)
            ax.dsl.add(acc, src, output_dtype=ax.fp32, r=acc)
        ax.dsl.store(ax.dsl.cast(acc, dtype=ax.bf16), r=out[:, t0:t1, :])
    axd.pub(out)
    axd.sub(out)
    return out[:, r0:r1, :], slice(r0, r1)


def dual_ring_all_reduce_sum_bf16(
    local_out,
    shared_slots,
    left_signal,
    right_signal,
    *,
    chip_id: int,
    card_size: int = CARD_CHIPS,
):
    """In-graph AXDSL dual-ring AllReduce(SUM): NeuLink dual-ring gather + deterministic FP32 sum."""
    dual_ring_all_gather_bf16(
        shared_slots, left_signal, right_signal, chip_id=chip_id, card_size=card_size
    )
    return reduce_slots_fp32_to_bf16(shared_slots, local_out, card_size=card_size)


def dual_ring_reduce_scatter_sum_bf16(
    send_slots,
    recv_slots,
    recv_signals,
    local_out,
    *,
    chip_id: int,
    card_size: int = CARD_CHIPS,
):
    """In-graph AXDSL ReduceScatter(SUM): NeuLink Latin-square scatter + deterministic FP32 sum."""
    dual_ring_reduce_scatter_exchange_bf16(
        send_slots, recv_slots, recv_signals, chip_id=chip_id, card_size=card_size
    )
    reduce_slots_fp32_to_bf16(recv_slots, local_out, card_size=card_size)
    return local_out


# --- Pure-PyTorch dual-ring exact simulation (for Gate 2 N0 verification without hardware C2C) ---


def simulate_dual_ring_all_gather(shards: list[torch.Tensor]) -> list[torch.Tensor]:
    """Execute the exact dual-ring step schedule on CPU tensors; returns [W, rows, D] per chip."""
    card = len(shards)
    rows, hidden = shards[0].shape
    split = (rows + 1) // 2
    slots = [torch.empty((card, rows, hidden), dtype=shards[0].dtype) for _ in range(card)]
    for c in range(card):
        slots[c][c].copy_(shards[c])

    for step in range(card - 1):
        pending_l = []
        pending_r = []
        for c in range(card):
            l_peer = (c - 1 + card) % card
            r_peer = (c + 1) % card
            l_slot = (c + step) % card
            r_slot = (c - step + card) % card
            pending_l.append((l_peer, l_slot, slots[c][l_slot, :split].clone()))
            if split < rows:
                pending_r.append((r_peer, r_slot, slots[c][r_slot, split:].clone()))
        for peer, slot, payload in pending_l:
            slots[peer][slot, :split].copy_(payload)
        for peer, slot, payload in pending_r:
            slots[peer][slot, split:].copy_(payload)
    return slots


def simulate_dual_ring_all_reduce_bf16(partials: list[torch.Tensor]) -> list[torch.Tensor]:
    """Dual-ring exchange followed by deterministic 0->1->...->card-1 FP32 sum + BF16 round."""
    gathered = simulate_dual_ring_all_gather(partials)
    out = []
    for c in range(len(partials)):
        acc = gathered[c][0].float()
        for src in range(1, len(partials)):
            acc = acc + gathered[c][src].float()
        out.append(acc.to(torch.bfloat16))
    return out


def simulate_dual_ring_reduce_scatter_bf16(partials: list[torch.Tensor]) -> list[torch.Tensor]:
    """Exact ReduceScatter simulation: partials[c] is [W, local_rows, D] BF16 -> out[c] is [local_rows, D] BF16.

    N0 bitwise identical to slicing simulate_dual_ring_all_reduce_bf16 along dim 0.
    """
    card = len(partials)
    _, local_rows, hidden = partials[0].shape
    recv = [torch.empty((card, local_rows, hidden), dtype=partials[0].dtype) for _ in range(card)]
    for c in range(card):
        for dst in range(card):
            recv[dst][c].copy_(partials[c][dst])
    out = []
    for dst in range(card):
        acc = recv[dst][0].float()
        for src in range(1, card):
            acc = acc + recv[dst][src].float()
        out.append(acc.to(torch.bfloat16))
    return out
