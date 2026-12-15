"""Runtime-weight NVFP4/MXFP4 MoE kernels shared by Qwen3 and Qwen3.5.

T/H/E/I/K denote tokens, hidden width, experts, intermediate width and top-k.
FP4 payloads use packed E2M1; E4M3 group16 and E8M0 group32 scales distinguish
NVFP4 and MXFP4; B denotes the scale block size (16/32). Router/norm tensors remain BF16/FP32 runtime inputs.
"""

from math import gcd

import numpy as np
import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.utils import linear
from ax_kernels.config import CORE_NUM, GRID, RUN_MODE
from ax_kernels.models.bank_access import gather_rows, load_tile, scatter_rows, store_tile
from ax_kernels.attention.attn_utils import rmsnorm


def _runtime_shared_mlp(
    x,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    output_ax,
    core_id,
    core_num,
    banks=None,
):
    """Compute one decode token's FP4 shared expert in intermediate/output shards."""
    intermediate, hidden = w_gate.shape
    channels = intermediate // core_num
    cs = slice(core_id * channels, (core_id + 1) * channels)
    width = hidden // core_num
    hs = slice(core_id * width, (core_id + 1) * width)
    # matmul: x [1,H]/BF16, Gate/Up [C,H]/FP4, block scales [C,H/B]/E4M3-or-E8M0,
    # global scale [1]/FP32 -> gate/up [1,C]/BF16; B=16 (NVFP4) or 32 (MXFP4).
    gate = ax.dsl.matmul(
        x,
        load_tile(w_gate[cs], banks=banks),
        w_scale=load_tile(w_scale_gate[cs], banks=banks),
        w_scale2=load_tile(w_scale2_gate, banks=banks),
        transposed=True,
        output_dtype=ax.bf16,
    )
    # matmul: x [1,H]/BF16, Up [C,H]/FP4, block scales [C,H/B]/E4M3-or-E8M0,
    # global scale [1]/FP32 -> up [1,C]/BF16.
    up = ax.dsl.matmul(
        x,
        load_tile(w_up[cs], banks=banks),
        w_scale=load_tile(w_scale_up[cs], banks=banks),
        w_scale2=load_tile(w_scale2_up, banks=banks),
        transposed=True,
        output_dtype=ax.bf16,
    )
    activated = ax.dsl.create_tensor((1, intermediate), x.dtype, ax.MemoryType.SHARED_OCM)
    # silu: gate [1,C]/BF16 -> [1,C]/BF16.
    # mul: SiLU and up [1,C]/BF16 -> activation shard [1,C]/BF16.
    ax.dsl.mul(ax.dsl.silu(gate), up, r=activated[:, cs])
    axd.pub(activated)
    axd.sub(activated)
    # matmul: activated [1,I]/BF16, Down [D,I]/FP4, scales [D,I/B]/E4M3-or-E8M0,
    # global scale [1]/FP32 -> output shard [1,D]/BF16.
    ax.dsl.matmul(
        activated,
        load_tile(w_down[hs], banks=banks),
        w_scale=load_tile(w_scale_down[hs], banks=banks),
        w_scale2=load_tile(w_scale2_down, banks=banks),
        transposed=True,
        output_dtype=x.dtype,
        r=output_ax[:, hs],
    )
    axd.pub(output_ax)
    axd.sub(output_ax)


def _gather_expert_rows(tensor, expert_ids, row_start, row_count, row_step=1, banks=None):
    """Gather DDR [E,R,C] tiles at runtime expert/row offsets into OCM [K,N,C]."""
    experts, rows, columns = tensor.shape
    expert_stride = ax.dsl.full((1,), ax.int32, fill_value=rows)
    offsets = ax.dsl.from_numpy(np.arange(row_count, dtype=np.int32) * row_step)
    indices = expert_ids.reshape(-1, 1) * expert_stride + row_start + offsets
    selected = gather_rows(tensor.reshape(experts * rows, columns), indices.reshape(-1), dim=0, banks=banks)
    return selected.reshape(expert_ids.shape_size, row_count, columns)


def _load_expert_weight_tiles(
    expert,
    w_gate,
    w_scale_gate,
    w_down,
    w_scale_down,
    channel_slice,
    output_slice,
    *,
    r=None,
    banks=None,
):
    """Load one expert's fused Gate/Up and Down shards, optionally into fixed buffers.

    Gate/Up owns intermediate channels; Down owns output channels. Global
    scales stay separate so decode can gather them once for all selected experts.
    """
    experts, hidden, intermediate = w_down.shape
    channels = channel_slice.stop - channel_slice.start
    gate, gate_scale, down, down_scale = (None, None, None, None) if r is None else r
    gate = load_tile(
        w_gate.reshape(experts, 2, intermediate, hidden)[:, :, channel_slice, :],
        index=expert,
        r=None if gate is None else gate.reshape(2, channels, hidden),
        banks=banks,
    ).reshape(2 * channels, hidden)
    gate_scale = load_tile(
        w_scale_gate.reshape(experts, 2, intermediate, -1)[:, :, channel_slice, :],
        index=expert,
        r=None if gate_scale is None else gate_scale.reshape(2, channels, -1),
        banks=banks,
    ).reshape(2 * channels, -1)
    down = load_tile(w_down[:, output_slice, :], index=expert, r=down, banks=banks)
    down_scale = load_tile(w_scale_down[:, output_slice, :], index=expert, r=down_scale, banks=banks)
    return gate, gate_scale, down, down_scale


def _decode_prefetched_expert_groups(
    x,
    selected_ids,
    route_weights,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    core_id,
    core_num,
    banks=None,
):
    """Prefetch expert groups into fixed alternating weight buffers.

    G is expert_tile, C is this core's intermediate shard, D its output width.
    """
    _, hidden, intermediate = w_down.shape
    active = selected_ids.shape[-1]
    expert_tile = gcd(4, active)
    channels = intermediate // core_num
    width = (hidden + core_num - 1) // core_num
    output_slice = slice(core_id * width, min((core_id + 1) * width, hidden))
    width = output_slice.stop - output_slice.start
    local_channels = slice(core_id * channels, (core_id + 1) * channels)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    two = ax.dsl.full((1,), ax.int32, 2)
    unit_scale = ax.dsl.full((1,), ax.fp32, 1)
    offsets = ax.dsl.from_numpy(np.arange(expert_tile, dtype=np.int32))
    step = ax.dsl.full((1,), ax.int32, expert_tile)
    all_scale2 = gather_rows(w_scale2_gate, selected_ids.reshape(-1), dim=0, banks=banks)
    all_down_scale2 = _gather_topk_scale2(w_scale2_down, selected_ids.reshape(-1), banks=banks)

    def buffers():
        return (
            ax.dsl.create_tensor((expert_tile * 2 * channels, hidden), w_gate.dtype),
            ax.dsl.create_tensor((expert_tile * 2 * channels, w_scale_gate.shape[-1]), w_scale_gate.dtype),
            ax.dsl.create_tensor((expert_tile, width, intermediate), w_down.dtype),
            ax.dsl.create_tensor((expert_tile, width, w_scale_down.shape[-1]), w_scale_down.dtype),
        )

    def prepare(group, gate, scale, down, down_scale):
        positions = group * step + offsets
        ids = gather_rows(selected_ids.reshape(-1), positions, dim=0, banks=banks)
        # Expert IDs are arbitrary. Each scalar selects one static weight shard
        # directly into its slot, preserving the Router's original order.
        for slot in range(expert_tile):
            expert = ids[slot : slot + 1]
            owned = slice(slot * 2 * channels, (slot + 1) * 2 * channels)
            _load_expert_weight_tiles(
                expert,
                w_gate,
                w_scale_gate,
                w_down,
                w_scale_down,
                local_channels,
                output_slice,
                r=(
                    gate[owned],
                    scale[owned],
                    down[slot : slot + 1].reshape(width, intermediate),
                    down_scale[slot : slot + 1].reshape(width, -1),
                ),
                banks=banks,
            )

    def compute(total, group, gate, scale, down, down_scale):
        positions = group * step + offsets
        scale2 = gather_rows(all_scale2, positions, dim=0, banks=banks)
        down_scale2 = gather_rows(all_down_scale2, positions, dim=0, banks=banks)
        # Match prefill's native Gate/Up projection, retaining decode's FP32 accumulator.
        projected = ax.dsl.create_tensor((1, expert_tile * 2 * channels), ax.fp32)
        ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=projected.shape, r=projected)
        # matmul: x [1,H]/BF16, gate [2GC,H]/FP4, scales [2GC,H/B]/E4M3-or-E8M0,
        # unit_scale [1]/FP32 -> projected [1,2GC]/FP32 NMC.
        ax.dsl.matmul(
            x,
            gate,
            w_scale=scale,
            w_scale2=unit_scale,
            transposed=True,
            output_dtype=ax.fp32,
            output_add_assign=True,
            r=projected,
        )
        projected = projected.reshape(expert_tile, 2, channels)
        # mul: projected [G,2,C]/FP32, scale2 [G,2,1]/FP32 -> [G,2,C]/x.dtype.
        projected = ax.dsl.mul(projected, scale2.reshape(expert_tile, 2, 1), output_dtype=x.dtype)
        gate_value = projected[:, :1, :].reshape(expert_tile, channels)
        up_value = projected[:, 1:, :].reshape(expert_tile, channels)
        activated = ax.dsl.create_tensor((expert_tile, intermediate), x.dtype, ax.MemoryType.SHARED_OCM)
        # silu: gate_value [G,C]/BF16 -> [G,C]/BF16.
        # mul: SiLU and up_value [G,C]/BF16 -> activation shard [G,C]/BF16.
        ax.dsl.mul(ax.dsl.silu(gate_value), up_value, r=activated[:, local_channels])
        axd.pub(activated)
        axd.sub(activated)
        down_total = ax.dsl.zeros((expert_tile, 1, width), ax.fp32)
        # matmul: activated [G,1,I]/x.dtype, down [G,D,I]/FP4,
        # down_scale [G,D,I/B]/E4M3-or-E8M0 -> [G,1,D]/FP32 NMC.
        ax.dsl.matmul(
            activated.reshape(expert_tile, 1, intermediate),
            down,
            w_scale=down_scale,
            transposed=True,
            output_dtype=ax.fp32,
            r=down_total,
            output_add_assign=True,
        )
        # mul: down_total [G,1,D]/FP32, down_scale2 [G,1,1]/FP32 -> [G,1,D]/x.dtype.
        result = ax.dsl.mul(down_total, down_scale2.reshape(-1, 1, 1), output_dtype=x.dtype)
        probabilities = gather_rows(route_weights.reshape(-1), positions, dim=0, banks=banks).reshape(expert_tile, 1, 1)
        # mul: result [G,1,D]/x.dtype, probabilities [G,1,1]/FP32 -> [G,1,D]/FP32.
        weighted = ax.dsl.mul(result, probabilities, output_dtype=ax.fp32)
        # Keep the original two-expert FP32 reduction order.
        for begin in range(0, expert_tile, 2):
            # sum: weighted[begin:begin+2] /FP32 -> contribution [1,D]/FP32.
            contribution = ax.dsl.sum(weighted[begin : begin + 2], dim=0, output_dtype=ax.fp32).reshape(1, width)
            # add: total and contribution [1,D]/FP32 -> total [1,D]/FP32.
            total = ax.dsl.add(total, contribution, output_dtype=ax.fp32)
        return total

    def body(pair, total, *owned):
        first, second = owned[:4], owned[4:]
        group = pair * two + one
        # add: group and one [1]/INT32 -> next_group [1]/INT32, reused by load and compute.
        next_group = group + one
        prepare(next_group, *first)
        total = compute(total, group, *second)
        prepare(group + two, *second)
        total = compute(total, next_group, *first)
        # Returning the same buffers preserves their OCM ownership. Only the
        # small FP32 sum changes allocation; no weight payload needs copying.
        return total, *owned

    first = buffers()
    prepare(zero, *first)
    total = ax.dsl.zeros((1, width), ax.fp32)
    groups = active // expert_tile
    if groups == 1:
        return compute(total, zero, *first)
    # Both loop operands need an initial value. Prime the two required groups
    # before entering Range; the first compute overlaps the second group read.
    second = buffers()
    prepare(one, *second)
    total = compute(total, zero, *first)
    pairs = (groups - 2) // 2
    if pairs:
        carried = ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero,
            ax.dsl.full((1,), ax.int32, pairs),
            one,
            body,
            total,
            *first,
            *second,
            unroll_factor=1,
        )
        total, first, second = carried[0], carried[1:5], carried[5:]
    if groups % 2:
        before_last = ax.dsl.full((1,), ax.int32, groups - 2)
        last = ax.dsl.full((1,), ax.int32, groups - 1)
        # The static tail needs its own tensor identity. Reusing the first
        # set here would let root-BODY scheduling overwrite an earlier read.
        final = buffers()
        prepare(last, *final)
        total = compute(total, before_last, *second)
        return compute(total, last, *final)
    return compute(total, ax.dsl.full((1,), ax.int32, groups - 1), *second)


def _decode_routed_experts(
    x,
    selected_ids,
    route_weights,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    shared_output,
    residual,
    output,
    fused_gate_up,
    core_id,
    core_num,
    banks=None,
):
    """Run expert groups and cooperative C waves through non-unrolled Ranges.

    G is expert_tile, C is channel_tile, W is wave_width, D is output_width.
    """
    axd.pub(selected_ids)
    axd.pub(route_weights)
    axd.sub(selected_ids)
    axd.sub(route_weights)
    if shared_output is not None:
        axd.pub(shared_output)
        axd.sub(shared_output)
    hidden_dim, intermediate = x.shape[-1], w_down.shape[-1]
    experts, active_experts = w_down.shape[0], selected_ids.shape[-1]
    expert_tile = gcd(2, active_experts)
    # C128/core covers I512 in one wave on four cores. A divisor tile keeps
    # every wave rectangular for other intermediate sizes as well.
    channel_tile = gcd(128, intermediate // core_num)
    wave_width = core_num * channel_tile
    assert intermediate % wave_width == 0
    wave_count = intermediate // wave_width
    hidden_per_core = (hidden_dim + core_num - 1) // core_num
    output_channels = slice(core_id * hidden_per_core, min((core_id + 1) * hidden_per_core, hidden_dim))
    output_width = output_channels.stop - output_channels.start
    scale_rows = output_channels

    # Routing inputs remain read-only until the expert Range completes. Use
    # their existing tensors directly; only the per-wave workspace is mutable.
    if shared_output is not None:
        shared_local = shared_output[:, output_channels]
    if residual is not None:
        residual_local = residual[:, output_channels]

    buffered_experts = gcd(4, active_experts)
    groups = active_experts // buffered_experts
    buffer_count = min(2, groups) + int(groups > 1 and groups % 2 != 0)
    workspace = (
        buffer_count * buffered_experts * ((2 * channel_tile * hidden_dim + hidden_per_core * intermediate) * 9 // 16)
    )
    if (
        fused_gate_up
        and wave_count == 1
        and w_gate.dtype == ax.nvfp4
        and w_scale_gate.dtype in (ax.fp8_e4m3, ax.mxe8m0)
        and w_scale_down.shape[-1] == intermediate // (32 if w_scale_down.dtype == ax.mxe8m0 else 16)
        and workspace <= 4 * 1024 * 1024
    ):
        total = _decode_prefetched_expert_groups(
            x,
            selected_ids,
            route_weights,
            w_gate,
            w_scale_gate,
            w_scale2_gate,
            w_down,
            w_scale_down,
            w_scale2_down,
            core_id,
            core_num,
            banks=banks,
        )
    else:
        zero = ax.dsl.zeros((1,), dtype=ax.int32)
        one = ax.dsl.full((1,), ax.int32, fill_value=1)
        unit_scale2 = ax.dsl.full((1,), ax.fp32, fill_value=1)
        expert_offsets = ax.dsl.from_numpy(np.arange(expert_tile, dtype=np.int32))
        expert_step = ax.dsl.full((1,), ax.int32, fill_value=expert_tile)
        wave_stride = ax.dsl.full((1,), ax.int32, fill_value=wave_width)
        core_offset = ax.dsl.full((1,), ax.int32, fill_value=core_id * channel_tile)
        wave_stop = ax.dsl.full((1,), ax.int32, fill_value=wave_count)

        # Rows represent [Top-K,C-wave], with all cores' C shards contiguous.
        # Different loop iterations own distinct rows, so fast cores cannot overwrite
        # data still being consumed by a slower core. Scatter and gather move rows.
        activated = ax.dsl.create_tensor((active_experts * wave_count, wave_width), x.dtype, ax.MemoryType.SHARED_OCM)
        local_channels = slice(core_id * channel_tile, (core_id + 1) * channel_tile)
        owned_activation = activated[:, local_channels]
        ax.dsl.expand(
            ax.dsl.zeros((1,), dtype=x.dtype),
            shape=owned_activation.shape,
            r=owned_activation,
        )
        wave_count_tensor = ax.dsl.full((1,), ax.int32, fill_value=wave_count)

        def expert_group_body(group_index, total):
            # [K] INT32 runtime Top-K positions -> [K] INT32 logical expert IDs.
            positions = group_index * expert_step + expert_offsets
            ids = gather_rows(selected_ids.reshape(-1), positions, dim=0, banks=banks)
            down_scale2 = _gather_topk_scale2(w_scale2_down, ids, banks=banks)
            scales2 = gather_rows(w_scale2_gate, ids, dim=0, banks=banks)

            def channel_body(wave_index, ids, positions, *state):
                # Parent-BODY results must be explicit operands of a nested Range.
                scales2 = state[0]
                down_total = state[-1]
                channel_start = wave_index * wave_stride + core_offset
                gate_up_rows = w_gate.reshape(experts, 2 * intermediate, hidden_dim)
                gate_up_scales = w_scale_gate.reshape(experts, 2 * intermediate, w_scale_gate.shape[-1])
                halves = ax.dsl.from_numpy(np.array([0, intermediate], dtype=np.int32))
                row_offsets = halves.reshape(1, 2, 1) + ax.dsl.from_numpy(
                    np.arange(channel_tile, dtype=np.int32)
                ).reshape(1, 1, channel_tile)
                expert_stride = ax.dsl.full((1,), ax.int32, fill_value=2 * intermediate)
                rows = ids.reshape(expert_tile, 1, 1) * expert_stride + channel_start + row_offsets
                gate_up = gather_rows(
                    gate_up_rows.reshape(-1, hidden_dim),
                    rows.reshape(-1),
                    dim=0,
                    banks=banks,
                )
                scales = gather_rows(
                    gate_up_scales.reshape(-1, w_scale_gate.shape[-1]),
                    rows.reshape(-1),
                    dim=0,
                    banks=banks,
                )
                # linear: x [1,H]/BF16, gate_up [2GC,H]/FP4,
                # scales [2GC,H/B]/E4M3-or-E8M0 -> [1,2GC]/FP32, viewed as [G,2,C].
                projected = linear(
                    x,
                    gate_up,
                    scales,
                    "decode_gate_up",
                    weight_scale2=None if scales.dtype == ax.mxe8m0 else unit_scale2,
                    ic_tile_size=min(512, hidden_dim),
                    oc_tile_size=256,
                    output_dtype=ax.fp32,
                ).reshape(expert_tile, 2, channel_tile)
                # mul: projected [G,2,C]/FP32, scales2 [G,2,1]/FP32 -> [G,2,C]/x.dtype.
                projected = ax.dsl.mul(
                    projected,
                    scales2.reshape(expert_tile, 2, 1),
                    output_dtype=x.dtype,
                )
                gate = projected[:, :1, :].reshape(expert_tile, channel_tile)
                up = projected[:, 1:, :].reshape(expert_tile, channel_tile)

                # [K,C/core] BF16 -> K disjoint [C] rows in preallocated SHOCM.
                activation_rows = positions * wave_count_tensor + wave_index
                scatter_rows(
                    # silu: gate [G,C]/x.dtype -> [G,C]/x.dtype.
                    # mul: SiLU and up [G,C]/x.dtype -> activation [G,C]/x.dtype.
                    ax.dsl.mul(ax.dsl.silu(gate), up),
                    activation_rows,
                    dim=0,
                    r=activated[:, local_channels],
                    banks=banks,
                )
                axd.pub(activated)
                axd.sub(activated)
                wave_values = gather_rows(activated, activation_rows, dim=0, banks=banks)
                # Flatten IC waves into rows so runtime C selection fetches each
                # Down payload once instead of gathering complete expert weights.
                down_rows = w_down.reshape(experts, hidden_dim * wave_count, wave_width)
                down_start = ax.dsl.full((1,), ax.int32, fill_value=output_channels.start * wave_count) + wave_index
                down = _gather_expert_rows(down_rows, ids, down_start, output_width, wave_count, banks=banks)
                scale_width = w_scale_down.shape[-1] // wave_count
                scale_tensor = w_scale_down.reshape(experts, w_scale_down.shape[-2] * wave_count, scale_width)
                scale_start = ax.dsl.full((1,), ax.int32, fill_value=scale_rows.start * wave_count) + wave_index
                down_scale = _gather_expert_rows(
                    scale_tensor,
                    ids,
                    scale_start,
                    scale_rows.stop - scale_rows.start,
                    wave_count,
                    banks=banks,
                )
                # [K,1,C] BF16 @ [K,H/core,C] weights -> [K,1,H/core] FP32 NMC.
                # matmul: wave_values [G,1,W]/x.dtype, down [G,D,W]/down.dtype,
                # down_scale down_scale.shape/down_scale.dtype -> down_total [G,1,D]/FP32.
                ax.dsl.matmul(
                    wave_values.reshape(expert_tile, 1, wave_width),
                    down,
                    w_scale=down_scale,
                    transposed=True,
                    output_dtype=ax.fp32,
                    r=down_total,
                    output_add_assign=True,
                )
                return (ids, positions, *state[:-1], down_total)

            down_total = ax.dsl.zeros((expert_tile, 1, output_width), dtype=ax.fp32)
            channel_inputs = [ids, positions, scales2]
            if wave_count == 1:
                # No loop boundary is needed for a single C wave; experts still
                # run through the non-unrolled Range below.
                down_total = channel_body(zero, *channel_inputs, down_total)[-1]
            else:
                down_total = ax.dsl.range(
                    ax.dsl.zeros((1,), dtype=ax.int32),
                    zero,
                    wave_stop,
                    one,
                    channel_body,
                    *channel_inputs,
                    down_total,
                    unroll_factor=1,
                )[-1]
            # mul: down_total [G,1,D]/FP32, down_scale2 [G,1,1]/FP32 -> [G,1,D]/x.dtype.
            projected = ax.dsl.mul(down_total, down_scale2.reshape(-1, 1, 1), output_dtype=x.dtype)
            weights = gather_rows(route_weights.reshape(-1), positions, dim=0, banks=banks).reshape(expert_tile, 1, 1)
            # mul: projected [G,1,D]/x.dtype, weights [G,1,1]/FP32 -> weighted [G,1,D]/FP32.
            weighted = ax.dsl.mul(projected, weights, output_dtype=ax.fp32)
            # sum: weighted [G,1,D]/FP32 -> result [1,D]/FP32, reducing experts.
            result = ax.dsl.sum(weighted, dim=0, output_dtype=ax.fp32).reshape(1, output_width)
            # add: total and result [1,D]/FP32 -> total [1,D]/FP32.
            return (ax.dsl.add(total, result, output_dtype=ax.fp32),)

        total = ax.dsl.zeros((1, output_width), dtype=ax.fp32)
        total = ax.dsl.range(
            ax.dsl.zeros((1,), dtype=ax.int32),
            zero,
            ax.dsl.full((1,), ax.int32, fill_value=active_experts // expert_tile),
            one,
            expert_group_body,
            total,
            unroll_factor=1,
        )[0]
    destination = output[:, output_channels] if output.memory_type != ax.MemoryType.DDR else None
    if shared_output is not None:
        # add: total [1,D]/FP32, shared_local [1,D]/x.dtype -> [1,D]/FP32 if a residual add follows,
        # otherwise directly to output.dtype.
        total = ax.dsl.add(
            total,
            shared_local,
            output_dtype=ax.fp32 if residual is not None else output.dtype,
            r=None if residual is not None else destination,
        )
    if residual is not None:
        # The final residual add writes directly to a fused on-chip handoff.
        # add: total [1,D]/FP32, residual_local [1,D]/x.dtype -> output shard [1,D]/output.dtype.
        total = ax.dsl.add(total, residual_local, output_dtype=output.dtype, r=destination)
    elif shared_output is None:
        # cast: total [1,D]/FP32 -> output shard [1,D]/output.dtype; no final add can own this rounding.
        total = ax.dsl.cast(total, dtype=output.dtype, r=destination)
    if output.memory_type == ax.MemoryType.DDR:
        store_tile(total, r=output[:, output_channels], banks=banks)


def _verify_routed_experts_ep4(
    normed,
    token_map,
    weight_map,
    accumulated,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    output_ax,
    core,
    cores,
    banks=None,
):
    """Zero-hazard ping-pong double-buffered EP-4 routed MoE for small/medium batches (2 <= T <= 32).

    - Uses disjoint ping/pong gate buffers (gw_a/gw_b) and fresh SSA up/down loads:
      every wave reads buffer X while prefetching next wave into buffer Y (zero WAR hazard,
      bit-exact deterministic across calls, ~221 GB/s CRUN effective DDR bandwidth).
    - Consumes row-major [tokens, experts] token_map/weight_map (no 4-core SHOCM word race).
    - Single 4-core SHARED_OCM reduction at end of layer.
    """
    tokens = token_map.shape[0]
    experts, hidden, intermediate = w_down.shape
    hidden_width = hidden // cores
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    assert cores == 4 and intermediate % 256 == 0 and hidden % 1024 == 0

    local_x = ax.dsl.create_tensor((tokens, hidden), ax.bf16)
    ax.dsl.move(normed, r=local_x)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    two = ax.dsl.full((1,), ax.int32, fill_value=2)
    four = ax.dsl.full((1,), ax.int32, fill_value=4)
    four_f32 = ax.dsl.full((1,), ax.fp32, fill_value=4.0)
    two_f32 = ax.dsl.full((1,), ax.fp32, fill_value=2.0)
    core_const = ax.dsl.full((1,), ax.int32, fill_value=core)

    counts = ax.dsl.sum(token_map, dim=0, output_dtype=ax.int32)
    weight_map_et = ax.dsl.transpose(weight_map, perm=(1, 0))
    active_ids, active_count = ax.dsl.nonzero(counts)
    active_i32 = ax.dsl.add(active_count, zero, output_dtype=ax.int32)
    last_valid = ax.dsl.sub(active_i32, one, output_dtype=ax.int32)
    n_waves = ax.dsl.cast(
        ax.dsl.floor(
            ax.dsl.div(
                ax.dsl.add(active_count, ax.dsl.full((1,), ax.fp32, fill_value=3.0), output_dtype=ax.fp32),
                four_f32,
                output_dtype=ax.fp32,
            )
        ),
        dtype=ax.int32,
    )
    local_acc = ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=(tokens, hidden))

    w_g_only = w_gate[:, :intermediate, :]
    ws_g_only = w_scale_gate[:, :intermediate, :]
    w_u_only = w_gate[:, intermediate:, :]
    ws_u_only = w_scale_gate[:, intermediate:, :]
    use_e8m0_gate = w_scale_gate.dtype == ax.mxe8m0
    use_e8m0_down = w_scale_down.dtype == ax.mxe8m0

    def load_gate_for_wave(w_i32, dst_w, dst_s):
        idx = ax.dsl.minimum(
            ax.dsl.add(ax.dsl.mul(w_i32, four, output_dtype=ax.int32), core_const, output_dtype=ax.int32),
            last_valid,
        )
        exp = gather_rows(active_ids, idx, dim=0, banks=banks).reshape(1)
        load_tile(w_g_only, index=exp, r=dst_w, banks=banks)
        load_tile(ws_g_only, index=exp, r=dst_s, banks=banks)

    def run_wave(wave, acc, cur_gw, cur_gs, pf_wave, pf_gw, pf_gs):
        idx = ax.dsl.add(ax.dsl.mul(wave, four, output_dtype=ax.int32), core_const, output_dtype=ax.int32)
        rem = ax.dsl.sub(active_i32, idx, output_dtype=ax.int32)
        valid_f = ax.dsl.cast(ax.dsl.minimum(ax.dsl.maximum(rem, zero), one), dtype=ax.bf16)
        safe_idx = ax.dsl.minimum(idx, last_valid)
        expert = gather_rows(active_ids, safe_idx, dim=0, banks=banks).reshape(1)
        w_row = ax.dsl.mul(
            gather_rows(weight_map_et, expert, dim=0, banks=banks).reshape(tokens, 1),
            valid_f,
            output_dtype=ax.bf16,
        )
        gate_s2 = gather_rows(w_scale2_gate, expert, dim=0, banks=banks).reshape(1, 2)
        g_s2 = gate_s2[:, :1].reshape(1)
        u_s2 = gate_s2[:, 1:].reshape(1)
        down_s2 = gather_rows(w_scale2_down, expert, dim=0, banks=banks).reshape(1)

        up_w = load_tile(w_u_only, index=expert, banks=banks)
        up_s = load_tile(ws_u_only, index=expert, banks=banks)
        g_proj = ax.dsl.matmul(
            local_x,
            cur_gw,
            w_scale=cur_gs,
            w_scale2=None if use_e8m0_gate else g_s2,
            transposed=True,
            output_dtype=ax.bf16,
        )

        down_w = load_tile(w_down, index=expert, banks=banks)
        down_s = load_tile(w_scale_down, index=expert, banks=banks)
        u_proj = ax.dsl.matmul(
            local_x,
            up_w,
            w_scale=up_s,
            w_scale2=None if use_e8m0_gate else u_s2,
            transposed=True,
            output_dtype=ax.bf16,
        )
        act = ax.dsl.mul(ax.dsl.silu(g_proj), u_proj, output_dtype=ax.bf16)

        if pf_wave is not None:
            load_gate_for_wave(pf_wave, pf_gw, pf_gs)
        dout = ax.dsl.matmul(
            act,
            down_w,
            w_scale=down_s,
            w_scale2=None if use_e8m0_down else down_s2,
            transposed=True,
            output_dtype=ax.bf16,
        )
        dout = ax.dsl.mul(dout, w_row, output_dtype=ax.bf16)
        return ax.dsl.add(acc, dout, output_dtype=ax.fp32)

    gw_a = ax.dsl.create_tensor((intermediate, hidden), w_gate.dtype)
    gs_a = ax.dsl.create_tensor((intermediate, w_scale_gate.shape[-1]), w_scale_gate.dtype)
    gw_b = ax.dsl.create_tensor((intermediate, hidden), w_gate.dtype)
    gs_b = ax.dsl.create_tensor((intermediate, w_scale_gate.shape[-1]), w_scale_gate.dtype)

    load_gate_for_wave(zero, gw_a, gs_a)
    load_gate_for_wave(one, gw_b, gs_b)
    local_acc = run_wave(zero, local_acc, gw_a, gs_a, None, None, None)

    pairs = ax.dsl.cast(
        ax.dsl.floor(
            ax.dsl.div(ax.dsl.cast(ax.dsl.sub(n_waves, two, output_dtype=ax.int32), dtype=ax.fp32), two_f32, output_dtype=ax.fp32)
        ),
        dtype=ax.int32,
    )

    def pair_body(p, acc, ga, sa, gb, sb):
        w1 = ax.dsl.add(ax.dsl.mul(p, two, output_dtype=ax.int32), one, output_dtype=ax.int32)
        w2 = ax.dsl.add(w1, one, output_dtype=ax.int32)
        w3 = ax.dsl.add(w2, one, output_dtype=ax.int32)
        acc = run_wave(w1, acc, gb, sb, w2, ga, sa)
        acc = run_wave(w2, acc, ga, sa, w3, gb, sb)
        return (acc, ga, sa, gb, sb)

    local_acc, gw_a, gs_a, gw_b, gs_b = ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32), zero, pairs, one, pair_body, local_acc, gw_a, gs_a, gw_b, gs_b, unroll_factor=1
    )

    w_rem = ax.dsl.add(ax.dsl.mul(pairs, two, output_dtype=ax.int32), one, output_dtype=ax.int32)
    has_two = ax.dsl.sub(ax.dsl.sub(n_waves, w_rem, output_dtype=ax.int32), one, output_dtype=ax.int32)
    w_last = ax.dsl.add(w_rem, one, output_dtype=ax.int32)
    local_acc = run_wave(w_rem, local_acc, gw_b, gs_b, w_last, gw_a, gs_a)

    def tail2(_, acc):
        return (run_wave(w_last, acc, gw_a, gs_a, None, None, None),)

    (local_acc,) = ax.dsl.range(ax.dsl.zeros((1,), ax.int32), zero, has_two, one, tail2, local_acc, unroll_factor=1)

    reduce_buf = ax.dsl.create_tensor((cores, tokens, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    ax.dsl.cast(local_acc, dtype=ax.bf16, r=reduce_buf[core : core + 1].reshape(tokens, hidden))
    axd.pub(reduce_buf)
    axd.sub(reduce_buf)

    s01 = ax.dsl.add(
        reduce_buf[0:1, :, hs].reshape(tokens, hidden_width),
        reduce_buf[1:2, :, hs].reshape(tokens, hidden_width),
        output_dtype=ax.fp32,
    )
    s23 = ax.dsl.add(
        reduce_buf[2:3, :, hs].reshape(tokens, hidden_width),
        reduce_buf[3:4, :, hs].reshape(tokens, hidden_width),
        output_dtype=ax.fp32,
    )
    routed_shard = ax.dsl.add(s01, s23, output_dtype=ax.bf16)
    final_shard = ax.dsl.add(accumulated[:tokens], routed_shard, output_dtype=ax.bf16)
    ax.dsl.store(final_shard, r=output_ax[:, hs])
    return output_ax


def _prefill_routed_experts(
    x,
    token_map,
    weight_map,
    accumulated,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    output,
    core,
    cores,
    row_tile,
    keep_input_resident=False,
    banks=None,
):
    """Visit active experts in ID order, one expert at a time.

    All four cores cooperate on an expert: Gate/Up owns I/cores channels,
    Down owns H/cores output channels. Active experts load their weight
    shards once into private OCM and reuse them for every token tile.
    R is row_tile, C is I/cores, D is H/cores.
    Discover nonempty experts once and prefetch the next expert's weights.
    For DDR-backed input, also prefetch its first token tile. The final
    expert consumes the cache without another lookahead load.
    """
    tokens = token_map.shape[1]
    experts, hidden, intermediate = w_down.shape
    hidden_width = hidden // cores
    channels = intermediate // cores
    prefetch_input = tokens > 2048 and not keep_input_resident
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    cs = slice(core * channels, (core + 1) * channels)
    local_input = x[:, hs] if prefetch_input else load_tile(x[:, hs], banks=banks)
    shared_input = ax.dsl.create_tensor((row_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    activated = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
    epoch = ax.dsl.create_tensor(
        (cores, ((row_tile + 63) // 64) * ((hidden_width + 255) // 256)),
        ax.bf16,
        ax.MemoryType.SHARED_OCM,
    )
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    tile = ax.dsl.full((1,), ax.int32, fill_value=row_tile)
    sentinel = ax.dsl.full((1,), ax.int32, fill_value=tokens)
    expert_loop_index = ax.dsl.zeros((1,), ax.int32)
    token_loop_index = ax.dsl.zeros((1,), ax.int32)
    final_token_loop_index = ax.dsl.zeros((1,), ax.int32)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    positions = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
    unit_scale = ax.dsl.full((1,), ax.fp32, fill_value=1)

    def prepare_tokens(indices, count, weight_row, slots, *, r=None):
        raw = gather_rows(indices.reshape(tokens), slots, dim=0, banks=banks)
        # sub: count [1]/UINT32, slots [R]/INT32 -> remaining [R]/INT32.
        # maximum: remaining [R]/INT32, zero [1]/INT32 -> nonnegative [R]/INT32.
        # minimum: nonnegative [R]/INT32, one [1]/INT32 -> active mask [R]/INT32.
        active = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(count, slots, output_dtype=ax.int32), zero), one)
        selected = raw * active
        # NonZero leaves padded indices unspecified. Gather a valid input row,
        # zero its probability, and scatter the inactive result to the sentinel.
        rows = selected + sentinel * (one - active)
        weights = gather_rows(weight_row.reshape(tokens), selected, dim=0, banks=banks)
        # mul: gathered weights [R]/BF16, active [R]/INT32 -> [R]/BF16, viewed as weights [R,1].
        weights = ax.dsl.mul(weights, active, output_dtype=ax.bf16).reshape(-1, 1)
        loaded = gather_rows(local_input, selected, dim=0, r=r, banks=banks)
        return rows, weights, loaded

    def chunk_body(
        chunk,
        indices,
        count,
        weight_row,
        total,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        prepared=None,
    ):
        if prepared is None:
            slots = chunk * tile + positions
            rows, weights, _ = prepare_tokens(indices, count, weight_row, slots, r=shared_input[:, hs])
        else:
            rows, weights, loaded_input = prepared
            ax.dsl.move(loaded_input, r=shared_input[:, hs])
        axd.pub(shared_input)
        axd.sub(shared_input)

        # One MatMul lets native IC jobs share an atomic NMC destination.
        projected = ax.dsl.expand(zero_bf16, shape=(row_tile, 2 * channels))
        # matmul: shared_input [R,H]/BF16, gate_weight [2C,H]/FP4,
        # gate_scale [2C,H/B]/E4M3-or-E8M0, unit_scale [1]/FP32 -> [R,2C]/BF16 NMC.
        ax.dsl.matmul(
            shared_input,
            gate_weight,
            w_scale=gate_scale,
            w_scale2=unit_scale,
            transposed=True,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=projected,
        )
        # mul: projected [R,2,C]/BF16, gate_scale2 [1,2,1]/FP32 -> [R,2,C]/BF16.
        projected = ax.dsl.mul(projected.reshape(row_tile, 2, channels), gate_scale2, output_dtype=ax.bf16)
        gate = projected[:, :1].reshape(row_tile, channels)
        up = projected[:, 1:].reshape(row_tile, channels)
        # silu: gate [R,C]/BF16 -> [R,C]/BF16.
        # mul: SiLU and up [R,C]/BF16 -> swiglu [R,C]/BF16.
        swiglu = ax.dsl.mul(ax.dsl.silu(gate), up, output_dtype=ax.bf16)
        # mul: swiglu [R,C]/BF16, weights [R,1]/BF16 -> activation shard [R,C]/BF16.
        ax.dsl.mul(swiglu, weights, output_dtype=ax.bf16, r=activated[:, cs])
        axd.pub(activated)
        axd.sub(activated)

        result = ax.dsl.create_tensor((row_tile, hidden_width), ax.bf16)
        for m in range(0, row_tile, 64):
            m_stop = min(m + 64, row_tile)
            # matmul: activated [m_stop-m,I]/BF16, down_weight [D,I]/FP4,
            # down_scale [D,I/B]/E4M3-or-E8M0, down_scale2 [1]/FP32 -> [m_stop-m,D]/BF16.
            ax.dsl.matmul(
                activated[m:m_stop],
                down_weight,
                w_scale=down_scale,
                w_scale2=down_scale2,
                transposed=True,
                output_dtype=ax.bf16,
                r=result[m:m_stop],
            )
        # index_add: result [R,D]/BF16, rows [R]/INT32 -> total [T+1,D]/BF16.
        ax.dsl.index_add(result, rows, dim=0, r=total)
        # Publish a completion value from every physical output tile.
        completed = [result[m : m + 1, o : o + 1] for m in range(0, row_tile, 64) for o in range(0, hidden_width, 256)]
        ax.dsl.concat(*completed, dim=1, r=epoch[core : core + 1])
        axd.pub(epoch)
        axd.sub(epoch)
        return (
            indices,
            count,
            weight_row,
            total,
            gate_weight,
            gate_scale,
            gate_scale2,
            down_weight,
            down_scale,
            down_scale2,
        )

    def load_weights(expert):
        gate_weight, gate_scale, down_weight, down_scale = _load_expert_weight_tiles(
            expert, w_gate, w_scale_gate, w_down, w_scale_down, cs, hs, banks=banks
        )
        gate_scale2 = gather_rows(w_scale2_gate, expert, dim=0, banks=banks).reshape(1, 2, 1)
        down_scale2 = gather_rows(w_scale2_down, expert, dim=0, banks=banks).reshape(1)
        return (
            gate_weight,
            gate_scale,
            gate_scale2,
            down_weight,
            down_scale,
            down_scale2,
        )

    def load_routes(expert):
        # nonzero: expert token map [1,T]/UINT8 -> indices [1,T]/INT32, count [1,1]/UINT32.
        indices, count = ax.dsl.nonzero(gather_rows(token_map, expert, dim=0, banks=banks))
        weight_row = gather_rows(weight_map, expert, dim=0, banks=banks)
        return indices, count.reshape(1), weight_row

    def expert_body(
        expert_index,
        total,
        indices,
        count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        *prepared,
    ):
        first_tile = chunk_body(
            zero,
            indices,
            count,
            weight_row,
            total,
            gate_weight,
            gate_scale,
            gate_scale2,
            down_weight,
            down_scale,
            down_scale2,
            prepared=prepared if prefetch_input else None,
        )
        # Only immutable next-expert data is prepared ahead of computation.
        next_expert = gather_rows(active_ids, expert_index + one, dim=0, banks=banks).reshape(1)
        next_routes = load_routes(next_expert)
        next_weights = load_weights(next_expert)
        next_prepared = prepare_tokens(*next_routes, positions) if prefetch_input else ()
        # div: count [1]/UINT32, tile [1]/INT32 -> tile count [1]/FP32.
        # ceil: tile count [1]/FP32 -> stop [1]/INT32.
        stop = ax.dsl.ceil(ax.dsl.div(count, tile, output_dtype=ax.fp32))
        total = ax.dsl.range(token_loop_index, one, stop, one, chunk_body, *first_tile, unroll_factor=1)[3]
        return total, *next_routes, *next_weights, *next_prepared

    # sum: token_map [E,T]/UINT8 -> counts [E]/INT32, reducing tokens.
    counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
    # nonzero: counts [E]/INT32 -> active_ids [E]/INT32, active_count [1]/UINT32.
    active_ids, active_count = ax.dsl.nonzero(counts)
    # Counts fit in [1,E]. Produce the signed Range bound in the subtraction.
    # sub: active_count [1]/UINT32, one [1]/INT32 -> active_stop [1]/INT32.
    active_stop = ax.dsl.sub(active_count, one, output_dtype=ax.int32)
    # Nonempty tokens with top_k >= 1 always select an expert. Keep routing
    # and collective pub/sub in this scope instead of an unreachable If.
    expert = gather_rows(active_ids, zero, dim=0, banks=banks).reshape(1)
    routes = load_routes(expert)
    cached_weights = load_weights(expert)
    prepared = prepare_tokens(*routes, positions) if prefetch_input else ()
    state = ax.dsl.range(
        expert_loop_index,
        zero,
        active_stop,
        one,
        expert_body,
        accumulated,
        *routes,
        *cached_weights,
        *prepared,
        unroll_factor=1,
    )
    # The final expert consumes the cache without an out-of-range prefetch.
    (
        total,
        indices,
        token_count,
        weight_row,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        *prepared,
    ) = state
    first_tile = chunk_body(
        zero,
        indices,
        token_count,
        weight_row,
        total,
        gate_weight,
        gate_scale,
        gate_scale2,
        down_weight,
        down_scale,
        down_scale2,
        prepared=prepared if prefetch_input else None,
    )
    # div: token_count [1]/UINT32, tile [1]/INT32 -> tile count [1]/FP32.
    # ceil: tile count [1]/FP32 -> stop [1]/INT32.
    stop = ax.dsl.ceil(ax.dsl.div(token_count, tile, output_dtype=ax.fp32))
    accumulated = ax.dsl.range(
        final_token_loop_index,
        one,
        stop,
        one,
        chunk_body,
        *first_tile,
        unroll_factor=1,
    )[3]
    store_tile(accumulated[:tokens], r=output[:, hs], banks=banks)
    return output


def _prefill_router_projection(x, weight):
    """Accumulate independent native IC partitions through one FP32 NMC call."""
    result = ax.dsl.create_tensor((*x.shape[:-1], weight.shape[0]), ax.fp32, name="prefill_router_accumulator")
    ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=result.shape, r=result)
    # Keep all rows in each IC shard to amortize CONV startup. Native NMC
    # combines the independent shards without an explicit TENG reduction.
    # matmul: x [R,H]/BF16, weight [E_c,H]/BF16 -> result [R,E_c]/FP32 NMC.
    return ax.dsl.matmul(
        x,
        weight,
        transposed=True,
        output_dtype=ax.fp32,
        output_add_assign=True,
        r=result,
    )


def _prefill_shared_gate_projection(x, weight, output_dtype=ax.fp32):
    """Keep the single-output gate on TENG with FP32 products and reduction."""
    # mul: x [R,H]/BF16, weight [1,H]/BF16 -> product [R,H]/FP32.
    product = ax.dsl.mul(x, weight.reshape(1, -1), output_dtype=ax.fp32)
    # sum: product [R,H]/FP32 -> [R,1]/output_dtype, reducing H.
    return ax.dsl.sum(product, dim=-1, keepdim=True, output_dtype=output_dtype)


def _prefill_moe(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_route,
    w_scale_route,
    w_scale2_route,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_down,
    w_scale_down,
    w_scale2_down,
    top_k,
    num_experts,
    norm_topk_prob,
    output_ax,
    expert_row_tile,
    input_norm_w=None,
    norm_eps=1e-06,
    add_residual=False,
    keep_input_resident=False,
    banks=None,
    router_dtype=ax.bf16,
    valid_tokens=None,
):
    """Stream 256-token preparation tiles, then process routed experts in C shards.

    R=256, R_c=R/cores, E_c=E/cores, C=I/cores and D=H/cores.
    Four cores stream 256-token blocks for any positive multiple of 256. Expert tiles
    contain 128 rows by default. The DDR output
    holds normalized input until all expert readers finish; its final write is
    therefore after the routed Range. Each core keeps [T+1,H/4] BF16 output,
    including shared-expert and residual contributions, in private OCM.
    """

    tokens, hidden = x.shape[-2:]
    core, cores = ax.program_id(0), ax.num_programs(0)
    experts = num_experts
    intermediate = w_down.shape[-1]
    # Full-model activations do not fit SHOCM. The output DDR buffer holds
    # normalized input until every expert has finished reading it.
    assert cores == 4 and tokens > 0 and (tokens % 256 == 0 or (tokens < 256 and tokens % 4 == 0))
    row_tile = min(256, tokens)
    expert_row_tile = min(expert_row_tile, tokens)
    assert expert_row_tile > 0 and tokens % expert_row_tile == 0
    assert w_gate.dtype == ax.nvfp4
    assert hidden % cores == 0 and intermediate % cores == 0 and experts % 4 == 0
    hs = slice(core * (hidden // cores), (core + 1) * (hidden // cores))
    cs = slice(core * (intermediate // cores), (core + 1) * (intermediate // cores))
    es = slice(core * (experts // cores), (core + 1) * (experts // cores))
    ts = slice(core * (row_tile // cores), (core + 1) * (row_tile // cores))
    single_verify_tile = tokens <= 32 and row_tile == tokens
    zero_u8 = ax.dsl.zeros((1,), ax.uint8)
    zero_bf16 = ax.dsl.zeros((1,), ax.bf16)
    if single_verify_tile:
        token_map = ax.dsl.create_tensor((tokens, experts), ax.uint8, ax.MemoryType.SHARED_OCM)
        weight_map = ax.dsl.create_tensor((tokens, experts), ax.bf16, ax.MemoryType.SHARED_OCM)
    else:
        token_map = ax.dsl.create_tensor((experts, tokens), ax.uint8, ax.MemoryType.SHARED_OCM)
        weight_map = ax.dsl.create_tensor((experts, tokens), ax.bf16, ax.MemoryType.SHARED_OCM)
        ax.dsl.expand(zero_u8, shape=(experts // cores, tokens), r=token_map[es])
        ax.dsl.expand(zero_bf16, shape=(experts // cores, tokens), r=weight_map[es])
        axd.pub(token_map)
        axd.pub(weight_map)
        axd.sub(token_map)
        axd.sub(weight_map)
    accumulated = ax.dsl.create_tensor((tokens + 1, hidden // cores), ax.bf16)
    # Preparation overwrites every real row before routing; only the inactive
    # scatter sentinel needs initialization.
    ax.dsl.expand(zero_bf16, shape=(1, hidden // cores), r=accumulated[tokens : tokens + 1])
    normed = ax.dsl.create_tensor((row_tile, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    router = ax.dsl.create_tensor((row_tile, experts), router_dtype, ax.MemoryType.SHARED_OCM)
    if shared_expert_gate is not None:
        activation = ax.dsl.create_tensor((row_tile, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        shared_gate = ax.dsl.create_tensor((row_tile, 1), ax.bf16, ax.MemoryType.SHARED_OCM)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    stride = ax.dsl.full((1,), ax.int32, fill_value=row_tile)
    positions = ax.dsl.from_numpy(np.arange(row_tile, dtype=np.int32))
    token_stride = ax.dsl.full((1,), ax.int32, fill_value=tokens)
    unit = ax.dsl.full((1,), ax.fp32, fill_value=1)
    preparation_index = ax.dsl.zeros((1,), ax.int32)
    preparation_tiles = ax.dsl.full((1,), ax.int32, fill_value=tokens // row_tile)
    route_membership = ax.dsl.full((row_tile // cores * top_k,), ax.uint8, fill_value=1)
    valid_tokens_ocm = (load_tile(valid_tokens) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens) if valid_tokens is not None else None
    # These operands are immutable across preparation tiles. Carry their OCM
    # views explicitly through the Range instead of rereading DDR each time.
    router_weight = load_tile(w_route[es], banks=banks)
    # mul: router channel scales [E_c,1]/FP32, global scale [1]/FP32 -> [E_c,1]/FP32.
    router_scale = ax.dsl.mul(
        load_tile(w_scale_route[es], banks=banks),
        load_tile(w_scale2_route, banks=banks),
    )
    # Shared-expert weights have the same lifetime as the cached router shard.
    shared_operands = ()
    if shared_expert_gate is not None:
        channels = intermediate // cores
        shared_gate_up = ax.dsl.create_tensor((2 * channels, hidden), w_shared_expert_mlp_gate.dtype)
        shared_gate_up_scale = ax.dsl.create_tensor(
            (2 * channels, w_scale_shared_expert_mlp_gate.shape[-1]), w_scale_shared_expert_mlp_gate.dtype
        )
        shared_gate_up_scale2 = ax.dsl.create_tensor((1, 2, 1), w_scale2_shared_expert_mlp_gate.dtype)
        # Fill the final Gate/Up layouts directly instead of concatenating private loads.
        load_tile(w_shared_expert_mlp_gate[cs], r=shared_gate_up[:channels], banks=banks)
        load_tile(w_shared_expert_mlp_up[cs], r=shared_gate_up[channels:], banks=banks)
        load_tile(w_scale_shared_expert_mlp_gate[cs], r=shared_gate_up_scale[:channels], banks=banks)
        load_tile(w_scale_shared_expert_mlp_up[cs], r=shared_gate_up_scale[channels:], banks=banks)
        load_tile(w_scale2_shared_expert_mlp_gate, r=shared_gate_up_scale2[:, :1].reshape(1), banks=banks)
        load_tile(w_scale2_shared_expert_mlp_up, r=shared_gate_up_scale2[:, 1:].reshape(1), banks=banks)
        shared_operands = (
            shared_gate_up,
            shared_gate_up_scale,
            shared_gate_up_scale2,
            load_tile(w_shared_expert_mlp_down[hs], banks=banks),
            load_tile(w_scale_shared_expert_mlp_down[hs], banks=banks),
            load_tile(w_scale2_shared_expert_mlp_down, banks=banks),
            load_tile(shared_expert_gate, banks=banks),
        )

    def prepare_tile(
        tile,
        loop_map,
        loop_weights,
        total,
        normalized_input,
        router_weight,
        router_scale,
        *shared_operands,
        first=False,
    ):
        rows = tile * stride + positions
        local = gather_rows(
            x,
            rows[ts],
            dim=0,
            banks=banks,
            r=normed[ts] if input_norm_w is None else None,
        )
        if input_norm_w is not None:
            # rmsnorm: local [R_c,H]/BF16, norm weight [H]/BF16 -> normed shard [R_c,H]/BF16.
            rmsnorm(
                local,
                load_tile(input_norm_w, banks=banks),
                eps=norm_eps,
                r=normed[ts],
            )
        if shared_expert_gate is not None:
            (
                shared_gate_up,
                shared_gate_up_scale,
                shared_gate_up_scale2,
                shared_down,
                shared_down_scale,
                shared_down_scale2,
                shared_gate_weight,
            ) = shared_operands
            # This projection needs only this core's normalized row shard;
            # start it before waiting for the complete shared input tile.
            # sigmoid: shared gate projection [R_c,1]/BF16 -> shared_gate shard [R_c,1]/BF16.
            ax.dsl.sigmoid(
                _prefill_shared_gate_projection(normed[ts], shared_gate_weight, output_dtype=ax.bf16),
                r=shared_gate[ts],
            )
        axd.pub(normed)
        axd.sub(normed)
        if tokens > 32:
            if first:
                store_tile(normed[ts], r=normalized_input[ts], banks=banks)
            else:
                scatter_rows(normed[ts], rows[ts], dim=0, r=normalized_input, banks=banks)
        logits = _prefill_router_projection(normed, router_weight)
        # mul: logits [R,E_c]/FP32, router_scale [1,E_c]/FP32 -> router shard [R,E_c]/router_dtype.
        ax.dsl.mul(logits, router_scale.reshape(1, -1), output_dtype=router_dtype, r=router[:, es])
        axd.pub(router)
        axd.sub(router)
        if norm_topk_prob:
            # Normalizing selected softmax probabilities equals softmax on
            # selected logits; avoid exponentiating all experts for every row.
            # topk: router shard [R_c,E]/router_dtype -> logits [R_c,K]/router_dtype, ids [R_c,K]/INT32.
            logits, ids = ax.dsl.topk(router[ts], k=top_k, dim=-1)
            # softmax: selected logits [R_c,K]/router_dtype -> values [R_c,K]/BF16.
            values = ax.dsl.softmax(logits, dim=-1, output_dtype=ax.bf16)
        else:
            # softmax: router shard [R_c,E]/router_dtype -> probabilities [R_c,E]/FP32.
            probabilities = ax.dsl.softmax(router[ts], dim=-1, output_dtype=ax.fp32)
            # topk: probabilities [R_c,E]/FP32 -> values [R_c,K]/FP32, ids [R_c,K]/INT32.
            values, ids = ax.dsl.topk(probabilities, k=top_k, dim=-1)
            # Top-K must select from FP32 probabilities before rounding storage.
            # cast: values [R_c,K]/FP32 -> route weights [R_c,K]/BF16.
            values = ax.dsl.cast(values, dtype=ax.bf16)
        if valid_tokens is not None:
            row_ok = ax.dsl.minimum(ax.dsl.maximum(ax.dsl.sub(valid_tokens_ocm, rows[ts], output_dtype=ax.int32), zero), one)
            row_ok_u8 = ax.dsl.cast(row_ok, dtype=ax.uint8).reshape(-1, 1)
            row_ok_bf16 = ax.dsl.cast(row_ok, dtype=ax.bf16).reshape(-1, 1)
            values = ax.dsl.mul(values, row_ok_bf16, output_dtype=ax.bf16)
            row_mem = ax.dsl.expand(row_ok_u8, shape=(row_tile // cores, top_k)).reshape(-1)
        else:
            row_mem = route_membership
        if single_verify_tile:
            # Private-OCM scatter into disjoint [R_c, E] rows avoids 4-core SHOCM word-sharing races!
            rc = row_tile // cores
            local_rows = ax.dsl.from_numpy(np.arange(rc, dtype=np.int32)).reshape(-1, 1)
            exp_stride = ax.dsl.full((1,), ax.int32, fill_value=experts)
            local_locs = (local_rows * exp_stride + ids).reshape(-1)
            loc_w = ax.dsl.expand(zero_bf16, shape=(rc, experts))
            loc_m = ax.dsl.expand(zero_u8, shape=(rc, experts))
            ax.dsl.scatter(values.reshape(-1), local_locs, dim=0, r=loc_w.reshape(-1))
            ax.dsl.scatter(row_mem, local_locs, dim=0, r=loc_m.reshape(-1))
            ax.dsl.move(loc_w, r=loop_weights[ts])
            ax.dsl.move(loc_m, r=loop_map[ts])
        else:
            locations = (ids * token_stride + rows[ts].reshape(-1, 1)).reshape(-1)
            ax.dsl.scatter(values.reshape(-1), locations, dim=0, r=loop_weights.reshape(-1))
            ax.dsl.scatter(row_mem, locations, dim=0, r=loop_map.reshape(-1))
        if shared_expert_gate is not None:
            if single_verify_tile:
                # Direct 1-shot shared gate/up matmul (288 KB, zero ic_tile=512 splitting!)
                projected = ax.dsl.matmul(
                    normed,
                    shared_gate_up,
                    w_scale=shared_gate_up_scale,
                    w_scale2=None if shared_gate_up_scale.dtype == ax.mxe8m0 else unit,
                    transposed=True,
                    output_dtype=ax.bf16,
                )
            else:
                projected = linear(
                    normed,
                    shared_gate_up,
                    shared_gate_up_scale,
                    "prefill_shared_gate_up",
                    weight_scale2=None if shared_gate_up_scale.dtype == ax.mxe8m0 else unit,
                    ic_tile_size=512,
                    m_tile_size=min(64, row_tile),
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
            projected = ax.dsl.mul(
                projected.reshape(row_tile, 2, intermediate // cores),
                shared_gate_up_scale2,
                output_dtype=ax.bf16,
            )
            gate = projected[:, :1].reshape(row_tile, -1)
            up = projected[:, 1:].reshape(row_tile, -1)
            ax.dsl.mul(ax.dsl.silu(gate), up, r=activation[:, cs])
            axd.pub(activation)
            axd.pub(shared_gate)
            if single_verify_tile:
                # Merge token_map/weight_map barrier into activation/shared_gate barrier (-40 barriers/round!)
                axd.pub(loop_map)
                axd.pub(loop_weights)
            axd.sub(activation)
            axd.sub(shared_gate)
            if single_verify_tile:
                axd.sub(loop_map)
                axd.sub(loop_weights)
                # Direct 1-shot shared down matmul (144 KB, zero oc_tile=256 splitting!)
                result = ax.dsl.matmul(
                    activation,
                    shared_down,
                    w_scale=shared_down_scale,
                    w_scale2=None if shared_down_scale.dtype == ax.mxe8m0 else shared_down_scale2,
                    transposed=True,
                    output_dtype=ax.bf16,
                )
            else:
                result = linear(
                    activation,
                    shared_down,
                    shared_down_scale,
                    "prefill_shared_down",
                    weight_scale2=None if shared_down_scale.dtype == ax.mxe8m0 else shared_down_scale2,
                    oc_tile_size=256,
                    m_tile_size=min(64, row_tile),
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
            result = ax.dsl.mul(result, shared_gate, output_dtype=ax.bf16)
        else:
            result = ax.dsl.expand(zero_bf16, shape=(row_tile, hidden // cores))
        if add_residual:
            result = ax.dsl.add(
                result,
                gather_rows(x[:, hs], rows, dim=0, banks=banks),
                output_dtype=ax.bf16,
            )
        scatter_rows(result, rows, dim=0, r=total, banks=banks)
        if not single_verify_tile:
            # Both input and shared-expert scratch are reused by the next tile.
            axd.pub(normed)
            axd.sub(normed)
        return (
            loop_map,
            loop_weights,
            total,
            normalized_input,
            router_weight,
            router_scale,
            *shared_operands,
        )

    prepared = prepare_tile(
        zero,
        token_map,
        weight_map,
        accumulated,
        output_ax,
        router_weight,
        router_scale,
        *shared_operands,
        first=True,
    )
    single_verify_tile = tokens <= 32 and row_tile == tokens
    if not single_verify_tile:
        prepared = ax.dsl.range(
            preparation_index,
            one,
            preparation_tiles,
            one,
            prepare_tile,
            *prepared,
            unroll_factor=1,
        )
    token_map, weight_map, accumulated, normalized_input = prepared[:4]
    if not (single_verify_tile and shared_expert_gate is not None):
        axd.pub(token_map)
        axd.pub(weight_map)
        axd.sub(token_map)
        axd.sub(weight_map)
    if tokens <= 32 and intermediate % 256 == 0 and hidden % 1024 == 0:
        return _verify_routed_experts_ep4(
            normed,
            token_map,
            weight_map,
            accumulated,
            w_gate,
            w_scale_gate,
            w_scale2_gate,
            w_down,
            w_scale_down,
            w_scale2_down,
            output_ax,
            core,
            cores,
            banks=banks,
        )
    axd.pub(output_ax)
    axd.sub(output_ax)
    return _prefill_routed_experts(
        output_ax,
        token_map,
        weight_map,
        accumulated,
        w_gate,
        w_scale_gate,
        w_scale2_gate,
        w_down,
        w_scale_down,
        w_scale2_down,
        output_ax,
        core,
        cores,
        row_tile=expert_row_tile,
        keep_input_resident=keep_input_resident,
        banks=banks,
    )


def _prepare_decode_input(x, input_norm_w, norm_eps, banks=None):
    """Stage and normalize the decode token, retaining the residual input."""
    core = ax.program_id(0)
    staged = x
    if x.memory_type == ax.MemoryType.DDR:
        staged = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        if core == 0:
            load_tile(x, r=staged, banks=banks)
    residual = staged
    if input_norm_w is not None:
        staged = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        if core == 0:
            # rmsnorm: residual [1,H]/x.dtype, norm weight [H]/input_norm_w.dtype -> staged [1,H]/x.dtype.
            rmsnorm(residual, load_tile(input_norm_w, banks=banks), eps=norm_eps, r=staged)
    axd.pub(staged)
    axd.sub(staged)
    return staged, residual


def _route_decode_token(
    x, w_route, w_scale_route, w_scale2_route, top_k, num_experts, norm_topk_prob, banks=None, router_dtype=ax.bf16
):
    """Project decode router shards and retain FP32 Top-K probabilities."""
    core, cores = ax.program_id(0), ax.num_programs(0)
    experts_per_core = (num_experts + cores - 1) // cores
    es = slice(core * experts_per_core, min((core + 1) * experts_per_core, num_experts))
    # E_c = es.stop - es.start is this core's expert shard.
    logits = ax.dsl.create_tensor((1, num_experts), router_dtype, ax.MemoryType.SHARED_OCM)
    weight = load_tile(w_route[es], banks=banks)
    if w_route.dtype.typename == "BF16":
        # linear: x [1,H]/BF16, weight [E_c,H]/BF16 -> projected [1,E_c]/FP32.
        projected = linear(x, weight, None, "decode_router", ic_tile_size=min(512, x.shape[-1]), output_dtype=ax.fp32)
        # mul: route scales [E_c,1] and global scale [1]/FP32 -> [E_c,1]/FP32.
        scale = ax.dsl.mul(load_tile(w_scale_route[es], banks=banks), load_tile(w_scale2_route, banks=banks))
        # mul: projected [1,E_c]/FP32, scale [1,E_c]/FP32 -> logits [1,E_c]/router_dtype.
        ax.dsl.mul(projected, scale.reshape(1, -1), output_dtype=router_dtype, r=logits[:, es])
    else:
        # matmul: x [1,H]/BF16, weight [E_c,H]/w_route.dtype and runtime scales -> [1,E_c]/router_dtype.
        ax.dsl.matmul(
            x,
            weight,
            w_scale=load_tile(w_scale_route[es], banks=banks),
            w_scale2=load_tile(w_scale2_route, banks=banks),
            transposed=True,
            output_dtype=router_dtype,
            r=logits[:, es],
        )
    axd.pub(logits)
    axd.sub(logits)
    weights = ax.dsl.create_tensor((1, top_k), ax.fp32, ax.MemoryType.SHARED_OCM)
    indices = ax.dsl.create_tensor((1, top_k), ax.int32, ax.MemoryType.SHARED_OCM)
    if core == 0:
        # softmax: logits [1,E]/router_dtype -> probabilities [1,E]/FP32.
        probabilities = ax.dsl.softmax(logits, dim=-1, output_dtype=ax.fp32)
        # topk: probabilities [1,E]/FP32 -> weights [1,K]/FP32, indices [1,K]/INT32.
        ax.dsl.topk(probabilities, k=top_k, dim=-1, r_values=weights, r_indices=indices)
        if norm_topk_prob:
            # sum: weights [1,K]/FP32 -> total [1,1]/FP32.
            total = ax.dsl.sum(weights, dim=-1, keepdim=True)
            # div: weights [1,K]/FP32, total [1,1]/FP32 -> weights [1,K]/FP32.
            ax.dsl.div(weights, total, r=weights)
    return indices, weights


def _decode_shared_expert_output(
    x,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    banks=None,
):
    """Compute the gated shared expert for one-token decode."""
    if shared_expert_gate is None:
        return None
    core_id, core_num = ax.program_id(0), ax.num_programs(0)
    shared_output = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
    _runtime_shared_mlp(
        x,
        w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        shared_output,
        core_id,
        core_num,
        banks=banks,
    )
    if core_id == 0:
        # matmul: x [1,H]/BF16, shared_expert_gate [H,1]/BF16 -> gate [1,1]/BF16.
        gate = ax.dsl.matmul(
            x,
            load_tile(shared_expert_gate, banks=banks),
            output_dtype=ax.bf16,
        )
        # sigmoid: gate [1,1]/BF16 -> gate [1,1]/x.dtype, private to core zero.
        gate = ax.dsl.sigmoid(gate, output_dtype=x.dtype)
        # Down's publication completed above; the caller publishes this gated version.
        # mul: shared_output [1,H]/x.dtype, gate [1,1]/x.dtype -> shared_output [1,H]/x.dtype.
        ax.dsl.mul(shared_output, gate, r=shared_output)
    return shared_output


def moe_experts(
    # Inputs and runtime metadata.
    x,
    *,
    # Weights.
    input_norm_w=None,
    w_route,
    w_scale_route,
    w_scale2_route,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    # Outputs and workspace.
    output_ax,
    # Configuration.
    chunk_size=128,
    norm_eps=1e-06,
    top_k,
    num_experts,
    norm_topk_prob,
    add_residual=False,
    fused_gate_up=True,
    prefill_input_resident=False,
    router_dtype=ax.bf16,
    banks=None,
    valid_tokens=None,
):
    """Run one decode token or complete 256-token FP4 prefill tiles."""
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    x = x.reshape(-1, x.shape[-1])  # [B, T, H] -> [B*T, H], a metadata-only view.
    seq_len = x.shape[0]
    assert seq_len == 1 or (seq_len > 0 and (seq_len % 256 == 0 or seq_len % 4 == 0)), "MoE requires 1 token, multiple of 4 (verify), or multiple of 256"
    assert fused_gate_up, "MoE requires packed fused Gate/Up weights"
    assert w_gate.dtype == ax.nvfp4 and w_down.dtype == ax.nvfp4, "MoE supports NVFP4/MXFP4 expert weights only"
    assert w_scale_gate.dtype in (ax.fp8_e4m3, ax.mxe8m0), "MoE requires E4M3 or E8M0 block scales"
    if seq_len > 1:
        assert fused_gate_up
        return _prefill_moe(
            x,
            shared_expert_gate,
            w_shared_expert_mlp_gate,
            w_scale_shared_expert_mlp_gate,
            w_scale2_shared_expert_mlp_gate,
            w_shared_expert_mlp_up,
            w_scale_shared_expert_mlp_up,
            w_scale2_shared_expert_mlp_up,
            w_shared_expert_mlp_down,
            w_scale_shared_expert_mlp_down,
            w_scale2_shared_expert_mlp_down,
            w_route,
            w_scale_route,
            w_scale2_route,
            w_gate,
            w_scale_gate,
            w_scale2_gate,
            w_down,
            w_scale_down,
            w_scale2_down,
            top_k,
            num_experts,
            norm_topk_prob,
            output_ax,
            chunk_size,
            input_norm_w,
            norm_eps,
            add_residual,
            prefill_input_resident,
            banks=banks,
            router_dtype=router_dtype,
            valid_tokens=valid_tokens,
        )
    normalized, residual = _prepare_decode_input(x, input_norm_w, norm_eps, banks=banks)
    selected_ids, route_weights = _route_decode_token(
        normalized,
        w_route,
        w_scale_route,
        w_scale2_route,
        top_k,
        num_experts,
        norm_topk_prob,
        banks=banks,
        router_dtype=router_dtype,
    )
    shared_output = _decode_shared_expert_output(
        normalized,
        shared_expert_gate,
        w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down,
        banks=banks,
    )
    _decode_routed_experts(
        normalized,
        selected_ids,
        route_weights,
        w_gate,
        w_scale_gate,
        w_scale2_gate,
        w_up,
        w_scale_up,
        w_scale2_up,
        w_down,
        w_scale_down,
        w_scale2_down,
        shared_output,
        residual if add_residual else None,
        output_ax,
        fused_gate_up,
        ax.program_id(0),
        ax.num_programs(0),
        banks=banks,
    )
    return output_ax


@ax.builder(run_mode=RUN_MODE)
def moe_kernel_expert_parallel_v2_scf(
    # Inputs and runtime metadata.
    x,
    *,
    # Weights.
    input_norm_w=None,
    w_route,
    w_scale_route,
    w_scale2_route,
    shared_expert_gate,
    w_shared_expert_mlp_gate,
    w_scale_shared_expert_mlp_gate,
    w_scale2_shared_expert_mlp_gate,
    w_shared_expert_mlp_up,
    w_scale_shared_expert_mlp_up,
    w_scale2_shared_expert_mlp_up,
    w_shared_expert_mlp_down,
    w_scale_shared_expert_mlp_down,
    w_scale2_shared_expert_mlp_down,
    w_gate,
    w_scale_gate,
    w_scale2_gate,
    w_up,
    w_scale_up,
    w_scale2_up,
    w_down,
    w_scale_down,
    w_scale2_down,
    # Outputs and workspace.
    output_ax,
    # Configuration.
    chunk_size=128,
    norm_eps=1e-06,
    top_k,
    num_experts,
    norm_topk_prob,
    add_residual=False,
    fused_gate_up=True,
    prefill_input_resident=False,
    router_dtype=ax.bf16,
    banks=None,
):
    """Launch token-count-dispatched MoE with runtime weights and caller-owned output."""
    moe_experts(
        x,
        input_norm_w=input_norm_w,
        w_route=w_route,
        w_scale_route=w_scale_route,
        w_scale2_route=w_scale2_route,
        shared_expert_gate=shared_expert_gate,
        w_shared_expert_mlp_gate=w_shared_expert_mlp_gate,
        w_scale_shared_expert_mlp_gate=w_scale_shared_expert_mlp_gate,
        w_scale2_shared_expert_mlp_gate=w_scale2_shared_expert_mlp_gate,
        w_shared_expert_mlp_up=w_shared_expert_mlp_up,
        w_scale_shared_expert_mlp_up=w_scale_shared_expert_mlp_up,
        w_scale2_shared_expert_mlp_up=w_scale2_shared_expert_mlp_up,
        w_shared_expert_mlp_down=w_shared_expert_mlp_down,
        w_scale_shared_expert_mlp_down=w_scale_shared_expert_mlp_down,
        w_scale2_shared_expert_mlp_down=w_scale2_shared_expert_mlp_down,
        w_gate=w_gate,
        w_scale_gate=w_scale_gate,
        w_scale2_gate=w_scale2_gate,
        w_up=w_up,
        w_scale_up=w_scale_up,
        w_scale2_up=w_scale2_up,
        w_down=w_down,
        w_scale_down=w_scale_down,
        w_scale2_down=w_scale2_down,
        output_ax=output_ax,
        chunk_size=chunk_size,
        norm_eps=norm_eps,
        top_k=top_k,
        num_experts=num_experts,
        norm_topk_prob=norm_topk_prob,
        add_residual=add_residual,
        fused_gate_up=fused_gate_up,
        prefill_input_resident=prefill_input_resident,
        router_dtype=router_dtype,
        banks=banks,
    )
    return output_ax


def _gather_topk_scale2(scale2, top_k_experts, banks=None):
    """Resolve the per-expert second-level scale for the selected top-k experts."""
    if scale2.shape[0] == 1:
        return load_tile(scale2, banks=banks) if banks and scale2.name in banks else scale2
    return gather_rows(scale2, top_k_experts, dim=0, banks=banks)


def qwen3_moe(x, output=None, **weights):
    """Run pointwise FP4 MoE on arbitrary token batches through the shared kernel.

    Inputs are normalized runtime tensors. Qwen3 keeps its external RMSNorm and
    residual handling. Complete tiles avoid specialization on request tails;
    only valid output rows are copied back, asynchronously on the current stream.
    """
    output = torch.empty_like(x) if output is None else output
    flat = x.reshape(-1, x.shape[-1])
    target = output.reshape_as(flat)
    weights.setdefault("router_dtype", ax.fp32)
    for start in range(0, flat.shape[0], 1024):
        stop = min(start + 1024, flat.shape[0])
        count = stop - start
        rows = 1 if count == 1 else (count + 255) // 256 * 256
        source = flat[start:stop]
        destination = target[start:stop]
        if rows != count:
            source = torch.zeros((rows, flat.shape[-1]), dtype=flat.dtype, device=flat.device)
            source[:count].copy_(flat[start:stop])
            destination = torch.empty_like(source)
        moe_kernel_expert_parallel_v2_scf[GRID, CORE_NUM](source, output_ax=destination, **weights)
        if rows != count:
            target[start:stop].copy_(destination[:count])
    return output
