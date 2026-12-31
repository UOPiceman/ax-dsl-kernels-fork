"""Local expert-parallel Prefill MoE (Native NVFP4) with native ax.dsl.nonzero routing.

Seeds a per-token accumulator with shared Down, then iterates active 128-row local expert
buckets using native TENG ax.dsl.nonzero (requires axnn with full-row nonzero WDMA headroom fix).
"""

from math import gcd

import numpy as np

import axnn.dsl as ax

from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERT_BUCKET, EXPERTS_PER_TOKEN

from .common_nvfp4 import (
    clipped_silu,
    linear,
    publish,
    scale_group_of,
)

# Each core owns five Down tiles in Prefill.
DOWN_OC = 256
SHARED_GATE_UP_IC = 640


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_experts_prefill(
    x_packet,
    id_packet,
    prob_packet,
    shared_gate_up,
    shared_gate_up_scale,
    shared_down,
    shared_down_scale,
    expert_gate_up,
    expert_gate_up_scale,
    expert_down,
    expert_down_scale,
    partial,
    rank,
):
    """Process 2048 gathered rows in 512-row shared-expert batches and active 128-row route buckets."""
    rows, hidden = partial.shape
    local = rows // 4
    lanes = EXPERT_BUCKET
    buckets = rows // lanes
    line_width = gcd(hidden, x_packet.shape[1])
    pieces = hidden // line_width
    peer_lines = x_packet.shape[1] // line_width
    source_rank, local_row = np.divmod(np.arange(rows, dtype=np.int32), local)
    offsets = np.arange(buckets, dtype=np.int32) * lanes
    core = ax.program_id(0)
    shard = slice(core, core + 1)
    cols = slice(core * (hidden // 4), (core + 1) * (hidden // 4))
    experts = expert_gate_up.shape[0]
    inner = slice(core * 576, (core + 1) * 576)
    gate_start = 2 * inner.start
    up_start = gate_start + 576
    gate_blocks = expert_gate_up.shape[1]
    gate_k = expert_gate_up.shape[-1]
    gate_scale_k = expert_gate_up_scale.shape[-1]
    down_blocks = expert_down.shape[1]
    down_k = expert_down.shape[-1]
    down_scale_k = expert_down_scale.shape[-1]
    down_width = cols.stop - cols.start
    down_scale_bytes = down_width * down_scale_k
    down_scale_flat = expert_down_scale.reshape(experts, down_blocks, 4, down_scale_bytes)

    ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)
    ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
    GATE_LIMIT = ax.dsl.full((1,), ax.fp32, fill_value=10)
    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    ONE_I32 = ax.dsl.ones((1,), ax.int32)
    SLOTS_PER_TOKEN = ax.dsl.full((1,), ax.int32, fill_value=EXPERTS_PER_TOKEN)
    PADDING_ROW = ax.dsl.full((1,), ax.int32, fill_value=rows)
    LANE_IDS = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
    FIRST_LINE = ax.dsl.from_numpy(source_rank * peer_lines + local_row * pieces)
    LINE_OFFSETS = ax.dsl.from_numpy(np.arange(pieces, dtype=np.int32))
    ONE_TAG = ax.dsl.ones((1,), ax.uint8)
    BUCKET_OFFSETS = ax.dsl.from_numpy(offsets.reshape(1, buckets))
    EXPERT_IDS = ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets))
    BUCKET_STARTS = ax.dsl.from_numpy(np.tile(offsets, experts))
    if core == 0:
        EXPERT_OFFSET = ax.dsl.full((1,), ax.int32, fill_value=1 - rank * experts)
        ROW_STRIDE = ax.dsl.full((1,), ax.int32, fill_value=rows)
        TOKEN_IDS = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32).reshape(-1, 1))
        ZERO_TAG = ax.dsl.zeros((1,), ax.uint8)
        SLOT_TAGS = [ax.dsl.full((rows,), ax.uint8, fill_value=slot + 1) for slot in range(EXPERTS_PER_TOKEN)]

    # Each core holds its 128 main Gate/Up pairs in private OCM and shares the 16-pair tails.
    shared_scale_cols = hidden // scale_group_of(shared_gate_up_scale)
    main_weight = ax.dsl.create_tensor((256, hidden), shared_gate_up.dtype)
    main_scale = ax.dsl.create_tensor((256, shared_scale_cols), shared_gate_up_scale.dtype)
    tail_weight = ax.dsl.create_tensor((2, 4, 16, hidden), shared_gate_up.dtype, ax.MemoryType.SHARED_OCM)
    tail_scale = ax.dsl.create_tensor(
        (2, 4, 16, shared_scale_cols), shared_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM
    )
    shared_k = shared_gate_up.shape[-1]
    shared_scale_k = shared_gate_up_scale.shape[-1]
    for block in range(shared_gate_up.shape[1]):
        b = slice(block, block + 1)
        k = slice(block * shared_k, (block + 1) * shared_k)
        # MXFP4[128,K] main Gate block.
        ax.dsl.load(shared_gate_up[shard, b, :128].reshape(128, shared_k), r=main_weight[:128, k])
        # MXFP4[128,K] main Up block.
        ax.dsl.load(shared_gate_up[shard, b, 144:272].reshape(128, shared_k), r=main_weight[128:, k])
    for block in range(shared_gate_up_scale.shape[1]):
        b = slice(block, block + 1)
        k = slice(block * shared_scale_k, (block + 1) * shared_scale_k)
        # E8M0[128,K/32] main Gate scale block.
        ax.dsl.load(shared_gate_up_scale[shard, b, :128].reshape(128, shared_scale_k), r=main_scale[:128, k])
        # E8M0[128,K/32] main Up scale block.
        ax.dsl.load(shared_gate_up_scale[shard, b, 144:272].reshape(128, shared_scale_k), r=main_scale[128:, k])

    for block in range(shared_gate_up.shape[1]):
        b = slice(block, block + 1)
        k = slice(block * shared_k, (block + 1) * shared_k)
        # MXFP4[1,1,16,K] tail Gate block.
        ax.dsl.load(shared_gate_up[shard, b, 128:144].reshape(1, 1, 16, shared_k), r=tail_weight[:1, shard, :, k])
        # MXFP4[1,1,16,K] tail Up block.
        ax.dsl.load(shared_gate_up[shard, b, 272:].reshape(1, 1, 16, shared_k), r=tail_weight[1:, shard, :, k])
    publish(tail_weight)
    for block in range(shared_gate_up_scale.shape[1]):
        b = slice(block, block + 1)
        k = slice(block * shared_scale_k, (block + 1) * shared_scale_k)
        # E8M0[1,1,16,K/32] tail Gate scale block.
        ax.dsl.load(
            shared_gate_up_scale[shard, b, 128:144].reshape(1, 1, 16, shared_scale_k), r=tail_scale[:1, shard, :, k]
        )
        # E8M0[1,1,16,K/32] tail Up scale block.
        ax.dsl.load(
            shared_gate_up_scale[shard, b, 272:].reshape(1, 1, 16, shared_scale_k), r=tail_scale[1:, shard, :, k]
        )
    publish(tail_scale)
    tail_weight = tail_weight.reshape(128, hidden)
    tail_scale = tail_scale.reshape(128, shared_scale_cols)

    # MXFP4[D/4,576] shared Down weight shard.
    shared_down_weight = ax.dsl.load(shared_down[cols])
    # E8M0[D/4,18] shared Down scale shard.
    shared_down_scales = ax.dsl.load(shared_down_scale[cols])

    acc = ax.dsl.create_tensor((rows + 1, hidden // 4), ax.bf16, name="token_acc")
    # BF16[1,D/4] zeroed sink row for padded routed lanes.
    ax.dsl.expand(ZERO_BF16, shape=acc[rows:].shape, r=acc[rows:])

    pair_count = local
    num_pairs = rows // pair_count
    pair_rows = slice(core * (pair_count // 4), (core + 1) * (pair_count // 4))
    tail_rows_len = pair_rows.stop - pair_rows.start
    pair_input = ax.dsl.create_tensor((pair_count, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    pair_middle = ax.dsl.create_tensor((pair_count, 576), ax.bf16, ax.MemoryType.SHARED_OCM)
    main_out = ax.dsl.create_tensor((pair_count, 256), ax.bf16)
    tail_out = ax.dsl.create_tensor((tail_rows_len, 128), ax.bf16)
    sw_gate = ax.dsl.create_tensor((tail_rows_len, 128), ax.fp32)
    sw_up = ax.dsl.create_tensor((tail_rows_len, 128), ax.bf16)
    tail_up_buf = sw_up[:, :64]
    # BF16[512,256] zeroed shared Main accumulator.
    ax.dsl.expand(ZERO_BF16, shape=main_out.shape, r=main_out)
    # BF16[128,128] zeroed shared Tail accumulator.
    ax.dsl.expand(ZERO_BF16, shape=tail_out.shape, r=tail_out)
    # FP32[128,128] pinned SwiGLU Gate workspace reused across all shared tiles.
    ax.dsl.expand(ZERO_FP32, shape=sw_gate.shape, r=sw_gate)
    # BF16[128,128] pinned SwiGLU Up workspace reused across all shared tiles.
    ax.dsl.expand(ZERO_BF16, shape=sw_up.shape, r=sw_up)
    down_panels = list(range(0, hidden // 4, DOWN_OC))
    paired_down_panels = len(down_panels) - (len(down_panels) % 2)
    main_columns = slice(core * 144, core * 144 + 128)

    # BF16[128,D] initial shared-expert input slice for peer 0.
    ax.dsl.load(x_packet[0:1, : local * hidden].reshape(local, hidden)[pair_rows], r=pair_input[pair_rows])
    publish(pair_input)
    for peer in range(num_pairs):
        pair_first = peer * pair_count
        pair_slice = slice(pair_first, pair_first + pair_count)

        linear(
            pair_input,
            main_weight,
            main_scale,
            k_tile=SHARED_GATE_UP_IC,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=main_out,
        )

        for row0 in range(0, pair_count, tail_rows_len):
            tile = slice(row0, row0 + tail_rows_len)
            clipped_silu(main_out[tile, :128], GATE_LIMIT, r=sw_gate)
            # BF16[128,128] clamped Main Up activations.
            ax.dsl.clip(main_out[tile, 128:], min=-10, max=10, r=sw_up)
            # BF16[128,128] Main SwiGLU intermediate written to SHARED_OCM.
            ax.dsl.mul(sw_gate, sw_up, output_dtype=ax.bf16, r=pair_middle[tile, main_columns])

        linear(
            pair_input[pair_rows],
            tail_weight,
            tail_scale,
            k_tile=SHARED_GATE_UP_IC,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=tail_out,
        )
        if peer + 1 < num_pairs:
            next_peer = x_packet[peer + 1 : peer + 2, : local * hidden].reshape(local, hidden)
            # BF16[128,D] next peer's shared-expert input slice overlapped with Tail SwiGLU and Down.
            ax.dsl.load(next_peer[pair_rows], r=pair_input[pair_rows])

        tail_act = clipped_silu(tail_out[:, :64], GATE_LIMIT)
        # BF16[128,64] clamped Tail Up activations.
        ax.dsl.clip(tail_out[:, 64:], min=-10, max=10, r=tail_up_buf)
        for part in range(4):
            part_cols = slice(part * 16, (part + 1) * 16)
            columns = slice(part * 144 + 128, (part + 1) * 144)
            # BF16[128,16] Tail SwiGLU slice written to SHARED_OCM.
            ax.dsl.mul(
                tail_act[:, part_cols],
                tail_up_buf[:, part_cols],
                output_dtype=ax.bf16,
                r=pair_middle[pair_rows, columns],
            )
        publish(pair_middle)
        if peer + 1 < num_pairs:
            # BF16[512,256] cleared Main accumulator for the next peer batch.
            ax.dsl.expand(ZERO_BF16, shape=main_out.shape, r=main_out)
            # BF16[128,128] cleared Tail accumulator for the next peer batch.
            ax.dsl.expand(ZERO_BF16, shape=tail_out.shape, r=tail_out)

        if len(down_panels) % 2 == 1:
            start = down_panels[-1]
            oc = slice(start, min(start + DOWN_OC, hidden // 4))
            linear(
                pair_middle,
                shared_down_weight[oc],
                shared_down_scales[oc],
                m_tile=tail_rows_len,
                output_dtype=ax.bf16,
                r=acc[pair_slice, oc],
            )
        for start in down_panels[:paired_down_panels]:
            oc = slice(start, min(start + DOWN_OC, hidden // 4))
            linear(
                pair_middle,
                shared_down_weight[oc],
                shared_down_scales[oc],
                output_dtype=ax.bf16,
                r=acc[pair_slice, oc],
            )
        if peer + 1 < num_pairs:
            publish(pair_input)

    # Load routing metadata after the shared-expert workspace releases SHARED_OCM.
    ids = ax.dsl.create_tensor((rows, EXPERTS_PER_TOKEN), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor((rows * EXPERTS_PER_TOKEN,), ax.fp32, ax.MemoryType.SHARED_OCM).reshape(
        rows, EXPERTS_PER_TOKEN
    )
    region = slice(core * local, (core + 1) * local)
    id_start = local * hidden // 2
    routes = local * EXPERTS_PER_TOKEN
    prob_start = id_start + routes
    # I32[512,6] route IDs for one peer.
    ax.dsl.load(id_packet[shard, id_start:prob_start].reshape(local, EXPERTS_PER_TOKEN), r=ids[region])
    # FP32[512,6] route probabilities for one peer.
    ax.dsl.load(
        prob_packet[shard, prob_start : prob_start + routes].reshape(local, EXPERTS_PER_TOKEN),
        r=probs[region],
    )
    publish(ids, probs)

    flat = ax.dsl.create_tensor(((experts + 2) * rows,), ax.uint8, ax.MemoryType.SHARED_OCM)
    if core == 0:
        # I32[T,6] global expert IDs shifted by the leading guard row.
        local_ids = ax.dsl.add(ids, EXPERT_OFFSET)
        # I32[T,6] local expert indices with remote routes clamped to guard rows 0 and E+1.
        local_ids = ax.dsl.clip(local_ids, min=0, max=experts + 1)
        # I32[T,6] row offsets in the flattened slot map.
        row_offsets = ax.dsl.mul(local_ids, ROW_STRIDE)
        # I32[T,6] flattened expert-major scatter offsets.
        route_offsets = ax.dsl.add(row_offsets, TOKEN_IDS)
        # U8[(E+2)*T] cleared expert-major slot map.
        ax.dsl.expand(ZERO_TAG, shape=flat.shape, r=flat)
        for slot, tags in enumerate(SLOT_TAGS):
            # U8[(E+2)*T] one-based route slot tags scattered in expert-major order.
            ax.dsl.scatter(tags, route_offsets[:, slot : slot + 1].reshape(rows), dim=0, r=flat)
    publish(flat)
    slot_map = flat.reshape(experts + 2, rows)[1 : experts + 1]
    # U8[E,T] binary token presence per local expert.
    active_tags = ax.dsl.minimum(slot_map, ONE_TAG)
    # I32[E] active token count per local expert.
    activity = ax.dsl.sum(active_tags, dim=1, output_dtype=ax.int32)
    # I32[E,B] remaining tokens at each 128-row bucket boundary.
    remaining = ax.dsl.sub(activity.reshape(experts, 1), BUCKET_OFFSETS)
    # I32[E,B] positive bucket occupancy.
    occupied = ax.dsl.maximum(remaining, ZERO_I32)
    # I32[E*B] active (expert,bucket) descriptors and U32[1] active bucket count.
    jobs, active_count = ax.dsl.nonzero(occupied.reshape(-1))

    bucket_rows = slice(core * (lanes // 4), (core + 1) * (lanes // 4))

    def step_bucket(next_index, out, *state):
        if len(state) == 6:
            inputs, expert, probability, targets, pair_weight, pair_scale = state
            routed_middle = ax.dsl.create_tensor((lanes, 2304), ax.bf16, ax.MemoryType.SHARED_OCM)
            gate_scales_sh = ax.dsl.create_tensor(
                (4, gate_blocks, 512, gate_scale_k), expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM
            )
            up_scales_sh = ax.dsl.create_tensor(
                (4, gate_blocks, 512, gate_scale_k), expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM
            )
            weighted_gate_sh = ax.dsl.create_tensor((4, lanes, 256), ax.fp32, ax.MemoryType.SHARED_OCM)

            pair = ax.dsl.create_tensor((64, 256), ax.bf16)
            # BF16[64,256] cleared shared tail accumulator.
            ax.dsl.expand(ZERO_BF16, shape=pair.shape, r=pair)

            first_core = (core // 2) * 2
            peers = slice(first_core, first_core + 2)
            first_row = (core % 2) * 64
            tail_rows = slice(first_row, first_row + 64)

            for block in range(gate_blocks):
                b = slice(block, block + 1)
                k = slice(block * gate_k, (block + 1) * gate_k)
                linear(
                    inputs[tail_rows, k],
                    pair_weight[:, b, peers].reshape(256, gate_k),
                    pair_scale[:, b, peers].reshape(256, gate_scale_k),
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=pair,
                )
            for partner in range(2):
                begin = 128 * partner
                dst = 576 * (first_core + partner) + 512
                tail_g = clipped_silu(pair[:, begin : begin + 64], GATE_LIMIT)
                # BF16[64,64] clamped routed tail Up activations.
                tail_u = ax.dsl.clip(pair[:, begin + 64 : begin + 128], min=-10, max=10)
                # FP32[64,64] unweighted routed tail SwiGLU activations.
                tail_mid = ax.dsl.mul(tail_g, tail_u, output_dtype=ax.fp32)
                # BF16[64,64] route-weighted tail activations in SHARED_OCM.
                ax.dsl.mul(
                    tail_mid,
                    probability[tail_rows],
                    output_dtype=ax.bf16,
                    r=routed_middle[tail_rows, dst : dst + 64],
                )

            gate_main = slice(gate_start, gate_start + 512)
            up_main = slice(up_start, up_start + 512)
            # E8M0[1,5,512,32] main Gate scales for the current expert.
            ax.dsl.dynamic_ld(
                expert_gate_up_scale[:, :, gate_main],
                expert,
                dim=(0,),
                r=gate_scales_sh[shard].reshape(1, gate_blocks, 512, gate_scale_k),
            )
            # E8M0[1,5,512,32] main Up scales for the current expert.
            ax.dsl.dynamic_ld(
                expert_gate_up_scale[:, :, up_main],
                expert,
                dim=(0,),
                r=up_scales_sh[shard].reshape(1, gate_blocks, 512, gate_scale_k),
            )
            gate_scales = gate_scales_sh[shard].reshape(gate_blocks, 512, gate_scale_k)
            up_scales = up_scales_sh[shard].reshape(gate_blocks, 512, gate_scale_k)
            weighted_gate = weighted_gate_sh[shard].reshape(lanes, 256)

            for start in (0, 256):
                local_oc = slice(start, start + 256)
                gate = ax.dsl.create_tensor((lanes, 256), ax.bf16)
                # BF16[128,256] cleared main Gate panel accumulator.
                ax.dsl.expand(ZERO_BF16, shape=gate.shape, r=gate)
                oc = slice(gate_start + start, gate_start + start + 256)
                for block in range(gate_blocks):
                    b = slice(block, block + 1)
                    k = slice(block * gate_k, (block + 1) * gate_k)
                    # MXFP4[256,1024] main Gate weight block.
                    gate_weight = ax.dsl.dynamic_ld(
                        expert_gate_up[:, b, oc], expert, dim=(0,), output_shape=(1, 1, 256, gate_k)
                    ).reshape(256, gate_k)
                    linear(
                        inputs[:, k],
                        gate_weight,
                        gate_scales[b, local_oc].reshape(256, gate_scale_k),
                        output_dtype=ax.bf16,
                        output_add_assign=True,
                        r=gate,
                    )
                gate_act = clipped_silu(gate, GATE_LIMIT)
                # FP32[128,256] route-weighted Gate activations saved in SHARED_OCM.
                ax.dsl.mul(gate_act, probability, output_dtype=ax.fp32, r=weighted_gate)

                up = ax.dsl.create_tensor((lanes, 256), ax.bf16)
                # BF16[128,256] cleared main Up panel accumulator.
                ax.dsl.expand(ZERO_BF16, shape=up.shape, r=up)
                oc = slice(up_start + start, up_start + start + 256)
                for block in range(gate_blocks):
                    b = slice(block, block + 1)
                    k = slice(block * gate_k, (block + 1) * gate_k)
                    # MXFP4[256,1024] main Up weight block.
                    up_weight = ax.dsl.dynamic_ld(
                        expert_gate_up[:, b, oc], expert, dim=(0,), output_shape=(1, 1, 256, gate_k)
                    ).reshape(256, gate_k)
                    linear(
                        inputs[:, k],
                        up_weight,
                        up_scales[b, local_oc].reshape(256, gate_scale_k),
                        output_dtype=ax.bf16,
                        output_add_assign=True,
                        r=up,
                    )
                # BF16[128,256] clamped main Up activations.
                up_clipped = ax.dsl.clip(up, min=-10, max=10)
                first = inner.start + start
                # BF16[128,256] routed SwiGLU panel written to SHARED_OCM.
                ax.dsl.mul(
                    weighted_gate,
                    up_clipped,
                    output_dtype=ax.bf16,
                    r=routed_middle[:, first : first + 256],
                )

            # E8M0[1,4,1,23040] flattened Down scales loaded in LOCAL_OCM before Down.
            down_scales = ax.dsl.dynamic_ld(
                down_scale_flat[:, :, shard],
                expert,
                dim=(0,),
                output_shape=(1, down_blocks, 1, down_scale_bytes),
            ).reshape(down_blocks, down_width, down_scale_k)
            panel0 = ax.dsl.create_tensor((lanes, DOWN_OC), ax.bf16)
            # BF16[128,256] pre-zeroed first Down panel accumulator overlapped with routed_middle publish.
            ax.dsl.expand(ZERO_BF16, shape=panel0.shape, r=panel0)
            publish(routed_middle, inputs, gate_scales_sh, up_scales_sh, weighted_gate_sh)

            for idx, start in enumerate(range(cols.start, cols.stop, DOWN_OC)):
                col = slice(start, start + DOWN_OC)
                local_col = slice(start - cols.start, start - cols.start + DOWN_OC)
                if idx == 0:
                    panel = panel0
                else:
                    panel = ax.dsl.create_tensor((lanes, DOWN_OC), ax.bf16)
                    # BF16[128,256] zeroed Down panel accumulator in LOCAL_OCM.
                    ax.dsl.expand(ZERO_BF16, shape=panel.shape, r=panel)
                for block in range(down_blocks):
                    b = slice(block, block + 1)
                    k = slice(block * down_k, (block + 1) * down_k)
                    # MXFP4[256,576] Down weight block.
                    down_weight = ax.dsl.dynamic_ld(
                        expert_down[:, b, col], expert, dim=(0,), output_shape=(1, 1, DOWN_OC, down_k)
                    ).reshape(DOWN_OC, down_k)
                    linear(
                        routed_middle[:, k],
                        down_weight,
                        down_scales[b, local_col].reshape(DOWN_OC, down_scale_k),
                        output_dtype=ax.bf16,
                        output_add_assign=True,
                        r=panel,
                    )
                # BF16[T+1,256] token accumulator updated with routed Down outputs.
                ax.dsl.index_add(panel, targets, dim=0, r=out[:, local_col])
            if next_index is None:
                return out
        else:
            inputs, pair_weight, pair_scale = state

        # I32[1] flattened active (expert,bucket) descriptor.
        code = ax.dsl.index_select(jobs, next_index, dim=0)
        # I32[1] local expert ID for this bucket.
        expert = ax.dsl.index_select(EXPERT_IDS, code, dim=0)
        # I32[1] starting offset in the expert's token list.
        offset = ax.dsl.index_select(BUCKET_STARTS, code, dim=0)
        # I32[128] lane offsets in the expert's token list.
        places = ax.dsl.add(offset, LANE_IDS)
        # U8[T] route slot tags for the selected expert.
        slot_tags = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
        # I32[T] matched token IDs and U32[1] live token count (full-row silicon-safe native nonzero).
        token_ids, count = ax.dsl.nonzero(slot_tags)
        # I32[1] index of the last live token.
        last_live = ax.dsl.sub(count, ONE_I32, output_dtype=ax.int32)
        # I32[128] signed distance past the last live token.
        distance = ax.dsl.sub(places, last_live)
        # I32[128] binary padding indicator for inactive lanes.
        padded = ax.dsl.clip(distance, min=0, max=1)
        # I32[128] safe positions clamped to the live token range.
        live_places = ax.dsl.minimum(places, last_live)
        # I32[128] gathered token indices for this bucket.
        tokens = ax.dsl.index_select(token_ids, live_places, dim=0)
        # U8[128] one-based route slot tags for the gathered tokens.
        tags = ax.dsl.index_select(slot_tags, tokens, dim=0)
        # I32[128] zero-based route slot indices.
        slot = ax.dsl.sub(tags, ONE_I32, output_dtype=ax.int32)
        # I32[128] base probability offsets per token.
        prob_base = ax.dsl.mul(tokens, SLOTS_PER_TOKEN)
        # I32[128] flattened probability table indices.
        prob_idx = ax.dsl.add(prob_base, slot)
        # FP32[128,1] per-lane route probabilities.
        probability = ax.dsl.index_select(probs.reshape(-1), prob_idx, dim=0).reshape(lanes, 1)
        # I32[128] row displacement from each token to the padding sink row.
        sink_offset = ax.dsl.sub(PADDING_ROW, tokens)
        # I32[128] masked sink displacement applied only to padded lanes.
        sink_offset = ax.dsl.mul(sink_offset, padded)
        # I32[128] destination token rows with padded lanes redirected to the sink row.
        targets = ax.dsl.add(tokens, sink_offset)

        # I32[32] first packet line for each token loaded by this core.
        base = ax.dsl.index_select(FIRST_LINE, tokens[bucket_rows], dim=0)
        # I32[32,pieces] packet lines covering each hidden vector.
        lines = ax.dsl.add(base.reshape(-1, 1), LINE_OFFSETS)
        dest = inputs[bucket_rows].reshape(bucket_rows.stop - bucket_rows.start, pieces, line_width)
        # BF16[32,pieces,line_width] gathered token activations in SHARED_OCM.
        ax.dsl.index_select(x_packet.reshape(-1, line_width), lines, dim=0, r=dest)
        publish(inputs)

        gate_tail = slice(gate_start + 512, gate_start + 576)
        up_tail = slice(up_start + 512, up_start + 576)
        # MXFP4[1,5,64,1024] tail Gate weights for this core's shard.
        ax.dsl.dynamic_ld(
            expert_gate_up[:, :, gate_tail],
            expert,
            dim=(0,),
            r=pair_weight[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_k),
        )
        # MXFP4[1,5,64,1024] tail Up weights for this core's shard.
        ax.dsl.dynamic_ld(
            expert_gate_up[:, :, up_tail],
            expert,
            dim=(0,),
            r=pair_weight[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_k),
        )
        # E8M0[1,5,64,32] tail Gate scales for this core's shard.
        ax.dsl.dynamic_ld(
            expert_gate_up_scale[:, :, gate_tail],
            expert,
            dim=(0,),
            r=pair_scale[:, :, shard, :64].reshape(1, gate_blocks, 64, gate_scale_k),
        )
        # E8M0[1,5,64,32] tail Up scales for this core's shard.
        ax.dsl.dynamic_ld(
            expert_gate_up_scale[:, :, up_tail],
            expert,
            dim=(0,),
            r=pair_scale[:, :, shard, 64:].reshape(1, gate_blocks, 64, gate_scale_k),
        )
        publish(pair_weight, pair_scale)
        return out, inputs, expert, probability, targets, pair_weight, pair_scale

    def run_buckets(n, out):
        inputs = ax.dsl.create_tensor((lanes, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
        pair_weight = ax.dsl.create_tensor(
            (1, gate_blocks, 4, 128, gate_k), expert_gate_up.dtype, ax.MemoryType.SHARED_OCM
        )
        pair_scale = ax.dsl.create_tensor(
            (1, gate_blocks, 4, 128, gate_scale_k), expert_gate_up_scale.dtype, ax.MemoryType.SHARED_OCM
        )
        out, *first = step_bucket(ZERO_I32, out, inputs, pair_weight, pair_scale)
        index = ax.dsl.create_tensor((1,), ax.int32)
        # BF16[T+1,D/4] accumulator and prefetched state for the final active bucket.
        out, *last = ax.dsl.range(index, ONE_I32, n.view(ax.int32), ONE_I32, step_bucket, out, *first)
        step_bucket(None, out, *last)

    # BF16[T+1,D/4] token accumulator updated when active_count > 0.
    ax.dsl.if_op(active_count, acc, run_buckets, None, active_count, acc)
    # BF16[T,D/4] rank-major output shard excluding the padding sink row.
    ax.dsl.store(acc[:rows], r=partial[:, cols])
    return partial
