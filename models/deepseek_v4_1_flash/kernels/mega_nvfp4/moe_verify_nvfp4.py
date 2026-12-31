"""Local expert-parallel Verify MoE and FFN prepare kernels (Native NVFP4).

Uses native TENG ax.dsl.nonzero for active-expert and compacted-token routing (requires
axnn with full-row nonzero WDMA headroom fix).
"""

import numpy as np

import axnn.dsl as ax

from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from .common_nvfp4 import (
    clipped_silu,
    fold_streams,
    linear,
    load_mhc_scale_shard,
    mhc_from_partials,
    mix_streams,
    normalize_sum,
    publish,
    rmsnorm,
    sqrt_softplus,
)


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_experts_verify(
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
    """Process 4*n gathered verify rows (B=1..16, V4/V8) across active local experts."""
    rows, hidden = partial.shape
    n = rows // 4
    lanes = (rows + 7) // 8 * 8
    core = ax.program_id(0)
    cols = slice(core * (hidden // 4), (core + 1) * (hidden // 4))
    shared_inner = shared_down.shape[1] // 4
    experts, _, gate_up_width, _ = expert_gate_up.shape
    intermediate = gate_up_width // 2
    width = intermediate // 4
    inner = slice(core * width, (core + 1) * width)
    gate_columns = slice(2 * inner.start, 2 * inner.stop)
    gate_blocks = expert_gate_up.shape[1]
    gate_k = expert_gate_up.shape[-1]
    gate_scale_k = expert_gate_up_scale.shape[-1]
    down_blocks = expert_down.shape[1]
    down_k = expert_down.shape[-1]
    down_scale_k = expert_down_scale.shape[-1]
    down_width = cols.stop - cols.start
    down_scale_bytes = down_width * down_scale_k
    down_scale_flat = expert_down_scale.reshape(experts, down_blocks, 4, down_scale_bytes)

    GATE_LIMIT = ax.dsl.full((1,), ax.fp32, fill_value=10)
    ZERO_I32 = ax.dsl.zeros((1,), ax.int32)
    ONE_I32 = ax.dsl.ones((1,), ax.int32)
    EXPERT_OFFSET = ax.dsl.full((1,), ax.int32, fill_value=1 - rank * experts)
    ROW_STRIDE = ax.dsl.full((1,), ax.int32, fill_value=lanes)
    TOKEN_IDS = ax.dsl.from_numpy(np.repeat(np.arange(rows, dtype=np.int32), EXPERTS_PER_TOKEN))
    TOKEN_PROB_BASE = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32) * EXPERTS_PER_TOKEN)
    ZERO_TAG = ax.dsl.zeros((1,), ax.uint8)
    ONE_TAG = ax.dsl.ones((1,), ax.uint8)
    SLOT_TAGS = ax.dsl.from_numpy(np.tile(np.arange(1, EXPERTS_PER_TOKEN + 1, dtype=np.uint8), rows))
    use_compact = rows >= 64
    compact_cap = 32
    if use_compact:
        COMPACT_LANES = ax.dsl.from_numpy(np.arange(compact_cap, dtype=np.int32))
        COMPACT_LIMIT = ax.dsl.full((1,), ax.int32, fill_value=compact_cap)
        PADDING_ROW = ax.dsl.full((1,), ax.int32, fill_value=rows)
        SLOTS_PER_TOKEN = ax.dsl.full((1,), ax.int32, fill_value=EXPERTS_PER_TOKEN)
        ZERO_BF16 = ax.dsl.zeros((1,), ax.bf16)

    route_meta = ax.dsl.create_tensor((2 * rows * EXPERTS_PER_TOKEN,), ax.int32, ax.MemoryType.SHARED_OCM).reshape(
        2, 4, n * EXPERTS_PER_TOKEN
    )
    ids = route_meta[:1].reshape(rows * EXPERTS_PER_TOKEN)
    probs = route_meta[1:].view(ax.fp32).reshape(rows * EXPERTS_PER_TOKEN)
    packet_row = slice(core, core + 1)
    x = ax.dsl.create_tensor((rows * hidden,), ax.bf16, ax.MemoryType.SHARED_OCM).reshape(rows, hidden)
    x_elems = n * hidden
    id_start = x_elems // 2
    id_elems = n * EXPERTS_PER_TOKEN
    prob_stop = id_start + 2 * id_elems
    # BF16[1,n*D] normalized MoE input for one peer.
    ax.dsl.load(x_packet[packet_row, :x_elems], r=x.reshape(4, x_elems)[packet_row])
    # I32[2,1,n*6] selected expert IDs and route probabilities loaded in one contiguous DDR burst.
    ax.dsl.load(id_packet[packet_row, id_start:prob_stop].reshape(2, 1, id_elems), r=route_meta[:, packet_row, :])

    shared_k = shared_gate_up.shape[-1]
    shared_blocks = shared_gate_up.shape[1]
    shared_scale_k = shared_gate_up_scale.shape[-1]
    # E8M0[5,2*shared_inner,Kt/32] all shared Gate/Up scale blocks loaded in one contiguous DMA.
    shared_scales = ax.dsl.load(shared_gate_up_scale[packet_row]).reshape(
        shared_blocks, 2 * shared_inner, shared_scale_k
    )
    # MXFP4[2*shared_inner,Kt] initial shared Gate/Up weight block.
    shared_w0 = ax.dsl.load(shared_gate_up[packet_row, :1]).reshape(2 * shared_inner, shared_k)
    publish(x, route_meta)

    flat = ax.dsl.create_tensor(((experts + 2) * lanes,), ax.uint8)
    # I32[T*6] global expert IDs shifted by the leading guard row.
    local_ids = ax.dsl.add(ids, EXPERT_OFFSET)
    # I32[T*6] expert indices clamped so remote routes land in guard rows 0 and E+1.
    local_ids = ax.dsl.clip(local_ids, min=0, max=experts + 1)
    # I32[T*6] expert row base offsets in the flattened slot map.
    row_offsets = ax.dsl.mul(local_ids, ROW_STRIDE)
    # I32[T*6] flattened (expert,token) scatter offsets.
    dest = ax.dsl.add(row_offsets, TOKEN_IDS)
    # U8[(E+2)*8] zero-initialized slot map with two guard rows.
    ax.dsl.expand(ZERO_TAG, shape=flat.shape, r=flat)
    # U8[(E+2)*8] scattered one-based route slot tags.
    ax.dsl.scatter(SLOT_TAGS, dest, dim=0, r=flat)
    slot_map = flat.reshape(experts + 2, lanes)[1 : experts + 1]
    # I32[E] per-expert activity sums across token lanes.
    activity = ax.dsl.sum(slot_map, dim=1, output_dtype=ax.int32)
    # I32[E] active local expert IDs and U32[1] active expert count (full-row silicon-safe native nonzero).
    expert_ids, active_count = ax.dsl.nonzero(activity)
    if use_compact:
        # U8[E,L] binary routed-token flags per expert.
        active_map = ax.dsl.minimum(slot_map, ONE_TAG)
        # I32[E] exact routed token count per local expert.
        expert_tok_counts = ax.dsl.sum(active_map, dim=1, output_dtype=ax.int32)
        # I32[1] peak routed token count across all local experts.
        max_expert_toks = ax.dsl.max(expert_tok_counts, dim=0, keepdim=True)
        # I32[1] non-zero flag selecting exact dense path when any expert exceeds compact_cap tokens.
        need_dense = ax.dsl.clip(ax.dsl.sub(max_expert_toks, COMPACT_LIMIT), min=0, max=1)
        acc = ax.dsl.create_tensor((rows + 1, down_width), ax.bf16, name="token_acc")
        # BF16[1,D/4] zeroed guard sink row for compacted scatter padding lanes.
        ax.dsl.expand(ZERO_BF16, shape=(1, down_width), r=acc[rows : rows + 1])
    else:
        acc = ax.dsl.create_tensor((rows, down_width), ax.bf16, name="token_acc")

    gate_up = ax.dsl.create_tensor((rows, 2 * shared_inner), ax.bf16)
    linear(
        x[:, :shared_k],
        shared_w0,
        shared_scales[:1].reshape(2 * shared_inner, shared_scale_k),
        output_dtype=ax.bf16,
        r=gate_up,
    )
    if shared_blocks > 1:
        # MXFP4[B-1,2*shared_inner,Kt] remaining shared Gate/Up weight blocks loaded contiguously.
        shared_w_rest = ax.dsl.load(shared_gate_up[packet_row, 1:]).reshape(
            shared_blocks - 1, 2 * shared_inner, shared_k
        )
        for block in range(1, shared_blocks):
            linear(
                x[:, block * shared_k : (block + 1) * shared_k],
                shared_w_rest[block - 1 : block].reshape(2 * shared_inner, shared_k),
                shared_scales[block : block + 1].reshape(2 * shared_inner, shared_scale_k),
                output_dtype=ax.bf16,
                output_add_assign=True,
                r=gate_up,
            )

    down_split = (down_width // 2) // 64 * 64 or min(2 * DOWN_OC, down_width)
    down_prefix = slice(cols.start, cols.start + down_split)
    down_suffix = slice(cols.start + down_split, cols.stop)
    # E8M0[D/4,4*shared_inner/32] shared Down scale shard.
    shared_down_scales = ax.dsl.load(shared_down_scale[cols])
    # MXFP4[OC0,4*shared_inner] leading shared Down weight panel.
    shared_down_w0 = ax.dsl.load(shared_down[down_prefix])

    middle = ax.dsl.create_tensor((rows, 4 * shared_inner), ax.bf16, ax.MemoryType.SHARED_OCM)
    shared_gate = clipped_silu(gate_up[:, :shared_inner], GATE_LIMIT)
    # BF16[T,shared_inner] clamped shared Up activations.
    shared_up = ax.dsl.clip(gate_up[:, shared_inner:], min=-10, max=10)
    # BF16[T,shared_inner] shared SwiGLU shard written to SHARED_OCM.
    ax.dsl.mul(
        shared_gate,
        shared_up,
        output_dtype=ax.bf16,
        r=middle[:, core * shared_inner : (core + 1) * shared_inner],
    )
    publish(middle)
    linear(
        middle,
        shared_down_w0,
        shared_down_scales[:down_split],
        output_dtype=ax.bf16,
        r=acc[:rows, :down_split],
    )
    if down_split < down_width:
        # NVFP4[OC1,4*shared_inner] trailing shared Down weight panel overlapped with leading Down compute.
        shared_down_w1 = ax.dsl.load(shared_down[down_suffix])
        linear(
            middle,
            shared_down_w1,
            shared_down_scales[down_split:],
            output_dtype=ax.bf16,
            r=acc[:rows, down_split:],
        )

    down_panels = (down_prefix, down_suffix) if down_split < down_width else (cols,)

    def consume_expert(index, out, current_id, prefetched_gate, prefetched_scales, *, has_next):
        """Apply one T-row routed SwiGLU directly from SHARED_OCM and prefetch the successor in place."""
        # U8[T] one-based route slot tags (0 if unrouted) for this expert.
        slot_tags = ax.dsl.index_select(slot_map, current_id, dim=0)[:, :rows].reshape(rows)
        # U8[T] binary indicator (1 if token routed to this expert, 0 otherwise).
        active_tag = ax.dsl.minimum(slot_tags, ONE_TAG)
        # I32[T] clamped zero-based slot offsets in 0..5.
        slot_zero = ax.dsl.sub(slot_tags, active_tag, output_dtype=ax.int32)
        # I32[T] flattened probability indices in probs[T*6].
        prob_idx = ax.dsl.add(TOKEN_PROB_BASE, slot_zero)
        # FP32[T] gathered per-token probabilities before active masking.
        raw_prob = ax.dsl.index_select(probs, prob_idx, dim=0)
        # FP32[T,1] per-token route probabilities (0.0 for unrouted tokens).
        probability = ax.dsl.mul(raw_prob, active_tag, output_dtype=ax.fp32).reshape(rows, 1)

        routed_gate_up = ax.dsl.create_tensor((rows, 2 * width), ax.bf16)
        gate_scales = prefetched_scales.reshape(gate_blocks, 2 * width, gate_scale_k)

        linear(
            x[:, :gate_k],
            prefetched_gate.reshape(2 * width, gate_k),
            gate_scales[:1].reshape(2 * width, gate_scale_k),
            output_dtype=ax.bf16,
            r=routed_gate_up,
        )
        for pair_start in range(1, gate_blocks, 2):
            pair_stop = min(pair_start + 2, gate_blocks)
            pair_count = pair_stop - pair_start
            # MXFP4[B,2*width,Kt] multi-block Gate/Up weight chunk streamed in one dynamic_ld.
            gate_chunk = ax.dsl.dynamic_ld(
                expert_gate_up[:, pair_start:pair_stop, gate_columns],
                current_id,
                dim=(0,),
                output_shape=(1, pair_count, 2 * width, gate_k),
            ).reshape(pair_count, 2 * width, gate_k)
            for offset in range(pair_count):
                block = pair_start + offset
                linear(
                    x[:, block * gate_k : (block + 1) * gate_k],
                    gate_chunk[offset : offset + 1].reshape(2 * width, gate_k),
                    gate_scales[block : block + 1].reshape(2 * width, gate_scale_k),
                    output_dtype=ax.bf16,
                    output_add_assign=True,
                    r=routed_gate_up,
                )

        # E8M0[4,D/4,Kt/32] all 32B-aligned Down scale blocks loaded in one dynamic_ld.
        down_scales = ax.dsl.dynamic_ld(
            down_scale_flat[:, :, packet_row],
            current_id,
            dim=(0,),
            output_shape=(1, down_blocks, 1, down_scale_bytes),
        ).reshape(down_blocks, down_width, down_scale_k)

        routed_middle = ax.dsl.create_tensor((rows, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        routed_gate = clipped_silu(routed_gate_up[:, :width], GATE_LIMIT)
        # BF16[T,width] clamped routed Up activations.
        routed_up = ax.dsl.clip(routed_gate_up[:, width:], min=-10, max=10)
        # FP32[T,width] unweighted routed SwiGLU activations.
        routed_act = ax.dsl.mul(routed_gate, routed_up, output_dtype=ax.fp32)
        # BF16[T,width] probability-weighted routed SwiGLU written to SHARED_OCM.
        ax.dsl.mul(routed_act, probability, output_dtype=ax.bf16, r=routed_middle[:, inner])
        publish(routed_middle)

        expert_output = ax.dsl.create_tensor((4, rows, down_width), ax.bf16, ax.MemoryType.SHARED_OCM)
        down = expert_output[packet_row].reshape(rows, down_width)
        for col in down_panels:
            local_start = col.start - cols.start
            local_stop = col.stop - cols.start
            output = down[:, local_start:local_stop]
            channels = col.stop - col.start
            # MXFP4[4,OC,Kt] all K-blocks of this Down panel loaded in one dynamic_ld.
            down_chunk = ax.dsl.dynamic_ld(
                expert_down[:, :, col],
                current_id,
                dim=(0,),
                output_shape=(1, down_blocks, channels, down_k),
            ).reshape(down_blocks, channels, down_k)
            for block in range(down_blocks):
                linear(
                    routed_middle[:, block * down_k : (block + 1) * down_k],
                    down_chunk[block : block + 1].reshape(channels, down_k),
                    down_scales[block : block + 1, local_start:local_stop].reshape(channels, down_scale_k),
                    output_dtype=ax.bf16,
                    output_add_assign=block != 0,
                    r=output,
                )

        if has_next:
            # I32[1] index of the next active local expert.
            next_index = ax.dsl.add(index, ONE_I32)
            # I32[1] next active local expert ID updated in place.
            ax.dsl.index_select(expert_ids, next_index, dim=0, r=current_id)
            # E8M0[1,5,2*width,Kt/32] next expert Gate/Up scales prefetched in place.
            ax.dsl.dynamic_ld(
                expert_gate_up_scale[:, :, gate_columns],
                current_id,
                dim=(0,),
                r=prefetched_scales,
            )
            # MXFP4[1,1,2*width,Kt] next expert initial Gate/Up weight block prefetched in place.
            ax.dsl.dynamic_ld(
                expert_gate_up[:, :1, gate_columns],
                current_id,
                dim=(0,),
                r=prefetched_gate,
            )
            publish(expert_output)

        # BF16[T,D/4] token accumulator updated with this expert's Down output.
        ax.dsl.add(out[:rows], down, r=out[:rows])
        return out, current_id, prefetched_gate, prefetched_scales

    def pipeline(index, out, current_id, prefetched_gate, prefetched_scales):
        return consume_expert(index, out, current_id, prefetched_gate, prefetched_scales, has_next=True)

    if use_compact:
        compact_rows = slice(core * (compact_cap // 4), (core + 1) * (compact_cap // 4))

        def consume_compact(index, out, current_id, prefetched_gate, prefetched_scales, *, has_next):
            """Apply one compacted M=32 routed SwiGLU + Down and scatter-add into padded token accumulator."""
            # U8[T] one-based route slot tags (0 if unrouted) for this expert.
            slot_tags = ax.dsl.index_select(slot_map, current_id, dim=0)[:, :rows].reshape(rows)
            # U8[T] binary indicator (1 if token routed to this expert, 0 otherwise).
            active_tag = ax.dsl.minimum(slot_tags, ONE_TAG)
            # I32[T] matched token IDs and U32[1] live token count (1..compact_cap, native nonzero).
            tok_ids, n_tok = ax.dsl.nonzero(active_tag)
            # I32[1] index of the last live token in tok_ids.
            last_live = ax.dsl.sub(n_tok.view(ax.int32), ONE_I32)
            # I32[32] clamped lane positions in [0, last_live].
            live_places = ax.dsl.minimum(COMPACT_LANES, last_live)
            # I32[32] binary padding indicator for inactive compacted lanes.
            padded = ax.dsl.clip(ax.dsl.sub(COMPACT_LANES, last_live), min=0, max=1)
            # U8[32] binary active lane mask (1 for live tokens, 0 for padded lanes).
            valid_u8 = ax.dsl.sub(ONE_I32, padded, output_dtype=ax.uint8)
            # I32[32] gathered token indices for this expert.
            tokens = ax.dsl.index_select(tok_ids, live_places, dim=0)
            # U8[32] one-based route slot tags for gathered tokens.
            tags = ax.dsl.index_select(slot_tags, tokens, dim=0)
            # I32[32] zero-based route slot indices in 0..5.
            slot_zero = ax.dsl.sub(tags, ONE_TAG, output_dtype=ax.int32)
            # I32[32] flattened probability indices in probs[T*6].
            prob_idx = ax.dsl.add(ax.dsl.mul(tokens, SLOTS_PER_TOKEN), slot_zero)
            # FP32[32] gathered per-lane route probabilities before pad masking.
            raw_prob = ax.dsl.index_select(probs, prob_idx, dim=0)
            # FP32[32,1] per-lane route probabilities (0.0 for padded lanes).
            probability = ax.dsl.mul(raw_prob, valid_u8, output_dtype=ax.fp32).reshape(compact_cap, 1)
            # I32[32] displacement to guard row for padded lanes.
            sink_offset = ax.dsl.mul(ax.dsl.sub(PADDING_ROW, tokens), padded)
            # I32[32] scatter-add destination rows redirecting padded lanes to guard row T.
            targets = ax.dsl.add(tokens, sink_offset)

            x_sub = ax.dsl.create_tensor((compact_cap, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
            # BF16[8,D] owned compacted token activations gathered cooperatively from SHARED_OCM.
            ax.dsl.index_select(x, tokens[compact_rows], dim=0, r=x_sub[compact_rows])
            publish(x_sub)

            routed_gate_up = ax.dsl.create_tensor((compact_cap, 2 * width), ax.bf16)
            gate_scales = prefetched_scales.reshape(gate_blocks, 2 * width, gate_scale_k)
            linear(
                x_sub[:, :gate_k],
                prefetched_gate.reshape(2 * width, gate_k),
                gate_scales[:1].reshape(2 * width, gate_scale_k),
                output_dtype=ax.bf16,
                r=routed_gate_up,
            )
            for pair_start in range(1, gate_blocks, 2):
                pair_stop = min(pair_start + 2, gate_blocks)
                pair_count = pair_stop - pair_start
                # MXFP4[B,2*width,Kt] multi-block Gate/Up weight chunk streamed in one dynamic_ld.
                gate_chunk = ax.dsl.dynamic_ld(
                    expert_gate_up[:, pair_start:pair_stop, gate_columns],
                    current_id,
                    dim=(0,),
                    output_shape=(1, pair_count, 2 * width, gate_k),
                ).reshape(pair_count, 2 * width, gate_k)
                for offset in range(pair_count):
                    block = pair_start + offset
                    linear(
                        x_sub[:, block * gate_k : (block + 1) * gate_k],
                        gate_chunk[offset : offset + 1].reshape(2 * width, gate_k),
                        gate_scales[block : block + 1].reshape(2 * width, gate_scale_k),
                        output_dtype=ax.bf16,
                        output_add_assign=True,
                        r=routed_gate_up,
                    )

            # E8M0[4,D/4,Kt/32] all 32B-aligned Down scale blocks loaded in one dynamic_ld.
            down_scales = ax.dsl.dynamic_ld(
                down_scale_flat[:, :, packet_row],
                current_id,
                dim=(0,),
                output_shape=(1, down_blocks, 1, down_scale_bytes),
            ).reshape(down_blocks, down_width, down_scale_k)

            routed_middle = ax.dsl.create_tensor((compact_cap, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
            routed_gate = clipped_silu(routed_gate_up[:, :width], GATE_LIMIT)
            # BF16[32,width] clamped routed Up activations.
            routed_up = ax.dsl.clip(routed_gate_up[:, width:], min=-10, max=10)
            # FP32[32,width] unweighted routed SwiGLU activations.
            routed_act = ax.dsl.mul(routed_gate, routed_up, output_dtype=ax.fp32)
            # BF16[32,width] probability-weighted routed SwiGLU written to SHARED_OCM.
            ax.dsl.mul(routed_act, probability, output_dtype=ax.bf16, r=routed_middle[:, inner])
            publish(routed_middle)

            expert_output = ax.dsl.create_tensor((4, compact_cap, down_width), ax.bf16, ax.MemoryType.SHARED_OCM)
            down = expert_output[packet_row].reshape(compact_cap, down_width)
            for col in down_panels:
                local_start = col.start - cols.start
                local_stop = col.stop - cols.start
                output = down[:, local_start:local_stop]
                channels = col.stop - col.start
                # MXFP4[4,OC,Kt] all K-blocks of this Down panel loaded in one dynamic_ld.
                down_chunk = ax.dsl.dynamic_ld(
                    expert_down[:, :, col],
                    current_id,
                    dim=(0,),
                    output_shape=(1, down_blocks, channels, down_k),
                ).reshape(down_blocks, channels, down_k)
                for block in range(down_blocks):
                    linear(
                        routed_middle[:, block * down_k : (block + 1) * down_k],
                        down_chunk[block : block + 1].reshape(channels, down_k),
                        down_scales[block : block + 1, local_start:local_stop].reshape(channels, down_scale_k),
                        output_dtype=ax.bf16,
                        output_add_assign=block != 0,
                        r=output,
                    )

            if has_next:
                # I32[1] index of the next active local expert.
                next_index = ax.dsl.add(index, ONE_I32)
                # I32[1] next active local expert ID updated in place.
                ax.dsl.index_select(expert_ids, next_index, dim=0, r=current_id)
                # E8M0[1,5,2*width,Kt/32] next expert Gate/Up scales prefetched in place.
                ax.dsl.dynamic_ld(
                    expert_gate_up_scale[:, :, gate_columns],
                    current_id,
                    dim=(0,),
                    r=prefetched_scales,
                )
                # MXFP4[1,1,2*width,Kt] next expert initial Gate/Up weight block prefetched in place.
                ax.dsl.dynamic_ld(
                    expert_gate_up[:, :1, gate_columns],
                    current_id,
                    dim=(0,),
                    r=prefetched_gate,
                )
                publish(expert_output)

            # BF16[T+1,D/4] padded token accumulator scatter-added with compacted Down output.
            ax.dsl.index_add(down, targets, dim=0, r=out)
            return out, current_id, prefetched_gate, prefetched_scales

        def pipeline_compact(index, out, current_id, prefetched_gate, prefetched_scales):
            return consume_compact(index, out, current_id, prefetched_gate, prefetched_scales, has_next=True)

    def run_experts(n_active, out):
        # I32[1] number of iterations with a successor to prefetch.
        last = ax.dsl.sub(n_active, ONE_I32, output_dtype=ax.int32)
        current_id = ax.dsl.create_tensor((1,), ax.int32)
        prefetched_gate = ax.dsl.create_tensor((1, 1, 2 * width, gate_k), expert_gate_up.dtype)
        prefetched_scales = ax.dsl.create_tensor((1, gate_blocks, 2 * width, gate_scale_k), expert_gate_up_scale.dtype)
        # I32[1] first active local expert ID.
        ax.dsl.index_select(expert_ids, ZERO_I32, dim=0, r=current_id)
        # E8M0[1,5,2*width,Kt/32] first expert Gate/Up scales.
        ax.dsl.dynamic_ld(
            expert_gate_up_scale[:, :, gate_columns],
            current_id,
            dim=(0,),
            r=prefetched_scales,
        )
        # MXFP4[1,1,2*width,Kt] first expert initial Gate/Up weight block.
        ax.dsl.dynamic_ld(
            expert_gate_up[:, :1, gate_columns],
            current_id,
            dim=(0,),
            r=prefetched_gate,
        )
        if use_compact:

            def run_dense_branch(_cond, o_buf, cid, pgate, psc):
                idx_d = ax.dsl.create_tensor((1,), ax.int32)
                # (BF16[T+1,D/4], ...) dense fallback across active experts when any expert exceeds compact_cap tokens.
                o_buf, cid, pgate, psc = ax.dsl.range(idx_d, ZERO_I32, last, ONE_I32, pipeline, o_buf, cid, pgate, psc)
                consume_expert(ZERO_I32, o_buf, cid, pgate, psc, has_next=False)

            def run_compact_branch(_cond, o_buf, cid, pgate, psc):
                idx_c = ax.dsl.create_tensor((1,), ax.int32)
                # (BF16[T+1,D/4], ...) compacted M=32 pipeline across active experts.
                o_buf, cid, pgate, psc = ax.dsl.range(
                    idx_c, ZERO_I32, last, ONE_I32, pipeline_compact, o_buf, cid, pgate, psc
                )
                consume_compact(ZERO_I32, o_buf, cid, pgate, psc, has_next=False)

            # BF16[T+1,D/4] token accumulator updated via compacted M=32 fast path or exact dense fallback.
            ax.dsl.if_op(
                need_dense,
                out,
                run_dense_branch,
                run_compact_branch,
                need_dense,
                out,
                current_id,
                prefetched_gate,
                prefetched_scales,
            )
        else:
            index = ax.dsl.create_tensor((1,), ax.int32)
            # (BF16[T,D/4], I32[1], MXFP4[1,1,2*width,Kt], E4M3[1,5,2*width,Kt/16]) updated across experts.
            out, current_id, prefetched_gate, prefetched_scales = ax.dsl.range(
                index, ZERO_I32, last, ONE_I32, pipeline, out, current_id, prefetched_gate, prefetched_scales
            )
            consume_expert(ZERO_I32, out, current_id, prefetched_gate, prefetched_scales, has_next=False)

    # BF16[T,D/4] accumulator. Ranks with no local routes keep only the shared expert.
    ax.dsl.if_op(active_count, acc, run_experts, None, active_count, acc)
    # BF16[T,D/4] local contribution to ReduceScatter.
    ax.dsl.store(acc[:rows], r=partial[:, cols])
    return partial


@ax.builder(run_mode=ax.RunMode.CRUN)
def ffn_prepare_verify(
    residual,
    residual_out,
    attn_out,
    attn_pre,
    attn_post,
    attn_comb,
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
):
    """Apply attention post-mHC, FFN RMSNorm, FFN mHC controls, and Top-6 routing for Verify 4/8."""
    m, _, hidden = residual.shape
    core = ax.program_id(0)
    packet_row = slice(core, core + 1)
    shard_width = hidden // 4
    col_shard = slice(core * shard_width, (core + 1) * shard_width)
    ic = slice(core * hidden, (core + 1) * hidden)
    if m == 1:
        owns_mhc = core == 1
        mhc_rows = slice(0, 1)
    elif m == 2:
        owns_mhc = core in (1, 2)
        mhc_rows = slice(core - 1, core)
    else:
        mhc_start = core * m // 4
        mhc_stop = (core + 1) * m // 4
        owns_mhc = mhc_stop > mhc_start
        mhc_rows = slice(mhc_start, mhc_stop)
    owns_norm = m >= 4 or core == 0
    owns_route = owns_mhc if m >= 4 else core == 3
    route_rows = mhc_rows if m >= 4 else slice(0, m)
    route_len = route_rows.stop - route_rows.start
    valid_rows = slice(rank * m, (rank + 1) * m) if valid.shape[0] == 4 * m else slice(0, m)
    route_valid_rows = slice(valid_rows.start + route_rows.start, valid_rows.start + route_rows.stop)

    ZERO_FP32 = ax.dsl.zeros((1,), ax.fp32)
    NEG_ONE_I32 = ax.dsl.full((1,), ax.int32, fill_value=-1)
    EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-20)
    MHC_EPSILON = ax.dsl.full((1,), ax.fp32, fill_value=1e-6)
    INV_HIDDEN_WIDTH = ax.dsl.full((1,), ax.fp32, fill_value=1 / hidden)
    MHC_MEAN_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1 / (4 * hidden))
    TWO_F32 = ax.dsl.full((1,), ax.fp32, fill_value=2)
    ROUTE_SCALE = ax.dsl.full((1,), ax.fp32, fill_value=1.5)

    # BF16[M,4,D/4] incoming owner residual shard loaded first so post-mHC starts immediately.
    local_residual = ax.dsl.load(residual[:, :, col_shard])
    # BF16[M,D/4] ReduceScatter attention output shard.
    local_branch = ax.dsl.load(attn_out[:, col_shard])
    # FP32[M,4,4,1] attention post-mHC Sinkhorn mixing matrix.
    coefficients = ax.dsl.load(attn_comb).reshape(m, 4, 4, 1)
    # FP32[M,4,1] attention post-mHC branch gains.
    post_scale = ax.dsl.load(attn_post).reshape(m, 4, 1)
    # FP32[M,4,1] FFN pre-mHC stream fold weights.
    pre_weights = ax.dsl.load(attn_pre).reshape(m, 4, 1)
    # MXFP4[24,D/2] single-stream FFN mHC weight shard loaded ahead of Router weights.
    hc_weight = ax.dsl.load(hc[:, ic])
    # Optional single-stream FFN mHC scale shard (None for native BF16 hc).
    hc_exponents = load_mhc_scale_shard(hc_scale, ic)
    if owns_norm:
        # BF16[D] FFN RMSNorm weights preloaded before Router weights.
        norm_ocm = ax.dsl.load(norm)
    if owns_route:
        # FP32[E] router selection bias preloaded ahead of Router weights.
        bias_ocm = ax.dsl.load(bias)
        # U8[Mr,1] owned token validity flags preloaded ahead of Router weights.
        valid_ocm = ax.dsl.load(valid[route_valid_rows]).reshape(route_len, 1)
    if owns_mhc:
        # FP32[24] FFN mHC control biases.
        base_ocm = ax.dsl.load(base)
        # FP32[3] FFN mHC control gains.
        gain_ocm = ax.dsl.load(gain)

    experts = router.shape[0] // 4
    expert_start = core * experts
    oc_splits = (slice(0, 32), slice(32, experts)) if experts > 32 else (slice(0, experts),)
    # BF16[E0,D] leading router panel preloaded ahead of residual/x stores to overlap Router CONV.
    router_w0 = ax.dsl.load(router[expert_start + oc_splits[0].start : expert_start + oc_splits[0].stop])

    updated = ax.dsl.create_tensor(residual.shape, ax.bf16, ax.MemoryType.SHARED_OCM)
    folded = ax.dsl.create_tensor((m, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    mix_streams(local_residual, local_branch, post_scale, coefficients, mixed_dtype=ax.bf16, r=updated[:, :, col_shard])
    # BF16[M,4,D/4] updated owner residual shard stored on WDMA concurrently with Router RDMA.
    ax.dsl.store(updated[:, :, col_shard], r=residual_out[:, :, col_shard])
    fold_streams(updated[:, :, col_shard], pre_weights, r=folded[:, col_shard])
    publish(updated, folded)

    x = ax.dsl.create_tensor((m, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    if m >= 4:
        if owns_mhc:
            rmsnorm(folded[mhc_rows], norm_ocm, INV_HIDDEN_WIDTH, EPSILON, r=x[mhc_rows])
            # BF16[Mt,D] normalized MoE input shard stored directly into moe_send view.
            ax.dsl.store(x[mhc_rows], r=x_out[mhc_rows])
    elif core == 0:
        rmsnorm(folded, norm_ocm, INV_HIDDEN_WIDTH, EPSILON, r=x)
        # BF16[M,D] normalized MoE input stored directly into moe_send view.
        ax.dsl.store(x, r=x_out)

    router_panels = [(oc_splits[0], router_w0)]
    if len(oc_splits) > 1:
        # BF16[E1,D] trailing contiguous router weight panel overlapped with mHC and leading Router CONV.
        router_w1 = ax.dsl.load(router[expert_start + oc_splits[1].start : expert_start + oc_splits[1].stop])
        router_panels.append((oc_splits[1], router_w1))

    mhc_part = ax.dsl.create_tensor((4, m, 24), ax.fp32, ax.MemoryType.SHARED_OCM)
    sq_part = ax.dsl.create_tensor((4, m, 1), ax.fp32, ax.MemoryType.SHARED_OCM)
    stream_rows = updated.reshape(m, 4 * hidden)[:, ic]
    linear(
        stream_rows,
        hc_weight,
        hc_exponents,
        k_tile=1024,
        output_dtype=ax.fp32,
        r=mhc_part[packet_row].reshape(m, 24),
    )
    # FP32[M,D] squared stream activations.
    squared = ax.dsl.mul(stream_rows, stream_rows, output_dtype=ax.fp32)
    # FP32[M,1] sum of squares for this stream.
    ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32, r=sq_part[packet_row].reshape(m, 1))
    # FP32[M,E/4] pre-zeroed router logits so all K-tiles accumulate concurrently across CONV engines.
    logits = ax.dsl.expand(ZERO_FP32, shape=(m, experts))
    publish(x, mhc_part, sq_part)

    for oc_sl, router_w in router_panels:
        linear(
            x,
            router_w,
            k_tile=hidden // 2,
            output_dtype=ax.fp32,
            output_add_assign=True,
            r=logits[:, oc_sl],
        )
    if owns_mhc:
        pre, coef, balanced = mhc_from_partials(
            mhc_part[:, mhc_rows],
            sq_part[:, mhc_rows],
            base_ocm,
            gain_ocm,
            MHC_MEAN_SCALE,
            EPSILON,
            MHC_EPSILON,
            TWO_F32,
        )
        # FP32[Mt,4] next pre-mHC coefficients stored to DDR overlapped with Router CONV.
        ax.dsl.store(pre, r=next_pre[mhc_rows])
        # FP32[Mt,4] MoE post-mHC coefficients stored to DDR overlapped with Router CONV.
        ax.dsl.store(coef, r=post[mhc_rows])
        # FP32[Mt,4,4] MoE balanced Sinkhorn matrix stored to DDR overlapped with Router CONV.
        ax.dsl.store(balanced, r=comb[mhc_rows])
    scores = ax.dsl.create_tensor((m, 4 * experts), ax.fp32, ax.MemoryType.SHARED_OCM)
    sqrt_softplus(logits, r=scores[:, core * experts : (core + 1) * experts])
    publish(scores)
    if owns_route:
        unbiased = scores[route_rows]
        # FP32[Mr,E] biased selection scores.
        biased = ax.dsl.add(unbiased, bias_ocm)
        # FP32[Mr,6] top-6 biased scores and I32[Mr,6] selected expert IDs.
        _, ids = ax.dsl.topk(biased, k=EXPERTS_PER_TOKEN)
        # FP32[Mr,6] gathered unbiased weights for selected experts.
        route_weights = ax.dsl.gather(unbiased, ids, dim=1)
        route_weights = normalize_sum(route_weights, EPSILON, dim=1)
        # FP32[Mr,6] scaled route probabilities.
        probs = ax.dsl.mul(route_weights, ROUTE_SCALE)
        # I32[Mr,6] valid expert IDs or -1 sentinel for padded tokens.
        ax.dsl.where(valid_ocm, ids, NEG_ONE_I32, r=ids)
        # I32[Mr,6] selected expert IDs stored to DDR.
        ax.dsl.store(ids, r=ids_out[route_rows])
        # FP32[Mr,6] selected route probabilities stored to DDR.
        ax.dsl.store(probs, r=probs_out[route_rows])
    return residual_out, x_out, ids_out, probs_out, next_pre, post, comb
