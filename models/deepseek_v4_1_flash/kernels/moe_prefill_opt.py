"""Zero-nonzero compacted 4-chip EP4 MoE Prefill kernel (T=64/128/256/512) for DeepSeek-V4.1-Flash.

Eliminates the 2x/4x/8x active-expert DDR weight reload of fixed-slice dispatch (`n_slices = rows // 32`)
by compacting each local expert's active token rows via DAU topk (`_compact_active_indices`, zero
`ax.dsl.nonzero` usage) before slicing into `lanes` chunks. At T=128 (avg 2.0 tok/expert) and T=256
(avg 4.0 tok/expert), >99% of active experts load their 18.8 MB MXFP4 weights EXACTLY ONCE per chunk.

Kept in a dedicated module so `moe_opt.py` AST and all existing T=8/16/32 AOT keys stay untouched.
"""

from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import token_slice

from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar
from .linear_opt import linear, verify_projection
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import (
    activated,
    expert_slot_map,
    load_panel,
    prefill_panel,
    route_and_init_accumulator,
)

from .collectives_c4 import dual_ring_all_gather_bf16
from .moe_opt import (
    _compact_active_indices,
    _remap_expert_ids_lut,
    _route_and_init_accumulator_short_prefill,
    verify_projection_pipelined,
)


def _compacted_lane_route(lookup, probs, rows: int, lanes: int, offset, x, core: int, lane_ids):
    """Zero-nonzero per-expert active-row compaction into [offset .. offset + lanes)."""
    one = scalar(1, ax.int32)
    lookup_i32 = ax.dsl.cast(lookup, dtype=ax.int32)
    tok_ids, live = _compact_active_indices(lookup_i32, max_k=min(rows, 512))
    lane_pos = ax.dsl.add(offset, lane_ids, output_dtype=ax.int32)
    in_live = ax.dsl.clip(ax.dsl.sub(live, lane_pos, output_dtype=ax.int32), min=0, max=1)
    safe_pos = ax.dsl.minimum(lane_pos, scalar(rows - 1, ax.int32))
    safe_tok = ax.dsl.index_select(tok_ids, safe_pos, dim=0)
    slot_raw = ax.dsl.index_select(lookup_i32, safe_tok, dim=0)
    slot = ax.dsl.maximum(ax.dsl.sub(slot_raw, one, output_dtype=ax.int32), scalar(0, ax.int32))
    flat = safe_tok * scalar(probs.shape[1], ax.int32) + slot
    prob = ax.dsl.index_select(probs.reshape(-1), flat, dim=0).reshape(lanes, 1)
    padded = ax.dsl.sub(one, in_live, output_dtype=ax.int32)
    out_indices = safe_tok + (scalar(rows, ax.int32) - safe_tok) * padded
    owned_l = token_slice(core, 4, lanes)
    input_rows = ax.dsl.create_tensor((lanes, x.shape[1]), ax.bf16, ax.MemoryType.SHARED_OCM)
    ax.dsl.index_select(x, safe_tok[owned_l], dim=0, r=input_rows[owned_l])
    publish(input_rows)
    return input_rows, prob, out_indices


def routed_compacted_prefill(
    x,
    ids,
    probs,
    gate_weights,
    down_weights,
    accumulator,
    rank,
    *,
    lanes: int = 32,
    opt_k_prefetch: bool = False,
    opt_merge_down_spans: bool = True,
):
    """Single-weight-pass per-expert compacted MoE traversal for T=64/128/256/512 (zero nonzero)."""
    rows, _ = x.shape
    experts, _, gate_up_width, _ = gate_weights[0].shape
    intermediate = gate_up_width // 2
    core = ax.program_id(0)
    inner = token_slice(core, 4, intermediate)
    outputs = token_slice(core, 4, x.shape[1])
    gate_columns = slice(2 * inner.start, 2 * inner.stop)

    one = scalar(1, ax.int32)
    lane_ids_const = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
    _fe = 0 if experts == 384 else ((rank // 2) * 192 if experts == 192 else rank * experts)
    slot_map = expert_slot_map(ids, experts, first_expert=_fe)
    active_tags = ax.dsl.minimum(slot_map, scalar(1, ax.uint8))
    activity = ax.dsl.sum(active_tags[:, :rows], dim=1, output_dtype=ax.int32)

    n_chunks = (rows + lanes - 1) // lanes
    offsets_1d = ax.dsl.from_numpy(np.arange(n_chunks, dtype=np.int32) * lanes)
    remaining = ax.dsl.sub(activity.reshape(experts, 1), offsets_1d.reshape(1, n_chunks), output_dtype=ax.int32)
    jobs, active_count = _compact_active_indices(
        ax.dsl.maximum(remaining, scalar(0, ax.int32)).reshape(-1),
        max_k=min(experts * n_chunks, max(256, experts * 2) if rows >= 1024 else rows * probs.shape[1]),
    )
    id_map = ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), n_chunks))
    offset_map = ax.dsl.from_numpy(np.tile(np.arange(n_chunks, dtype=np.int32) * lanes, experts))
    macro_prefill = rows >= 1024
    if macro_prefill:
        down_head = slice(outputs.start, min(outputs.start + 64, outputs.stop))
    else:
        down_head = outputs if opt_merge_down_spans else slice(outputs.start, min(outputs.start + 768, outputs.stop))

    def prepare_job(index):
        code = ax.dsl.index_select(jobs, index, dim=0)
        expert = ax.dsl.index_select(id_map, code, dim=0)
        offset = ax.dsl.index_select(offset_map, code, dim=0)
        if macro_prefill:
            down = load_panel(down_weights, expert, down_head, block=0)
            return expert, offset, *down
        gate = load_panel(gate_weights, expert, gate_columns, block=0)
        if opt_k_prefetch:
            return expert, offset, *gate
        down = load_panel(down_weights, expert, down_head, block=0)
        return expert, offset, *gate, *down

    def compute_bucket(input_rows, prob, expert_id, out_indices, out, panel, next_index):
        width = inner.stop - inner.start
        gate_up = ax.dsl.create_tensor((lanes, 2 * width), ax.bf16)
        down_spans = (
            [(0, outputs.stop - outputs.start)]
            if opt_merge_down_spans
            else [(start, min(start + 768, outputs.stop - outputs.start)) for start in range(0, outputs.stop - outputs.start, 768)]
        )
        if opt_k_prefetch:
            next_slice_first = verify_projection_pipelined(
                input_rows,
                expert_id,
                gate_weights,
                gate_columns,
                gate_up,
                first=panel[:2],
                prefetch_next=lambda: load_panel(down_weights, expert_id, down_head, block=0),
            )
            mid = ax.dsl.create_tensor((lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
            activated(gate_up[:, :width], gate_up[:, width:], prob, r=mid[:, inner])
            publish(mid)
            joined = ax.dsl.create_tensor(mid.shape, ax.bf16)
            ax.dsl.move(mid, r=joined)
            down = ax.dsl.create_tensor((lanes, outputs.stop - outputs.start), ax.bf16)
            following = ()
            for idx, (start, stop) in enumerate(down_spans):
                columns = slice(outputs.start + start, outputs.start + stop)
                if idx + 1 < len(down_spans):
                    ns, ne = down_spans[idx + 1]
                    next_cols = slice(outputs.start + ns, outputs.start + ne)
                    prefetch_cb = lambda c=next_cols: load_panel(down_weights, expert_id, c, block=0)
                    next_slice_first = verify_projection_pipelined(
                        joined,
                        expert_id,
                        down_weights,
                        columns,
                        down[:, start:stop],
                        first=next_slice_first,
                        prefetch_next=prefetch_cb,
                    )
                else:
                    prefetch_cb = (lambda: prepare_job(next_index)) if next_index is not None else None
                    res_next = verify_projection_pipelined(
                        joined,
                        expert_id,
                        down_weights,
                        columns,
                        down[:, start:stop],
                        first=next_slice_first,
                        prefetch_next=prefetch_cb,
                    )
                    following = res_next if res_next is not None else ()
            ax.dsl.index_add(down, out_indices, dim=0, r=out)
            publish(mid)
            return following

        gate_first = None if macro_prefill else panel[:2]
        verify_projection(input_rows, expert_id, gate_weights, gate_columns, gate_up, first=gate_first)
        mid = ax.dsl.create_tensor((lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        activated(gate_up[:, :width], gate_up[:, width:], prob, r=mid[:, inner])
        publish(mid)
        joined = ax.dsl.create_tensor(mid.shape, ax.bf16)
        ax.dsl.move(mid, r=joined)
        down = ax.dsl.create_tensor((lanes, outputs.stop - outputs.start), ax.bf16)
        for start, stop in down_spans:
            columns = slice(outputs.start + start, outputs.start + stop)
            first = None if macro_prefill else (panel[2:4] if start == 0 else None)
            verify_projection(joined, expert_id, down_weights, columns, down[:, start:stop], first=first)
        ax.dsl.index_add(down, out_indices, dim=0, r=out)
        publish(mid)
        return prepare_job(next_index) if next_index is not None else ()

    def compute_macro_prefill(inputs, prob, expert, indices, out, head):
        width = inner.stop - inner.start
        mid = ax.dsl.create_tensor((lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        full_width = width // 256 * 256
        panels = [(start, min(128, width - start), "both") for start in range(full_width, width, 128)]
        panels.extend((start, 256, part) for start in range(0, full_width, 256) for part in ("gate", "up"))

        def gate_panel(pidx):
            start, size, part = panels[pidx]
            gate_c = gate_columns.start + start
            up_c = gate_c + width
            spans = (slice(gate_c, gate_c + size), slice(up_c, up_c + size))
            if part != "both":
                spans = (spans[1] if part == "up" else spans[0],)
            return prefill_panel(gate_weights, expert, spans, None, gate_columns.start, private=pidx % 2 == 1)

        weights_cur = gate_panel(0)
        for pidx, (start, size, part) in enumerate(panels):
            weight, scale = weights_cur
            if pidx + 1 < len(panels):
                weights_cur = gate_panel(pidx + 1)
            if part == "gate":
                gate = linear(
                    inputs,
                    weight,
                    scale,
                    "routed_gate",
                    prezero_ic_accumulator=True,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
                continue
            row_step = 64 if part == "up" else lanes
            for row in range(0, lanes, row_step):
                tile = slice(row, min(row + row_step, lanes))
                projection = linear(
                    inputs[tile],
                    weight,
                    scale,
                    "routed_up",
                    prezero_ic_accumulator=True,
                    output_dtype=ax.bf16,
                    accumulation_dtype=ax.fp32,
                )
                gate_values, up_values = (
                    (gate[tile], projection) if part == "up" else (projection[:, :size], projection[:, size:])
                )
                for col in range(0, size, 64):
                    end = min(col + 64, size)
                    dest = mid[tile, inner.start + start + col : inner.start + start + end]
                    activated(gate_values[:, col:end], up_values[:, col:end], prob[tile], r=dest)
        publish(mid)
        columns = [slice(start, min(start + 256, outputs.stop)) for start in range(outputs.start, outputs.stop, 256)]
        columns = columns[-1:] + columns[:-1]
        current_d = prefill_panel(down_weights, expert, (columns[0],), head, outputs.start)
        for pidx, cols in enumerate(columns):
            start, stop = cols.start, cols.stop
            weight, scale = current_d
            if pidx + 1 < len(columns):
                current_d = prefill_panel(
                    down_weights, expert, (columns[pidx + 1],), head, outputs.start, private=pidx % 2 == 0
                )
            p_buf = ax.dsl.create_tensor((4, lanes, stop - start), ax.bf16, ax.MemoryType.SHARED_OCM)[
                core : core + 1
            ].reshape(lanes, stop - start)
            linear(
                mid,
                weight,
                scale,
                "routed_down",
                prezero_ic_accumulator=True,
                output_dtype=ax.bf16,
                accumulation_dtype=ax.fp32,
                r=p_buf,
            )
            for col in range(start, stop, 64):
                end = min(col + 64, stop)
                data = p_buf[:, col - start : end - start]
                ax.dsl.index_add(data, indices, dim=0, r=out[:, col - outputs.start : end - outputs.start])
            publish(p_buf)

    def job_body(index, out, *current):
        next_index = index + one if index is not None else None
        expert, offset, *panel = current
        lookup = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
        input_rows, prob, out_indices = _compacted_lane_route(
            lookup, probs, rows, lanes, offset, x, core, lane_ids_const
        )
        following = compute_bucket(input_rows, prob, expert, out_indices, out, panel, next_index)
        return out, *following

    def nonempty(n, out):
        zero = scalar(0, ax.int32)
        last = ax.dsl.sub(n, one, output_dtype=ax.int32)
        first = prepare_job(zero)
        out, *panel = ax.dsl.range(scalar(0, ax.int32), zero, last, one, job_body, out, *first)
        (out,) = job_body(None, out, *panel)
        return n, out

    def empty(n, out):
        return n, out

    _, total = ax.dsl.if_op(active_count, None, nonempty, empty, active_count, accumulator)
    return total


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def moe_prefill_opt(
    residual,
    incoming_pre,
    valid,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    router_shared_gate_up,
    router_shared_scale,
    bias,
    shared_down,
    shared_down_scale,
    expert_gate_up,
    expert_gate_up_scale,
    expert_down,
    expert_down_scale,
    partial,
    post,
    comb,
    next_pre,
    rank=0,
    tmp_x=None,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    residual_out=None,
    lanes: int = 32,
    opt_k_prefetch: bool = False,
    opt_merge_down_spans: bool = True,
    router_bf16=None,
    expert_remap_lut=None,
    neulink_slots=None,
    neulink_left_sig=None,
    neulink_right_sig=None,
    chip_id: int = 0,
    card_size: int = 1,
):
    """Compacted 4-chip EP4 MoE Prefill kernel (T=64/128/256/512) with 1x expert weight load."""
    rows, _, hidden = residual.shape
    cores = ax.num_programs(0)
    assert cores == 4 and tmp_x is not None and rows in (64, 128, 256, 512, 1024, 2048)
    core = ax.program_id(0)
    owner = token_slice(core, cores, rows)
    columns = token_slice(core, cores, hidden)
    gate_weights = (expert_gate_up, expert_gate_up_scale)
    down_weights = (expert_down, expert_down_scale)
    shared_down_weights = (shared_down[columns], shared_down_scale[columns])
    previous = prev_branch, prev_post, prev_comb, residual_out
    mhc = (residual, incoming_pre, hc, hc_scale, base, gain, norm, next_pre, post, comb, previous)

    if router_bf16 is None:
        ids, probs, accumulator = route_and_init_accumulator(
            tmp_x, valid, router_shared_gate_up, router_shared_scale, bias, shared_down_weights, columns, mhc=mhc
        )
    else:
        ids, probs, accumulator = _route_and_init_accumulator_short_prefill(
            tmp_x,
            valid,
            router_shared_gate_up,
            router_shared_scale,
            bias,
            shared_down_weights,
            columns,
            mhc=mhc,
            router_bf16=router_bf16,
        )

    effective_rank = rank
    if expert_remap_lut is not None:
        ids = _remap_expert_ids_lut(ids, owner, expert_remap_lut)
        effective_rank = 0

    total = routed_compacted_prefill(
        tmp_x,
        ids,
        probs,
        gate_weights,
        down_weights,
        accumulator,
        effective_rank,
        lanes=lanes,
        opt_k_prefetch=opt_k_prefetch,
        opt_merge_down_spans=opt_merge_down_spans,
    )

    if neulink_slots is not None and card_size > 1:
        slot_views = [neulink_slots[c : c + 1, :rows, columns] for c in range(card_size)]
        ax.dsl.store(total[:rows].reshape(1, rows, columns.stop - columns.start), r=slot_views[chip_id])
        publish(neulink_slots)
        dual_ring_all_gather_bf16(
            neulink_slots,
            neulink_left_sig,
            neulink_right_sig,
            chip_id=chip_id,
            card_size=card_size,
        )
        publish(neulink_slots)
        local_cols = columns.stop - columns.start
        c0 = total[:rows] if chip_id == 0 else ax.dsl.load(slot_views[0]).reshape(rows, local_cols)
        acc = ax.dsl.cast(c0, dtype=ax.fp32)
        for c in range(1, card_size):
            vc = total[:rows] if c == chip_id else ax.dsl.load(slot_views[c]).reshape(rows, local_cols)
            acc = ax.dsl.add(acc, ax.dsl.cast(vc, dtype=ax.fp32), output_dtype=ax.fp32)
        ax.dsl.store(ax.dsl.cast(acc, dtype=ax.bf16), r=partial[:, columns])
    else:
        ax.dsl.store(total[:rows], r=partial[:, columns])
    return partial, next_pre, post, comb, residual_out
