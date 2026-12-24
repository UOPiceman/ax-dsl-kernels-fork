"""Wave-10 Direct-Row Zero-Scatter High-MBU Verify MoE for DeepSeek-V4.1-Flash (T <= 8, NVFP4-G16).

Combines MR !10033 88% MBU verify design with AX8860 hardware Red Lines I2 & R-06:
  1. Keeps DAU `topk` (`_compact_active_indices`) for active-expert compaction (ZERO `nonzero`).
  2. Direct T-row execution for T <= 8: multiplies each token row by `prob[t]` (0.0 if unrouted),
     completely eliminating `_direct_lane_route`, `index_select(x)`, and `index_add(out)`.
  3. Contiguous multi-block `dynamic_ld`: all 5 Gate/Up scales in 1 DMA, 576 KiB/block Gate/Up weights,
     all 4 Down scales in 1 DMA, and all 4 Down K-blocks per OC=256 panel (288 KiB) in 1 DMA.
  4. Strict SSA cross-expert prefetch (returns fresh tensors; zero in-place overwrite WAR hazard)
     + BF16 NMC (`output_dtype=ax.bf16`, OC=256 full CONV EU peak).

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import activated, expert_slot_map
from models.deepseek_v4_1_flash.kernels import linear_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import _compact_active_indices

EXPERTS_PER_TOKEN = 6
VERIFY_DOWN_PANEL_OC = 256


def _nmc_verify_matmul(x_tile, w_tile, s_tile, dst_bf16, scale2, *, add_assign: bool):
    """Issue one BF16-NMC verify matmul (avoids FP32 accumulator OCM bloat and 50% OC cap)."""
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


def _direct_token_probabilities(slot_map, expert_id, probs_flat, token_prob_base, rows: int):
    """Build FP32[rows, 1] per-token route weights (0.0 for unrouted tokens, zero scatter)."""
    one_u8 = scalar(1, ax.uint8)
    slot_tags = ax.dsl.index_select(slot_map, expert_id, dim=0)[:, :rows].reshape(rows)
    active_u8 = ax.dsl.minimum(slot_tags, one_u8)
    slot_zero = ax.dsl.sub(slot_tags, active_u8, output_dtype=ax.int32)
    prob_idx = ax.dsl.add(token_prob_base, slot_zero, output_dtype=ax.int32)
    raw_prob = ax.dsl.index_select(probs_flat, prob_idx, dim=0)
    active_f32 = ax.dsl.cast(active_u8, dtype=ax.fp32)
    return ax.dsl.mul(raw_prob, active_f32, output_dtype=ax.fp32).reshape(rows, 1)


def _run_gate_up_verify_nmc(
    x_rows,
    expert_id,
    expert_gate_up,
    gate_columns: slice,
    prefetched_gate0,
    gate_scales_3d,
    scale2,
):
    """Compute BF16[rows, 2*width] Gate/Up using prefetched block-0 + 1-burst scales + BF16 NMC."""
    rows = x_rows.shape[0]
    n_blocks = expert_gate_up.shape[1]
    gate_width = gate_columns.stop - gate_columns.start
    k_step_elems = expert_gate_up.shape[-1]
    scale_k_elems = gate_scales_3d.shape[-1]

    gate_up = ax.dsl.create_tensor((rows, gate_width), ax.bf16)
    w_cur = prefetched_gate0.reshape(gate_width, k_step_elems)
    for blk in range(n_blocks):
        w_blk = w_cur
        if blk + 1 < n_blocks:
            w_cur = ax.dsl.dynamic_ld(
                expert_gate_up[:, blk + 1 : blk + 2, gate_columns],
                expert_id,
                dim=(0,),
                output_shape=(1, 1, gate_width, k_step_elems),
            ).reshape(gate_width, k_step_elems)
        s_blk = gate_scales_3d[blk : blk + 1].reshape(gate_width, scale_k_elems)
        _nmc_verify_matmul(
            x_rows[:, blk * k_step_elems : (blk + 1) * k_step_elems],
            w_blk,
            s_blk,
            gate_up,
            scale2,
            add_assign=(blk > 0),
        )
    return gate_up


def _load_down_panel(expert_down, expert_id, oc_s: int, oc_e: int):
    n_blocks = expert_down.shape[1]
    k_step_elems = expert_down.shape[-1]
    return ax.dsl.dynamic_ld(
        expert_down[:, :, oc_s:oc_e],
        expert_id,
        dim=(0,),
        output_shape=(1, n_blocks, oc_e - oc_s, k_step_elems),
    ).reshape(n_blocks, oc_e - oc_s, k_step_elems)


def _run_down_verify_nmc(
    routed_mid_shocm,
    expert_id,
    expert_down,
    down_scales_3d,
    outputs_slice: slice,
    scale2,
    panels,
    prefetched_panel0,
    prefetch_next_cb=None,
):
    """Compute BF16[rows, 1280] Down with pre-publish panel-0 overlap and 1-ahead panel prefetch."""
    rows = routed_mid_shocm.shape[0]
    n_blocks = expert_down.shape[1]
    k_step_elems = expert_down.shape[-1]  # 576
    scale_k_elems = down_scales_3d.shape[-1]  # 36
    out_width = outputs_slice.stop - outputs_slice.start
    down_out = ax.dsl.create_tensor((rows, out_width), ax.bf16)

    following = ()
    cur_chunk = prefetched_panel0
    for idx, (oc_start, oc_stop) in enumerate(panels):
        panel_oc = oc_stop - oc_start
        loc_oc = slice(oc_start - outputs_slice.start, oc_stop - outputs_slice.start)
        down_chunk = cur_chunk
        if idx + 1 < len(panels):
            cur_chunk = _load_down_panel(expert_down, expert_id, *panels[idx + 1])
        elif prefetch_next_cb is not None:
            following = prefetch_next_cb()
        dst_slice = down_out[:, loc_oc]
        for blk in range(n_blocks):
            _nmc_verify_matmul(
                routed_mid_shocm[:, blk * k_step_elems : (blk + 1) * k_step_elems],
                down_chunk[blk : blk + 1].reshape(panel_oc, k_step_elems),
                down_scales_3d[blk : blk + 1, loc_oc].reshape(panel_oc, scale_k_elems),
                dst_slice,
                scale2,
                add_assign=(blk > 0),
            )
    return down_out, following


def _prepare_verify_expert_state(expert_ids, idx_tensor, expert_gate_up, expert_gate_up_scale, gate_columns):
    """Fresh SSA tensors for next active expert (Red Line R-06: zero in-place WAR hazard)."""
    _, gate_blocks, _, gate_k = expert_gate_up.shape
    gate_scale_k = expert_gate_up_scale.shape[-1]
    two_shard = gate_columns.stop - gate_columns.start
    eid = ax.dsl.index_select(expert_ids, idx_tensor, dim=0)
    scales_all = ax.dsl.dynamic_ld(
        expert_gate_up_scale[:, :, gate_columns], eid, dim=(0,),
        output_shape=(1, gate_blocks, two_shard, gate_scale_k),
    )
    gate_blk0 = ax.dsl.dynamic_ld(
        expert_gate_up[:, :1, gate_columns], eid, dim=(0,),
        output_shape=(1, 1, two_shard, gate_k),
    )
    return eid, gate_blk0, scales_all


def _consume_verify_expert(
    index, out, current_id, prefetched_gate, prefetched_scales, *,
    has_next: bool, rows: int, core: int, x, slot_map, probs_flat, token_prob_base,
    expert_gate_up, expert_down, down_scale_flat, gate_columns, inner, outputs,
    intermediate: int, scale2, finish, prefetch_fn,
):
    if not has_next and finish is not None:
        finish()
    shard_width = inner.stop - inner.start
    out_width = outputs.stop - outputs.start
    gate_blocks, down_blocks = expert_gate_up.shape[1], expert_down.shape[1]
    down_scale_k = down_scale_flat.shape[-1] // out_width
    prob = _direct_token_probabilities(slot_map, current_id, probs_flat, token_prob_base, rows)
    gate_scales_3d = prefetched_scales.reshape(gate_blocks, 2 * shard_width, prefetched_scales.shape[-1])
    gate_up = _run_gate_up_verify_nmc(
        x[:rows], current_id, expert_gate_up, gate_columns, prefetched_gate, gate_scales_3d, scale2
    )
    down_panels = [
        (oc_s, min(oc_s + VERIFY_DOWN_PANEL_OC, outputs.stop))
        for oc_s in range(outputs.start, outputs.stop, VERIFY_DOWN_PANEL_OC)
    ]
    down_scales_3d = ax.dsl.dynamic_ld(
        down_scale_flat[:, :, core : core + 1], current_id, dim=(0,),
        output_shape=(1, down_blocks, 1, out_width * down_scale_k),
    ).reshape(down_blocks, out_width, down_scale_k)
    down_panel0 = _load_down_panel(expert_down, current_id, *down_panels[0])
    routed_mid = ax.dsl.create_tensor((rows, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
    activated(gate_up[:, :shard_width], gate_up[:, shard_width:], prob, r=routed_mid[:, inner])
    publish(routed_mid)
    prefetch_cb = (
        (lambda: prefetch_fn(ax.dsl.add(index, scalar(1, ax.int32), output_dtype=ax.int32)))
        if has_next else None
    )
    down, following = _run_down_verify_nmc(
        routed_mid, current_id, expert_down, down_scales_3d, outputs, scale2,
        down_panels, down_panel0, prefetch_next_cb=prefetch_cb,
    )
    ax.dsl.add(out[:rows], down, output_dtype=ax.bf16, r=out[:rows])
    publish(routed_mid)
    return (out, *following)


def routed_verify_direct(
    x,
    ids,
    probs,
    gate_weights,
    down_weights,
    accumulator,
    rank: int,
    *,
    finish=None,
    finish_outputs=(),
):
    """Direct-row zero-scatter EP4 Verify MoE for T <= 8 (DAU topk, SSA prefetch, BF16 NMC)."""
    rows, hidden = x.shape
    assert rows <= 8, f"routed_verify_direct requires rows <= 8, got {rows}"
    expert_gate_up, expert_gate_up_scale = gate_weights
    expert_down, expert_down_scale = down_weights
    experts, _, gate_up_width, _ = expert_gate_up.shape
    down_blocks = expert_down.shape[1]
    down_scale_k = expert_down_scale.shape[-1]

    intermediate = gate_up_width // 2
    core = ax.program_id(0)
    inner = token_slice(core, 4, intermediate)
    outputs = token_slice(core, 4, hidden)
    gate_columns = slice(2 * inner.start, 2 * inner.stop)
    out_width = outputs.stop - outputs.start
    down_scale_bytes = out_width * down_scale_k
    down_scale_flat = expert_down_scale.reshape(experts, down_blocks, 4, down_scale_bytes)
    scale2 = linear_opt.scale2_of(expert_gate_up_scale)

    one_i32 = scalar(1, ax.int32)
    zero_i32 = scalar(0, ax.int32)
    first_exp = 0 if experts in (128, 384) else ((rank // 2) * 192 if experts == 192 else rank * experts)
    slot_map = expert_slot_map(ids, experts, first_expert=first_exp)
    activity = ax.dsl.sum(slot_map[:, :rows], dim=1, output_dtype=ax.int32)
    # Red Line I2: ALWAYS use DAU topk compaction (NEVER ax.dsl.nonzero on verify path!).
    expert_ids, active_count = _compact_active_indices(activity, max_k=min(experts, rows * EXPERTS_PER_TOKEN))

    probs_flat = probs.reshape(-1)
    token_prob_base = ax.dsl.from_numpy(np.arange(rows, dtype=np.int32) * EXPERTS_PER_TOKEN)

    def prepare_expert(idx_tensor):
        return _prepare_verify_expert_state(expert_ids, idx_tensor, expert_gate_up, expert_gate_up_scale, gate_columns)

    def consume_expert(index, out, current_id, prefetched_gate, prefetched_scales, *, has_next: bool):
        return _consume_verify_expert(
            index, out, current_id, prefetched_gate, prefetched_scales,
            has_next=has_next, rows=rows, core=core, x=x, slot_map=slot_map,
            probs_flat=probs_flat, token_prob_base=token_prob_base,
            expert_gate_up=expert_gate_up, expert_down=expert_down,
            down_scale_flat=down_scale_flat, gate_columns=gate_columns,
            inner=inner, outputs=outputs, intermediate=intermediate,
            scale2=scale2, finish=finish, prefetch_fn=prepare_expert,
        )

    def pipeline_step(index, out, current_id, prefetched_gate, prefetched_scales):
        return consume_expert(index, out, current_id, prefetched_gate, prefetched_scales, has_next=True)

    def nonempty(n, out):
        last = ax.dsl.sub(n, one_i32, output_dtype=ax.int32)
        first_state = prepare_expert(zero_i32)
        out, *tail_state = ax.dsl.range(
            scalar(0, ax.int32), zero_i32, last, one_i32,
            pipeline_step, out, *first_state,
        )
        (out,) = consume_expert(zero_i32, out, *tail_state, has_next=False)
        return n, out, *finish_outputs

    def empty(n, out):
        if finish is not None:
            finish()
        return n, out, *finish_outputs

    _, total, *_ = ax.dsl.if_op(active_count, None, nonempty, empty, active_count, accumulator)
    return total
