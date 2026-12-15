"""Optimized 4-chip EP4 MoE kernel in ax-dsl-kernels for 1/4/8-concurrency serving.

Reuses routed(), route_and_init_accumulator(), verify_mhc_input(), verify_projection(),
activated(), bucket_routes(), expert_slot_map(), load_panel() unmodified from
npu-codebase (ax_kernels.deepseek_v4_1_flash_c4), while adding RBA-validated optimizations:
  1. Multi-concurrency merged verify batches: rows in (4, 8, 16, 20, 24, 32, 40)
     - B=1: T=4 / 8
     - B=4: T=16 (4 x DSpark-4), T=20 (4 x native DSpark-5)
     - B=8: T=8 (8 x Plain-1), T=16 (8 x DSpark-2), T=24 (8 x DSpark-3),
            T=32 (8 x DSpark-4), T=40 (8 x native DSpark-5)
  2. `opt_k_prefetch` / `opt_lanes16` (RBA-falsified as default -> default False).
  3. `opt_prune_ratio`: Dynamic Top-K Expert Pruning (default 0.0 -> opt-in).
  4. `router_bf16`: Precision-preserving native BF16 router (`ffn.gate.weight`) + raw
     FP32 `ffn.gate.bias` + raw BF16 `ffn_norm.weight`. Eliminates the 21-26% top-6
     expert routing flips caused by upstream MXFP4 router quantization, lifting MoE
     cosine similarity vs official `model.py` from 0.86-0.90 to >0.991 at ~0 us cost.
  5. `top_k`: Supports both main backbone (`top_k=6`, 384 experts -> 96/chip) and
     DSpark draft `mtp.0..2` (`top_k=3`, 128 experts -> 32/chip).
  6. enable_cache=True so compiled binaries are reused across launches.
"""

from __future__ import annotations

import numpy as np
import torch
import axnn.dsl as ax
from ax_kernels.utils import token_slice

from ax_kernels.deepseek_v4_1_flash_c4.common import mhc_post_comb, mhc_pre, publish, residual_tile, scalar, value
from ax_kernels.deepseek_v4_1_flash_c4.linear import linear
from ax_kernels.deepseek_v4_1_flash_c4.moe import routed
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import (
    activated,
    bucket_routes,
    expert_slot_map,
    load_panel,
    prefill_mhc_input,
    prefill_mhc_logits,
    route_and_init_accumulator,
    select_experts,
    verify_mhc_input,
    verify_projection,
)
from ax_kernels.utils import rmsnorm
from ax_kernels.deepseek_v4_1_flash_c4.workload import MOE_ROWS, SHARED_EXPERT_CHUNK
from .collectives_c4 import dual_ring_all_gather_bf16

MOE_VERIFY_LENGTHS_OPT = (4, 8, 12, 16, 20, 24, 32, 40)
MOE_SHORT_PREFILL_ROWS = (64, 128, 256, 512)


def _verify_mhc_input_bf16(residual, incoming_pre, hc, base, gain, norm, next_pre, owned, previous):
    """Exact mirror of c4 verify_mhc_input using native BF16 hc_ffn_fn (hc_scale=None -> 0 MXFP4/MXFP8 quant)."""
    rows, streams, hidden = residual.shape
    local_rows = owned.stop - owned.start
    residual_rows = residual_tile(residual, owned, previous)
    x = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    weighted = ax.dsl.mul(
        residual_rows, value(incoming_pre[owned]).reshape(local_rows, streams, 1), output_dtype=ax.fp32
    )
    rmsnorm(ax.dsl.sum(weighted, dim=1, output_dtype=ax.bf16), value(norm), eps=1e-20, r=x[owned])
    publish(x)
    post = ax.dsl.create_tensor((local_rows, streams), ax.fp32)
    comb = ax.dsl.create_tensor((local_rows, streams, streams), ax.fp32)

    def finish():
        flat = residual_rows.reshape(local_rows, streams * hidden)
        mix = linear(flat, hc, None, "hc_ffn_bf16", output_dtype=ax.fp32, ic_tile_size=5120, prefetch_weights=True)
        b, g = value(base), value(gain)
        pre, logits = mhc_pre(mix, flat, b, g)
        mhc_post_comb(logits, b, g, post_out=post, comb_out=comb)
        ax.dsl.store(pre, r=next_pre[owned])

    return x, post, comb, finish


def _route_and_init_accumulator_verify_opt(
    x,
    valid,
    router,
    router_scale,
    bias,
    shared_down_weights,
    columns,
    *,
    top_k: int = 6,
    router_bf16=None,
):
    """Verify-mode routing + shared-expert accumulator seeding with optional native BF16 router & general top_k."""
    rows = x.shape[0]
    width = columns.stop - columns.start
    ids = ax.dsl.create_tensor((rows, top_k), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor((rows * top_k,), ax.fp32, ax.MemoryType.SHARED_OCM).reshape(rows, top_k)
    accumulator = ax.dsl.create_tensor((rows + 1, width), ax.bf16, name="token_acc")
    core = ax.program_id(0)
    owned = token_slice(core, 4, rows)
    ax.dsl.expand(scalar(0, ax.bf16), shape=accumulator[rows:].shape, r=accumulator[rows:])

    bias_v = value(bias)
    shared_width = shared_down_weights[0].shape[1]
    router_cols = token_slice(core, 4, bias_v.shape[0])
    router_channels = router_cols.stop - router_cols.start
    shared_cols = token_slice(core, 4, shared_width)
    ns = shared_cols.stop - shared_cols.start
    middle = ax.dsl.create_tensor((rows, shared_width), ax.bf16, ax.MemoryType.SHARED_OCM)

    w_full, sc_full = (value(bank[core : core + 1]).reshape(*bank.shape[1:]) for bank in (router, router_scale))
    shared_down_v = tuple(value(t) for t in shared_down_weights)
    blocks, channels, step = w_full.shape

    if router_bf16 is not None:
        # 1. Native BF16 router projection (zero MXFP4 quantization -> preserves exact model.py top-K selection).
        logits = linear(
            x,
            router_bf16[router_cols, :],
            None,
            "router_bf16",
            output_dtype=ax.fp32,
            ic_tile_size=1024,
            prefetch_weights=True,
        )
        # 2. Shared Gate/Up accepts EITHER pure shared_gate_up (2*ns rows, e.g. native MXFP8)
        #    OR legacy fused router_shared_gate_up (skipping discarded MXFP4 router rows).
        sh_offset = 0 if channels == 2 * ns else router_channels
        sh_ch = channels - sh_offset
        sh_fused = ax.dsl.create_tensor((rows, sh_ch), ax.fp32)
        for k in range(blocks):
            linear(
                x[:, k * step : (k + 1) * step],
                w_full[k : k + 1, sh_offset:].reshape(sh_ch, step),
                sc_full[k : k + 1, sh_offset:].reshape(sh_ch, step // 32),
                "shared_gate_up_only",
                output_dtype=ax.fp32,
                r=sh_fused,
                output_add_assign=k > 0,
            )
        gate_up = ax.dsl.cast(sh_fused, dtype=ax.bf16)
    else:
        fused = ax.dsl.create_tensor((rows, channels), ax.fp32)
        for k in range(blocks):
            linear(
                x[:, k * step : (k + 1) * step],
                w_full[k : k + 1, :].reshape(channels, step),
                sc_full[k : k + 1, :].reshape(channels, step // 32),
                "router_shared_gate_up_topk",
                output_dtype=ax.fp32,
                r=fused,
                output_add_assign=k > 0,
            )
        logits = fused[:, :router_channels]
        gate_up = ax.dsl.cast(fused[:, router_channels:], dtype=ax.bf16)

    scores_sp = ax.dsl.create_tensor((rows, bias_v.shape[0]), ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.softplus(logits, r=scores_sp[:, router_cols])
    activated(gate_up[:, :ns], gate_up[:, ns:], r=middle[:, shared_cols])
    publish(scores_sp, middle)

    # Top-K expert selection on this core's owned token slice
    scores = ax.dsl.sqrt(scores_sp[owned])
    _, keys = ax.dsl.topk(scores + bias_v, k=top_k)
    weights = ax.dsl.gather(scores, keys, dim=1)
    weights = ax.dsl.div(weights, ax.dsl.sum(weights, dim=1, keepdim=True) + scalar(1e-20))
    ax.dsl.mul(weights, scalar(1.5), r=probs[owned])
    active = value(valid[owned]).reshape(-1, 1)
    one = scalar(1, ax.int32)
    keys = ax.dsl.mul(keys + one, active, output_dtype=ax.int32)
    ax.dsl.sub(keys, one, r=ids[owned])

    linear(
        middle,
        *shared_down_v,
        "shared_down_opt",
        oc_tile_size=256,
        output_dtype=ax.bf16,
        r=accumulator[:rows],
    )
    publish(ids, probs)
    return ids, probs, accumulator


def verify_projection_pipelined(x, expert, weights, columns, dest, *, first=None, prefetch_next=None):
    """K-block double-buffered projection: overlaps SDMA fetch of K-block b+1 with CONV on b."""
    _, blocks, _, width = weights[0].shape
    acc = ax.dsl.create_tensor(dest.shape, ax.fp32)
    cur = first if first is not None else load_panel(weights, expert, columns, block=0)
    next_slice_panel = None
    for block in range(blocks):
        w, scales = cur
        if block + 1 < blocks:
            cur = load_panel(weights, expert, columns, block=block + 1)
        elif prefetch_next is not None:
            next_slice_panel = prefetch_next()
        linear(
            x[:, block * width : (block + 1) * width],
            w,
            scales,
            "routed_verify",
            oc_tile_size=256,
            output_dtype=ax.fp32,
            output_add_assign=block > 0,
            r=acc,
        )
    ax.dsl.cast(acc, dtype=ax.bf16, r=dest)
    return next_slice_panel


def routed_batched_verify(
    x,
    ids,
    probs,
    gate_weights,
    down_weights,
    accumulator,
    rank,
    *,
    finish=None,
    finish_outputs=(),
    opt_k_prefetch: bool = False,
    opt_lanes16: bool = False,
    x_in_ddr: bool = False,
):
    """Multi-bucket verify & short-prefill traversal (rows in {16..40, 64, 128, 256, 512})."""
    rows, _ = x.shape
    experts, _, gate_up_width, _ = gate_weights[0].shape
    intermediate = gate_up_width // 2
    core = ax.program_id(0)
    inner = token_slice(core, 4, intermediate)
    outputs = token_slice(core, 4, x.shape[1])
    gate_columns = slice(2 * inner.start, 2 * inner.stop)

    one = scalar(1, ax.int32)
    lanes = 16 if (opt_lanes16 and rows >= 16) else 8
    lane_ids = ax.dsl.from_numpy(np.arange(lanes, dtype=np.int32))
    slot_map = expert_slot_map(ids, experts, first_expert=rank * experts)
    active_tags = ax.dsl.minimum(slot_map, scalar(1, ax.uint8))
    activity = ax.dsl.sum(active_tags, dim=1, output_dtype=ax.int32)

    buckets = ((rows + lanes - 1) // lanes + 7) // 8 * 8
    offsets = np.arange(buckets, dtype=np.int32) * lanes
    remaining = activity.reshape(experts, 1) - ax.dsl.from_numpy(offsets).reshape(1, buckets)
    jobs, active_count = ax.dsl.nonzero(ax.dsl.maximum(remaining, scalar(0, ax.int32)).reshape(-1))
    id_map = ax.dsl.from_numpy(np.repeat(np.arange(experts, dtype=np.int32), buckets))
    offset_map = ax.dsl.from_numpy(np.tile(offsets, experts))
    down_head = slice(outputs.start, min(outputs.start + 768, outputs.stop))

    def prepare_job(index):
        code = ax.dsl.index_select(jobs, index, dim=0)
        expert = ax.dsl.index_select(id_map, code, dim=0)
        offset = ax.dsl.index_select(offset_map, code, dim=0)
        gate = load_panel(gate_weights, expert, gate_columns, block=0)
        down = load_panel(down_weights, expert, down_head, block=0)
        return expert, offset, *gate, *down

    def compute_bucket(input_rows, prob, expert_id, out_indices, out, panel, next_index):
        width = inner.stop - inner.start
        gate_up = ax.dsl.create_tensor((lanes, 2 * width), ax.bf16)
        if opt_k_prefetch:
            verify_projection_pipelined(input_rows, expert_id, gate_weights, gate_columns, gate_up, first=panel[:2])
        else:
            verify_projection(input_rows, expert_id, gate_weights, gate_columns, gate_up, first=panel[:2])
        mid = ax.dsl.create_tensor((lanes, intermediate), ax.bf16, ax.MemoryType.SHARED_OCM)
        activated(gate_up[:, :width], gate_up[:, width:], prob, r=mid[:, inner])
        publish(mid)
        joined = ax.dsl.create_tensor(mid.shape, ax.bf16)
        ax.dsl.move(mid, r=joined)
        following = prepare_job(next_index) if next_index is not None else ()
        down = ax.dsl.create_tensor((lanes, outputs.stop - outputs.start), ax.bf16)
        down_spans = [
            (start, min(start + 768, down.shape[1]))
            for start in range(0, down.shape[1], 768)
        ]
        next_slice_first = panel[2:]
        for idx, (start, stop) in enumerate(down_spans):
            columns = slice(outputs.start + start, outputs.start + stop)
            if opt_k_prefetch:
                prefetch_cb = None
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
                first = panel[2:] if idx == 0 else None
                verify_projection(joined, expert_id, down_weights, columns, down[:, start:stop], first=first)
        ax.dsl.index_add(down, out_indices, dim=0, r=out)
        publish(mid)
        return following

    def job_body(index, out, *current):
        next_index = index + one if index is not None else None
        expert, offset, *panel = current
        if next_index is None and finish is not None:
            finish()
        lookup = ax.dsl.index_select(slot_map, expert, dim=0)[:, :rows].reshape(rows)
        token_ids, live = ax.dsl.nonzero(lookup)
        last = ax.dsl.sub(live, one, output_dtype=ax.int32)
        places = offset + lane_ids
        ix, prob, out_indices = bucket_routes(lookup, token_ids, last, places, probs)
        if x_in_ddr:
            input_rows = ax.dsl.create_tensor((lanes, x.shape[1]), ax.bf16, ax.MemoryType.SHARED_OCM)
            owned_l = token_slice(core, 4, lanes)
            ax.dsl.index_select(x, ix[owned_l], dim=0, r=input_rows[owned_l])
            publish(input_rows)
        else:
            input_rows = ax.dsl.index_select(x, ix, dim=0)
        following = compute_bucket(input_rows, prob, expert, out_indices, out, panel, next_index)
        return out, *following

    def nonempty(n, out):
        zero = scalar(0, ax.int32)
        last = ax.dsl.sub(n, one, output_dtype=ax.int32)
        first = prepare_job(zero)
        out, *panel = ax.dsl.range(scalar(0, ax.int32), zero, last, one, job_body, out, *first)
        (out,) = job_body(None, out, *panel)
        return n, out, *finish_outputs

    def empty(n, out):
        if finish is not None:
            finish()
        return n, out, *finish_outputs

    _, total, *_ = ax.dsl.if_op(active_count, None, nonempty, empty, active_count, accumulator)
    return total



def _route_and_init_accumulator_short_prefill(
    x,
    valid,
    router,
    router_scale,
    bias,
    shared_down_weights,
    columns,
    *,
    mhc,
    router_bf16,
):
    """Native short-prefill (64/128/256/512) routing + shared expert with BF16 router & mHC (no 2048 pad)."""
    rows = x.shape[0]
    width = columns.stop - columns.start
    ids = ax.dsl.create_tensor((rows, 6), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor((rows * 6,), ax.fp32, ax.MemoryType.SHARED_OCM).reshape(rows, 6)
    accumulator = ax.dsl.create_tensor((rows + 1, width), ax.bf16, name="token_acc")
    core = ax.program_id(0)
    chunk = min(rows, SHARED_EXPERT_CHUNK)
    owned = token_slice(core, 4, chunk)

    residual, incoming_pre, hc, hc_scale, base, gain, norm, next_pre, post, comb, previous = mhc
    base_v, gain_v, norm_v = value(base), value(gain), value(norm)
    depth = hc.shape[1]
    panels = [
        (
            k,
            value(hc[:, k : min(k + 2560, depth)]),
            value(hc_scale[:, k // 32 : min(k + 2560, depth) // 32]) if hc_scale is not None else None,
        )
        for k in range(0, depth, 2560)
    ]
    control_logits = ax.dsl.create_tensor((rows, 24), ax.fp32, ax.MemoryType.SHARED_OCM)

    bias_v = value(bias)
    shared_width = shared_down_weights[0].shape[1]
    router_cols = token_slice(core, 4, bias_v.shape[0])
    router_channels = router_cols.stop - router_cols.start
    shared_cols = token_slice(core, 4, shared_width)
    ns = shared_cols.stop - shared_cols.start
    middle = ax.dsl.create_tensor((rows, shared_width), ax.bf16, ax.MemoryType.SHARED_OCM)

    pending_routes = []
    for start in range(0, rows, chunk):
        sl = slice(start, start + chunk)
        token_rows = slice(start + owned.start, start + owned.stop)
        chunk_input, tiles = prefill_mhc_input(residual, incoming_pre, norm_v, x, sl, owned, previous)
        if start == 0:
            w_full, sc_full = (value(bank[core : core + 1]).reshape(*bank.shape[1:]) for bank in (router, router_scale))
        blocks, channels, step = w_full.shape
        logits = linear(
            chunk_input,
            router_bf16[router_cols, :],
            None,
            "router_bf16_sp",
            output_dtype=ax.fp32,
            ic_tile_size=1024,
            prefetch_weights=True,
        )
        sh_offset = 0 if channels == 2 * ns else router_channels
        sh_ch = channels - sh_offset
        sh_fused = ax.dsl.create_tensor((chunk, sh_ch), ax.fp32)
        for k in range(blocks):
            linear(
                chunk_input[:, k * step : (k + 1) * step],
                w_full[k : k + 1, sh_offset:].reshape(sh_ch, step),
                sc_full[k : k + 1, sh_offset:].reshape(sh_ch, step // 32),
                "shared_gate_up_sp",
                output_dtype=ax.fp32,
                r=sh_fused,
                output_add_assign=k > 0,
            )
        gate_up = ax.dsl.cast(sh_fused, dtype=ax.bf16)
        for tile, group in tiles:
            prefill_mhc_logits(tile, panels, control_logits[group])
        if len(pending_routes) == 2:
            select_experts(*pending_routes.pop(0))
        scores = ax.dsl.create_tensor((chunk, bias_v.shape[0]), ax.fp32, ax.MemoryType.SHARED_OCM)
        ax.dsl.softplus(logits, r=scores[:, router_cols])
        activated(gate_up[:, :ns], gate_up[:, ns:], r=middle[sl, shared_cols])
        if start + chunk >= rows:
            shared_down_weights = tuple(value(t) for t in shared_down_weights)
        publish(scores)
        pending_routes.append((scores[owned], bias_v, valid[token_rows], ids[token_rows], probs[token_rows]))

    for route in pending_routes:
        select_experts(*route)
    publish(middle)
    ax.dsl.expand(scalar(0, ax.bf16), shape=accumulator[rows:].shape, r=accumulator[rows:])
    for start in range(0, rows, chunk):
        sl = slice(start, start + chunk)
        linear(
            middle[sl],
            *shared_down_weights,
            "shared_down_sp",
            oc_tile_size=256,
            output_dtype=ax.bf16,
            r=accumulator[sl],
        )
        if start == 0:
            publish(control_logits)
            tokens = token_slice(core, 4, rows)
            for first in range(tokens.start, tokens.stop, 128):
                part = slice(first, min(first + 128, tokens.stop))
                c_logits = control_logits[part]
                pre, _ = mhc_pre(c_logits, None, base_v, gain_v)
                coef, mixing = mhc_post_comb(c_logits, base_v, gain_v)
                ax.dsl.store(coef, r=post[part])
                ax.dsl.store(mixing, r=comb[part])
                ax.dsl.store(pre, r=next_pre[part])
    publish(x)
    publish(ids, probs)
    return ids, probs, accumulator



def _remap_hot_expert_ids(ids, owner, rows: int, local_experts: int, rank: int, hot_expert_ids: tuple[int, ...], replica_world: int):
    """S2: Lossless multi-chip hot-expert ownership remapping -> local index in [0, local_experts + H) or -1."""
    r_loc = owner.stop - owner.start
    top_k = ids.shape[1]
    base_e = rank * local_experts
    id_loc = ax.dsl.create_tensor((r_loc, top_k), ax.int32)
    ax.dsl.move(ids[owner], r=id_loc)

    # Start with native local ownership: [base_e, base_e + local_experts) -> [0, local_experts), else -1
    rel = ax.dsl.sub(id_loc, scalar(base_e, ax.int32), output_dtype=ax.int32)
    ge0 = ax.dsl.cast(ax.dsl.clip(ax.dsl.add(rel, scalar(1, ax.int32), output_dtype=ax.int32), min=0, max=1), dtype=ax.uint8)
    lt_e = ax.dsl.cast(ax.dsl.clip(ax.dsl.sub(scalar(local_experts, ax.int32), rel, output_dtype=ax.int32), min=0, max=1), dtype=ax.uint8)
    is_home = ax.dsl.minimum(ge0, lt_e)
    mapped = ax.dsl.where(is_home, rel, scalar(-1, ax.int32))

    row_idx = ax.dsl.from_numpy(np.arange(owner.start, owner.stop, dtype=np.int32)).reshape(r_loc, 1)
    for h_idx, h_global in enumerate(hot_expert_ids):
        diff = ax.dsl.sub(id_loc, scalar(int(h_global), ax.int32), output_dtype=ax.int32)
        abs_diff = ax.dsl.maximum(diff, ax.dsl.mul(diff, scalar(-1, ax.int32), output_dtype=ax.int32), output_dtype=ax.int32)
        is_hot = ax.dsl.cast(
            ax.dsl.sub(scalar(1, ax.int32), ax.dsl.clip(abs_diff, min=0, max=1), output_dtype=ax.int32),
            dtype=ax.uint8,
        )
        # Deterministic per-token ownership across replica chips: (t + h_idx) % replica_world == rank
        owner_mask_np = np.array(
            [((t + h_idx) % replica_world) == rank for t in range(owner.start, owner.stop)], dtype=np.uint8
        ).reshape(r_loc, 1)
        owns_row = ax.dsl.from_numpy(owner_mask_np)
        assign_val = ax.dsl.where(owns_row, scalar(local_experts + h_idx, ax.int32), scalar(-1, ax.int32))
        mapped = ax.dsl.where(is_hot, assign_val, mapped)

    remapped = ax.dsl.create_tensor(ids.shape, ax.int32, ax.MemoryType.SHARED_OCM)
    ax.dsl.move(mapped, r=remapped[owner])
    publish(remapped)
    return remapped


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def moe_opt(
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
    opt_k_prefetch: bool = False,
    opt_lanes16: bool = False,
    opt_prune_ratio: float = 0.0,
    top_k: int = 6,
    router_bf16=None,
    hot_expert_ids: tuple[int, ...] = (),
    replica_world: int = 4,
    neulink_slots=None,
    neulink_left_sig=None,
    neulink_right_sig=None,
    chip_id: int = 0,
    card_size: int = 1,
):
    rows, streams, hidden = residual.shape
    cores = ax.num_programs(0)
    assert cores == 4
    verify = rows in MOE_VERIFY_LENGTHS_OPT
    short_prefill = rows in MOE_SHORT_PREFILL_ROWS
    core = ax.program_id(0)
    owner = token_slice(core, cores, rows)
    columns = token_slice(core, cores, hidden)
    gate_weights = (expert_gate_up, expert_gate_up_scale)
    down_weights = (expert_down, expert_down_scale)
    shared_down_weights = (shared_down[columns], shared_down_scale[columns])
    previous = prev_branch, prev_post, prev_comb, residual_out

    if verify:
        if hc_scale is None:
            x, local_post, local_comb, finish = _verify_mhc_input_bf16(
                residual, incoming_pre, hc, base, gain, norm, next_pre, owner, previous
            )
        else:
            x, local_post, local_comb, finish = verify_mhc_input(
                residual, incoming_pre, hc, hc_scale, base, gain, norm, next_pre, owner, previous
            )
        finish_outputs = (local_post, local_comb)
        mhc = None
    else:
        x = tmp_x
        mhc = (residual, incoming_pre, hc, hc_scale, base, gain, norm, next_pre, post, comb, previous)
        finish, finish_outputs = None, ()

    if top_k == 6 and router_bf16 is None:
        ids, probs, accumulator = route_and_init_accumulator(
            x, valid, router_shared_gate_up, router_shared_scale, bias, shared_down_weights, columns, mhc=mhc
        )
    elif short_prefill and top_k == 6 and router_bf16 is not None:
        ids, probs, accumulator = _route_and_init_accumulator_short_prefill(
            x,
            valid,
            router_shared_gate_up,
            router_shared_scale,
            bias,
            shared_down_weights,
            columns,
            mhc=mhc,
            router_bf16=router_bf16,
        )
    else:
        assert verify, "custom top_k / router_bf16 requires verify or short_prefill mode"
        ids, probs, accumulator = _route_and_init_accumulator_verify_opt(
            x,
            valid,
            router_shared_gate_up,
            router_shared_scale,
            bias,
            shared_down_weights,
            columns,
            top_k=top_k,
            router_bf16=router_bf16,
        )
    if opt_prune_ratio > 0.0 and verify and top_k == 6:
        r_loc = owner.stop - owner.start
        p_loc = ax.dsl.create_tensor((r_loc, 6), ax.fp32)
        id_loc = ax.dsl.create_tensor((r_loc, 6), ax.int32)
        ax.dsl.move(probs[owner], r=p_loc)
        ax.dsl.move(ids[owner], r=id_loc)
        p_max = ax.dsl.max(p_loc, dim=1).reshape(r_loc, 1)
        thresh = p_max * scalar(float(opt_prune_ratio), ax.fp32)
        min_keep = ax.dsl.from_numpy(np.array([[1, 1, 0, 0, 0, 0]], dtype=np.uint8))
        live_slot = ax.dsl.add(ax.dsl.clip(id_loc, min=-1, max=0), scalar(1, ax.int32), output_dtype=ax.uint8)
        above_u8 = ax.dsl.cast(
            ax.dsl.clip((p_loc - thresh) * scalar(1e6, ax.fp32) + scalar(1.0, ax.fp32), min=0.0, max=1.0),
            dtype=ax.uint8,
        )
        keep_mask = ax.dsl.minimum(ax.dsl.maximum(above_u8, min_keep), live_slot)
        p_kept = ax.dsl.where(keep_mask, p_loc, scalar(0.0, ax.fp32))
        p_norm = ax.dsl.div(p_kept, ax.dsl.sum(p_kept, dim=1, keepdim=True) + scalar(1e-20, ax.fp32))
        ax.dsl.mul(p_norm, scalar(1.5, ax.fp32), r=probs[owner])
        ax.dsl.where(keep_mask, id_loc, scalar(-1, ax.int32), r=ids[owner])
        publish(ids, probs)
    first_expert = None
    if hot_expert_ids:
        local_base_experts = expert_gate_up.shape[0] - len(hot_expert_ids)
        ids = _remap_hot_expert_ids(ids, owner, rows, local_base_experts, rank, hot_expert_ids, replica_world)
        first_expert = 0

    if (rows >= 16 and verify) or short_prefill:
        total = routed_batched_verify(
            x,
            ids,
            probs,
            gate_weights,
            down_weights,
            accumulator,
            rank,
            finish=finish,
            finish_outputs=finish_outputs,
            opt_k_prefetch=opt_k_prefetch,
            opt_lanes16=True if short_prefill else opt_lanes16,
            x_in_ddr=short_prefill,
        )
    else:
        total = routed(
            x, ids, probs, gate_weights, down_weights, accumulator, rank,
            finish=finish, finish_outputs=finish_outputs,
        )

    if neulink_slots is not None and card_size > 1:
        # S0: True Route-K in-graph NeuLink dual-ring AllReduce (0 standalone AXCCL calls)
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
        acc = ax.dsl.cast(ax.dsl.load(slot_views[0]).reshape(rows, columns.stop - columns.start), dtype=ax.fp32)
        for c in range(1, card_size):
            acc = ax.dsl.add(
                acc,
                ax.dsl.cast(ax.dsl.load(slot_views[c]).reshape(rows, columns.stop - columns.start), dtype=ax.fp32),
                output_dtype=ax.fp32,
            )
        ax.dsl.store(ax.dsl.cast(acc, dtype=ax.bf16), r=partial[:, columns])
    else:
        ax.dsl.store(total[:rows], r=partial[:, columns])

    if verify:
        ax.dsl.store(local_post, r=post[owner])
        ax.dsl.store(local_comb, r=comb[owner])
    return partial, next_pre, post, comb
