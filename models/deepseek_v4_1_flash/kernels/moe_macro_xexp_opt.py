"""P1 Wave-8: Lockstep 4-Core Cross-Expert T=2048 Macro-Prefill MoE (TP4-MoE-v2).

Two-phase lockstep cross-expert design fitting 100% in AX8860 OCM (0 B extra weight/DDR CMM):
  Phase 1 (Cross-Expert Gate+Up): each core c processes its own job (4*r + c) with FULL inter=576
    into SHARED_OCM mid_all[c, lanes, 576] (NO publish(input_rows)!).
  Sync: 1 publish per 4 jobs (8x fewer barriers than single-expert 4-core slicing!).
  Phase 2 (Column-Parallel Down): each core c owns outputs=token_slice(c, 4, 5120) (1280 cols)
    and multiplies mid_all[0..3] against down_weights[e_k, outputs] directly into private OCM
    accumulator[rows+1, 1280] via OCM-resident index_add (0 DDR scatter, 0 final reduction!).
"""
from __future__ import annotations

import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar, value
from ax_kernels.deepseek_v4_1_flash_c4.moe_ops import activated, select_experts
from models.deepseek_v4_1_flash.kernels import linear_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import SHARED_EXPERT_CHUNK, scale_group_of


def route_and_init_accumulator_no_mhc(
    x,
    valid,
    router,
    router_scale,
    bias,
    shared_down_weights,
    columns,
    *,
    router_bf16,
):
    """P0 SP4: Router + Shared Expert on pre-normed mid_x [rows, 5120] (ZERO mHC compute!)."""
    rows = x.shape[0]
    width = columns.stop - columns.start
    ids = ax.dsl.create_tensor((rows, 6), ax.int32, ax.MemoryType.SHARED_OCM)
    probs = ax.dsl.create_tensor((rows * 6,), ax.fp32, ax.MemoryType.SHARED_OCM).reshape(rows, 6)
    accumulator = ax.dsl.create_tensor((rows + 1, width), ax.bf16, name="token_acc")
    core = ax.program_id(0)
    chunk = min(rows, SHARED_EXPERT_CHUNK)
    owned = token_slice(core, 4, chunk)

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
        chunk_input = ax.dsl.load(x[sl])
        if start == 0:
            w_full, sc_full = (value(bank[core : core + 1]).reshape(*bank.shape[1:]) for bank in (router, router_scale))
        blocks, channels, step = w_full.shape
        logits = linear_opt.linear(
            chunk_input,
            router_bf16[router_cols, :],
            None,
            "router_bf16_sp4",
            output_dtype=ax.fp32,
            ic_tile_size=1024,
            prefetch_weights=True,
        )
        sh_offset = 0 if channels == 2 * ns else router_channels
        sh_ch = channels - sh_offset
        sh_fused = ax.dsl.create_tensor((chunk, sh_ch), ax.fp32)
        for k in range(blocks):
            linear_opt.linear(
                chunk_input[:, k * step : (k + 1) * step],
                w_full[k : k + 1, sh_offset:].reshape(sh_ch, step),
                sc_full[k : k + 1, sh_offset:].reshape(sh_ch, step // scale_group_of(sc_full)),
                "shared_gate_up_sp4",
                output_dtype=ax.fp32,
                r=sh_fused,
                output_add_assign=k > 0,
            )
        gate_up = ax.dsl.cast(sh_fused, dtype=ax.bf16)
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
        linear_opt.linear(
            middle[sl],
            *shared_down_weights,
            "shared_down_sp4",
            oc_tile_size=256,
            output_dtype=ax.bf16,
            r=accumulator[sl],
        )
    publish(ids, probs)
    return ids, probs, accumulator
