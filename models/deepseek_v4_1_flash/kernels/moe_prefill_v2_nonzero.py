"""DDR-Accumulate MoE Prefill Kernel (v2 + Native ax.dsl.nonzero) for DeepSeek-V4.1-Flash (4xAX8860, NVFP4).

Provides the canonical `moe_mega_prefill_v2_nonzero` AOT entry point (binding `moe_partial`
for runtime SET_IMM/SIG_IMM ABI compatibility) on top of the unified native-nonzero
DDR-accumulate implementation in `moe_prefill_v2_opt.py`.
"""

from __future__ import annotations

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from .mega_nvfp4.common_nvfp4 import ring_all_gather, ring_reduce_scatter
from .moe_prefill_v2_opt import moe_experts_prefill_v2

# Re-export unified native-nonzero compute kernel under its canonical entry name.
moe_experts_prefill_v2_nonzero = moe_experts_prefill_v2


@ax.builder(run_mode=ax.RunMode.CRUN)
def moe_mega_prefill_v2_nonzero(
    moe_x, moe_i32,
    shared_gate_up, shared_gate_up_scale, shared_down, shared_down_scale,
    expert_gate_up, expert_gate_up_scale, expert_down, expert_down_scale,
    moe_partial, sync_buf,
    v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1, v2_cw_2, v2_ccw_2,
    rank, local_rows, hidden, sig_base=1,
):
    """Fused 4-chip EP4 Prefill MoE v2 + Native Nonzero (T=4096): AG2 -> moe_experts_prefill_v2_nonzero -> RS2.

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
    moe_experts_prefill_v2_nonzero.func(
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
