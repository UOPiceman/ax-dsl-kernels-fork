#!/usr/bin/env python3
"""CRUN check: valid_tokens masking + EP4 3-stage vs EP4 fused-gate-up on T=8."""
import json, os, sys
from pathlib import Path
os.environ["RUN_MODE"] = "CRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.models.bank_access import gather_rows, load_tile
from kernels.moe_v2_hw_safe import _prefill_moe

ax.init(chip_num=1)
E, H, I, K = 256, 2048, 512, 8
TRACE = Path(os.environ.get("CRUN_TRACE_PATH", Path.home() / "output" / "simulator_cycle_trace.json"))

def read_us():
    d = json.loads(TRACE.read_text())
    evs = d["traceEvents"] if isinstance(d, dict) and "traceEvents" in d else (list(d.values()) if isinstance(d, dict) else d)
    return max((e["ts"] + e.get("dur", 0) for e in evs if isinstance(e, dict) and "ts" in e), default=0)

def _ep4_fused_gu(normed, token_map, weight_map, accumulated, w_gate, w_scale_gate, w_scale2_gate,
                  w_down, w_scale_down, w_scale2_down, output_ax, core, cores, banks=None):
    tokens = token_map.shape[1]
    experts, hidden, intermediate = w_down.shape
    hidden_width = hidden // cores
    hs = slice(core * hidden_width, (core + 1) * hidden_width)
    local_x = ax.dsl.create_tensor((tokens, hidden), ax.bf16)
    ax.dsl.move(normed, r=local_x)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    four = ax.dsl.full((1,), ax.int32, 4)
    four_f32 = ax.dsl.full((1,), ax.fp32, 4.0)
    core_const = ax.dsl.full((1,), ax.int32, core)
    unit_scale = ax.dsl.full((1,), ax.fp32, 1.0)
    wave_idx = ax.dsl.zeros((1,), ax.int32)

    counts = ax.dsl.sum(token_map, dim=1, output_dtype=ax.int32)
    active_ids, active_count = ax.dsl.nonzero(counts)
    active_i32 = ax.dsl.add(active_count, zero, output_dtype=ax.int32)
    last_valid = ax.dsl.sub(active_i32, one, output_dtype=ax.int32)
    n_waves = ax.dsl.cast(ax.dsl.floor(ax.dsl.div(ax.dsl.add(active_count, ax.dsl.full((1,), ax.fp32, 3.0), output_dtype=ax.fp32), four_f32, output_dtype=ax.fp32)), dtype=ax.int32)
    main_waves = ax.dsl.sub(n_waves, one, output_dtype=ax.int32)
    local_acc = ax.dsl.expand(ax.dsl.zeros((1,), ax.fp32), shape=(tokens, hidden))

    gu_w = ax.dsl.create_tensor((2 * intermediate, hidden), w_gate.dtype)
    gu_s = ax.dsl.create_tensor((2 * intermediate, w_scale_gate.shape[-1]), w_scale_gate.dtype)
    down_w = ax.dsl.create_tensor((hidden, intermediate), w_down.dtype)
    down_s = ax.dsl.create_tensor((hidden, w_scale_down.shape[-1]), w_scale_down.dtype)

    exp0 = gather_rows(active_ids, core_const, dim=0, banks=banks).reshape(1)
    load_tile(w_gate, index=exp0, r=gu_w, banks=banks)
    load_tile(w_scale_gate, index=exp0, r=gu_s, banks=banks)

    def _run_wave(wave, acc, gw_buf, gs_buf, prefetch_next: bool):
        idx = ax.dsl.add(ax.dsl.mul(wave, four, output_dtype=ax.int32), core_const, output_dtype=ax.int32)
        rem = ax.dsl.sub(active_i32, idx, output_dtype=ax.int32)
        valid_f = ax.dsl.cast(ax.dsl.minimum(ax.dsl.maximum(rem, zero), one), dtype=ax.bf16)
        safe_idx = ax.dsl.minimum(idx, last_valid)
        expert = gather_rows(active_ids, safe_idx, dim=0, banks=banks).reshape(1)
        w_row = ax.dsl.mul(gather_rows(weight_map, expert, dim=0, banks=banks).reshape(tokens, 1), valid_f, output_dtype=ax.bf16)
        gate_s2 = gather_rows(w_scale2_gate, expert, dim=0, banks=banks).reshape(1, 2, 1)
        down_s2 = gather_rows(w_scale2_down, expert, dim=0, banks=banks).reshape(1)

        # Stage 1: DMA down slab while computing fused gate+up matmul!
        load_tile(w_down, index=expert, r=down_w, banks=banks)
        load_tile(w_scale_down, index=expert, r=down_s, banks=banks)
        gu_proj = ax.dsl.matmul(local_x, gw_buf, w_scale=gs_buf, w_scale2=unit_scale, transposed=True, output_dtype=ax.fp32).reshape(tokens, 2, intermediate)
        gu_proj = ax.dsl.mul(gu_proj, gate_s2, output_dtype=ax.bf16)
        act = ax.dsl.mul(ax.dsl.silu(gu_proj[:, :1, :].reshape(tokens, intermediate)), gu_proj[:, 1:, :].reshape(tokens, intermediate), output_dtype=ax.bf16)

        # Stage 2: DMA next fused gate+up while computing down!
        if prefetch_next:
            next_idx = ax.dsl.minimum(ax.dsl.add(idx, four, output_dtype=ax.int32), last_valid)
            next_exp = gather_rows(active_ids, next_idx, dim=0, banks=banks).reshape(1)
            load_tile(w_gate, index=next_exp, r=gw_buf, banks=banks)
            load_tile(w_scale_gate, index=next_exp, r=gs_buf, banks=banks)
        dout = ax.dsl.matmul(act, down_w, w_scale=down_s, w_scale2=down_s2, transposed=True, output_dtype=ax.bf16)
        dout = ax.dsl.mul(dout, w_row, output_dtype=ax.bf16)
        acc = ax.dsl.add(acc, dout, output_dtype=ax.fp32, r=acc)
        return (acc, gw_buf, gs_buf)

    local_acc, gu_w, gu_s = ax.dsl.range(wave_idx, zero, main_waves, one, lambda w, a, g, s: _run_wave(w, a, g, s, True), local_acc, gu_w, gu_s, unroll_factor=1)
    local_acc, _, _ = _run_wave(main_waves, local_acc, gu_w, gu_s, False)

    reduce_buf = ax.dsl.create_tensor((cores, tokens, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    ax.dsl.cast(local_acc, dtype=ax.bf16, r=reduce_buf[core : core + 1].reshape(tokens, hidden))
    axd.pub(reduce_buf); axd.sub(reduce_buf)
    s01 = ax.dsl.add(reduce_buf[0:1, :, hs].reshape(tokens, hidden_width), reduce_buf[1:2, :, hs].reshape(tokens, hidden_width), output_dtype=ax.fp32)
    s23 = ax.dsl.add(reduce_buf[2:3, :, hs].reshape(tokens, hidden_width), reduce_buf[3:4, :, hs].reshape(tokens, hidden_width), output_dtype=ax.fp32)
    final_shard = ax.dsl.add(accumulated[:tokens], ax.dsl.add(s01, s23, output_dtype=ax.bf16), output_dtype=ax.bf16)
    ax.dsl.store(final_shard, r=output_ax[:, hs])
    return output_ax

torch.manual_seed(7)
def nv4(shape):
    w = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    s = (torch.rand(*shape[:-1], shape[-1] // 16) * 0.4 + 0.2).to(torch.float8_e4m3fn)
    return w, s

w_gate, ws_gate = nv4((E, 2 * I, H)); ws2_gate = torch.full((E, 2), 0.05, dtype=torch.float32)
w_down, ws_down = nv4((E, H, I)); ws2_down = torch.full((E,), 0.05, dtype=torch.float32)
w_sg, ws_sg = nv4((I, H)); ws2_sg = torch.full((1,), 0.05, dtype=torch.float32)
w_su, ws_su = nv4((I, H)); ws2_su = torch.full((1,), 0.05, dtype=torch.float32)
w_sd, ws_sd = nv4((H, I)); ws2_sd = torch.full((1,), 0.05, dtype=torch.float32)
w_route = (torch.randn((E, H)) * 0.3).to(torch.bfloat16)
ws_route = torch.ones((E, 1), dtype=torch.float32); ws2_route = torch.ones((1,), dtype=torch.float32)
shared_g = (torch.randn((1, H)) * 0.1).to(torch.bfloat16); in_norm = torch.ones((H,), dtype=torch.bfloat16)

@ax.builder(run_mode="CRUN")
def k_fused(x, in_norm, w_route, ws_route, ws2_route, shared_g, w_sg, ws_sg, ws2_sg, w_su, ws_su, ws2_su, w_sd, ws_sd, ws2_sd, w_gate, ws_gate, ws2_gate, w_down, ws_down, ws2_down, out):
    import kernels.moe_v2_hw_safe as mv
    orig = mv._verify_routed_experts_ep4
    mv._verify_routed_experts_ep4 = _ep4_fused_gu
    try:
        _prefill_moe(x, shared_g, w_sg, ws_sg, ws2_sg, w_su, ws_su, ws2_su, w_sd, ws_sd, ws2_sd, w_route, ws_route, ws2_route, w_gate, ws_gate, ws2_gate, w_down, ws_down, ws2_down, K, E, True, out, 128, input_norm_w=in_norm, norm_eps=1e-6, add_residual=True)
    finally:
        mv._verify_routed_experts_ep4 = orig
    return out

@ax.builder(run_mode="CRUN")
def k_orig(x, in_norm, w_route, ws_route, ws2_route, shared_g, w_sg, ws_sg, ws2_sg, w_su, ws_su, ws2_su, w_sd, ws_sd, ws2_sd, w_gate, ws_gate, ws2_gate, w_down, ws_down, ws2_down, out):
    _prefill_moe(x, shared_g, w_sg, ws_sg, ws2_sg, w_su, ws_su, ws2_su, w_sd, ws_sd, ws2_sd, w_route, ws_route, ws2_route, w_gate, ws_gate, ws2_gate, w_down, ws_down, ws2_down, K, E, True, out, 128, input_norm_w=in_norm, norm_eps=1e-6, add_residual=True)
    return out

for T in (8, 16):
    x = (torch.randn((T, H)) * 0.5).to(torch.bfloat16)
    o1 = torch.zeros((T, H), dtype=torch.bfloat16)
    o2 = torch.zeros((T, H), dtype=torch.bfloat16)
    k_orig[4, 4](x, in_norm, w_route, ws_route, ws2_route, shared_g, w_sg, ws_sg, ws2_sg, w_su, ws_su, ws2_su, w_sd, ws_sd, ws2_sd, w_gate, ws_gate, ws2_gate, w_down, ws_down, ws2_down, o1)
    u1 = read_us()
    k_fused[4, 4](x, in_norm, w_route, ws_route, ws2_route, shared_g, w_sg, ws_sg, ws2_sg, w_su, ws_su, ws2_su, w_sd, ws_sd, ws2_sd, w_gate, ws_gate, ws2_gate, w_down, ws_down, ws2_down, o2)
    u2 = read_us()
    print(f"T={T:2d}: ep4_3stage={u1:.0f} us  ep4_fused_gu={u2:.0f} us  diff={(o1.float()-o2.float()).abs().max().item():.5f}", flush=True)
