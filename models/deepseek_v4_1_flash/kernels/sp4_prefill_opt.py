"""Wave-8/10 SP4 (2x256 tokens/chip) Replicated 64-Head Prefill Helper Kernels.

Provides the minimal, flat building blocks for Sequence-Parallel 4 (SP4) Macro-Prefill:
  1. `sp4_kv_append_c4`: Wave-10 Lite mode eliminates 100% of
     wasted `residual_out` DDR writes (-10.5 MB/call), `hc` matmul, and 20-iter Sinkhorn,
     and slices SWA halo projection strictly to the trailing 128 rows (`[128..255]`).
  2. `sp4_mhc_ffn_prep_c4`: runs mHC FFN pre-mix + RMSNorm on each rank's 512 tokens.

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 modifications to upstream ax-kernels).
"""
from __future__ import annotations

import axnn.dsl as ax
from ax_kernels.utils import rmsnorm, token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import begin_branch, mix_streams, publish, read_rows, value
from models.deepseek_v4_1_flash.kernels.attention_batched_opt import (
    _append_source_batched,
    _update_window_batched,
)
from models.deepseek_v4_1_flash.kernels.attention_opt import _distributed_projection_pipelined


def _begin_branch_input_only(
    residual,
    incoming_pre,
    norm,
    normalized,
    *,
    previous_ro,
    row_offset: int = 0,
):
    """Compute RMSNorm(fold(mix(residual))) into SHARED_OCM `normalized` with 0 residual_out write and 0 Sinkhorn."""
    rows = normalized.shape[0]
    owner = token_slice(ax.program_id(0), ax.num_programs(0), rows)
    norm_w = value(norm)
    for begin in range(owner.start, owner.stop, 32):
        end = min(begin + 32, owner.stop)
        src_sl = slice(row_offset + begin, row_offset + end)
        dst_sl = slice(begin, end)
        branch, prev_post, prev_comb, _ = previous_ro
        r = read_rows(residual, src_sl, None)
        if branch is not None:
            n_r, st_r, hid_r = r.shape
            y = read_rows(branch, src_sl, None)
            weights = read_rows(prev_comb, src_sl, None).reshape(n_r, st_r, st_r, 1)
            scale = read_rows(prev_post, src_sl, None).reshape(n_r, st_r, 1)
            for first in range(0, hid_r, 256):
                cols = slice(first, min(first + 256, hid_r))
                mix_streams(r[:, :, cols], y[:, cols], scale, weights, r=r[:, :, cols])
        if incoming_pre is None:
            x = r[:, 0, :]
        else:
            w = read_rows(incoming_pre, src_sl, None).reshape(-1, 4, 1)
            x = ax.dsl.sum(ax.dsl.mul(r, w, output_dtype=ax.fp32), dim=1, output_dtype=ax.bf16)
        rmsnorm(x, norm_w, eps=1e-20, r=normalized[dst_sl])
    publish(normalized)


def _project_and_write_swa_slice(
    layer_input, wkv, skv, nkv, cos, sin, swa_write_dest, swa, swa_scale, *, g_off: int, core: int
):
    """Project `layer_input` slice -> SWA KV and scatter into ring slots starting at `g_off`."""
    swa_rows, dim = layer_input.shape[0], wkv.shape[0]
    swa_owner = token_slice(core, 4, swa_rows)
    raw_window = ax.dsl.create_tensor((swa_rows, dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    _distributed_projection_pipelined(layer_input, wkv, skv, raw_window, "sp4_swa_kv", slab=256)
    publish(raw_window)
    _update_window_batched(
        raw_window, nkv,
        value(cos[g_off + swa_owner.start : g_off + swa_owner.stop]),
        value(sin[g_off + swa_owner.start : g_off + swa_owner.stop]),
        swa_write_dest[g_off:] if g_off > 0 else swa_write_dest,
        swa_owner, swa, swa_scale,
    )


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def sp4_kv_append_c4(
    residual, incoming_pre, cos, sin, swa_write_dest,
    pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
    hc, hc_scale, base, gain, norm, wkv, skv, nkv,
    wc, sc, wg, sg, nc, wk, sk, nk,
    swa, swa_scale, main, main_scale, index, index_scale,
    next_pre, post, comb, prev_branch, prev_post, prev_comb, residual_out,
    *, mode: str = "swa", ratio: int = 0, carry_pool=None, verify_carry=None,
):
    """Lightweight SP4 KV pre-pass (`T=256`): writes trailing-128 SWA halo + full/publish main/index."""
    rows, _, hidden = residual.shape
    core = ax.program_id(0)
    is_src = mode in ("full", "publish")
    row_off = 0 if (is_src or rows <= 128) else (rows - 128)
    eff_rows = rows - row_off
    layer_input = ax.dsl.create_tensor((eff_rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    _begin_branch_input_only(
        residual, incoming_pre, norm, layer_input,
        previous_ro=(prev_branch, prev_post, prev_comb, None), row_offset=row_off,
    )
    if is_src:
        _append_source_batched(
            layer_input, pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
            wc, sc, wg, sg, nc, wk, sk, nk, main, main_scale, index, index_scale, ratio,
            carry_pool=carry_pool, verify_carry=verify_carry, shard_projection=True,
        )
    if swa is not None:
        swa_off = 0 if (eff_rows <= 128) else (eff_rows - 128)
        swa_in = layer_input if swa_off == 0 else layer_input[swa_off:]
        _project_and_write_swa_slice(
            swa_in, wkv, skv, nkv, cos, sin, swa_write_dest, swa, swa_scale,
            g_off=row_off + swa_off, core=core,
        )
    return (swa, swa_scale, main, main_scale, index, index_scale) if is_src else (swa, swa_scale)


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def sp4_mhc_ffn_prep_c4(
    residual,
    incoming_pre,
    hc,
    hc_scale,
    base,
    gain,
    norm,
    prev_branch,
    prev_post,
    prev_comb,
    residual_out,
    mid_x_out,
    next_pre,
    post,
    comb,
):
    """Compute FFN mHC pre-mix + RMSNorm on rank's local 512 tokens -> mid_x_out[512, 5120] BF16."""
    rows, _, hidden = residual.shape
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    previous = (prev_branch, prev_post, prev_comb, residual_out)

    layer_input = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    begin_branch(
        residual, incoming_pre, hc, hc_scale, base, gain, norm,
        layer_input, next_pre, post, comb, previous=previous,
    )
    publish(layer_input)
    ax.dsl.store(layer_input[owner], r=mid_x_out[owner])
    return residual_out, mid_x_out, next_pre, post, comb


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def sp4_emb_bcast4_c4(emb_in, residual_out):
    """Broadcast local rank emb_in[512, 5120] BF16 -> residual_out[512, 4, 5120] BF16 on-chip (4x less PCIe!)."""
    rows, hidden = emb_in.shape
    core = ax.program_id(0)
    owner = token_slice(core, 4, rows)
    for r0 in range(owner.start, owner.stop, 32):
        r1 = min(r0 + 32, owner.stop)
        x = ax.dsl.load(emb_in[r0:r1])
        x4 = ax.dsl.expand(x.reshape(r1 - r0, 1, hidden), shape=(r1 - r0, 4, hidden))
        ax.dsl.store(x4, r=residual_out[r0:r1])
    return residual_out
