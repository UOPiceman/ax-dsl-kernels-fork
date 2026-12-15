"""OC-4 / TP4 core-sharded Engram projection & signed-sqrt gated residual kernels for AX8860."""

from __future__ import annotations

import torch
import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish
from ax_kernels.deepseek_v4_1_flash_c4.linear import linear

ENGRAM_FEATURES = 24
ENGRAM_HEAD_DIM = 256
ENGRAM_IN_DIM = ENGRAM_FEATURES * ENGRAM_HEAD_DIM  # 6144
STREAM_COUNT = 4
CORE_COUNT = 4
ENGRAM_GATE_CLAMP = 1e-6
ENGRAM_RMS_EPS = 1e-20


def pack_engram_wkv_oc4(wkv_fp32: torch.Tensor):
    """Pack [5*D, K] FP32 WKV into core-sharded [4, 5*(D/4), K/2] MXFP4 + [4, 5*(D/4), K/32] E8M0."""
    from ax_kernels.deepseek_v4_1_flash_c4.weights import pack_mxfp4

    total_out, in_dim = wkv_fp32.shape
    per_core_d = total_out // ((STREAM_COUNT + 1) * CORE_COUNT)
    sharded = (
        wkv_fp32.reshape(STREAM_COUNT + 1, CORE_COUNT, per_core_d, in_dim)
        .permute(1, 0, 2, 3)
        .contiguous()
        .reshape(CORE_COUNT * (STREAM_COUNT + 1) * per_core_d, in_dim)
    )
    packed_w, packed_s = pack_mxfp4(sharded)
    rows_per_core = (STREAM_COUNT + 1) * per_core_d
    return (
        packed_w.reshape(CORE_COUNT, rows_per_core, in_dim // 2),
        packed_s.reshape(CORE_COUNT, rows_per_core, in_dim // 32),
    )


def engram_reference_torch(
    residual: torch.Tensor,
    features_bf16: torch.Tensor,
    token_valid: torch.Tensor,
    wkv_fp32: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    clamp_value: float = ENGRAM_GATE_CLAMP,
    rms_eps: float = ENGRAM_RMS_EPS,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for Engram signed-sqrt gated residual update."""
    rows, streams, hidden = residual.shape
    proj = features_bf16.float() @ wkv_fp32.float().T
    key = proj[:, : streams * hidden].reshape(rows, streams, hidden)
    val = proj[:, streams * hidden :].reshape(rows, 1, hidden)
    src = residual.float()
    dot = (src * q_weight.float().unsqueeze(0) * k_weight.float().unsqueeze(0) * key).sum(dim=-1)
    src_rms = torch.sqrt(src.square().mean(dim=-1) + rms_eps)
    key_rms = torch.sqrt(key.square().mean(dim=-1) + rms_eps)
    score = (dot / (src_rms * key_rms)) * (hidden**-0.5)
    mag = torch.sqrt(torch.clamp(score.abs(), min=clamp_value))
    sign = torch.where(score > 0, torch.ones_like(score), -torch.ones_like(score))
    gate = torch.sigmoid(mag * sign) * token_valid.float().unsqueeze(-1)
    return (src + gate.unsqueeze(-1) * val).to(residual.dtype)


def _engram_oc4_project_stats(residual, features_bf16, wkv_weight_oc4, wkv_scale_oc4, q_weight, k_weight, tag: str):
    """Shared OC-4 projection + local (dot, src_sq, key_sq) reduction across 4 cores."""
    rows, streams, d_chip = residual.shape
    in_dim = features_bf16.shape[1]
    core = ax.program_id(0)
    per_core_d = d_chip // CORE_COUNT
    d_slice = slice(core * per_core_d, (core + 1) * per_core_d)
    t_slice = token_slice(core, CORE_COUNT, rows)

    sh_feat = ax.dsl.create_tensor((rows, in_dim), ax.bf16, ax.MemoryType.SHARED_OCM)
    if t_slice.start < t_slice.stop:
        ax.dsl.load(features_bf16[t_slice, :], r=sh_feat[t_slice, :])
    publish(sh_feat)
    feat_local = ax.dsl.create_tensor((rows, in_dim), ax.bf16)
    ax.dsl.move(sh_feat, r=feat_local)

    out_rows = (STREAM_COUNT + 1) * per_core_d
    w_core = wkv_weight_oc4[core : core + 1, :, :].reshape(out_rows, in_dim)
    s_core = wkv_scale_oc4[core : core + 1, :, :].reshape(out_rows, in_dim // 32)
    proj = linear(
        feat_local,
        w_core,
        s_core,
        f"{tag}_c{core}",
        output_dtype=ax.bf16,
        accumulation_dtype=ax.fp32,
        oc_tile_size=min(640, out_rows),
        ic_tile_size=1024,
        prefetch_weights=True,
    )
    key_c = ax.dsl.cast(proj[:, : streams * per_core_d], dtype=ax.fp32).reshape(rows, streams, per_core_d)
    val_c = ax.dsl.cast(proj[:, streams * per_core_d :], dtype=ax.fp32).reshape(rows, 1, per_core_d)
    src_c = ax.dsl.cast(ax.dsl.load(residual[:, :, d_slice]), dtype=ax.fp32)
    q_c = ax.dsl.cast(ax.dsl.load(q_weight[:, d_slice]), dtype=ax.fp32).reshape(1, streams, per_core_d)
    k_c = ax.dsl.cast(ax.dsl.load(k_weight[:, d_slice]), dtype=ax.fp32).reshape(1, streams, per_core_d)

    metric_c = ax.dsl.mul(ax.dsl.mul(src_c, q_c, output_dtype=ax.fp32), k_c, output_dtype=ax.fp32)
    part_buf = ax.dsl.create_tensor((CORE_COUNT, 3, rows, streams), ax.fp32, ax.MemoryType.SHARED_OCM)
    ax.dsl.move(ax.dsl.sum(ax.dsl.mul(metric_c, key_c, output_dtype=ax.fp32), dim=-1, output_dtype=ax.fp32).reshape(1, 1, rows, streams), r=part_buf[core : core + 1, 0:1, :, :])
    ax.dsl.move(ax.dsl.sum(ax.dsl.mul(src_c, src_c, output_dtype=ax.fp32), dim=-1, output_dtype=ax.fp32).reshape(1, 1, rows, streams), r=part_buf[core : core + 1, 1:2, :, :])
    ax.dsl.move(ax.dsl.sum(ax.dsl.mul(key_c, key_c, output_dtype=ax.fp32), dim=-1, output_dtype=ax.fp32).reshape(1, 1, rows, streams), r=part_buf[core : core + 1, 2:3, :, :])
    publish(part_buf)
    return src_c, val_c, part_buf, d_slice


def _engram_apply_gate(src_c, val_c, stats, token_valid, residual_out, d_slice, full_hidden, clamp_value, rms_eps):
    """Compute signed-sqrt Engram gate from [3, T, 4] global stats and store updated residual slice."""
    rows, streams = stats.shape[1], stats.shape[2]
    dot = stats[0:1, :, :].reshape(rows, streams)
    src_sq = stats[1:2, :, :].reshape(rows, streams)
    key_sq = stats[2:3, :, :].reshape(rows, streams)

    inv_d = ax.dsl.full((1,), ax.fp32, fill_value=1.0 / full_hidden)
    eps_t = ax.dsl.full((1,), ax.fp32, fill_value=rms_eps)
    src_rms = ax.dsl.sqrt(ax.dsl.add(ax.dsl.mul(src_sq, inv_d, output_dtype=ax.fp32), eps_t), output_dtype=ax.fp32)
    key_rms = ax.dsl.sqrt(ax.dsl.add(ax.dsl.mul(key_sq, inv_d, output_dtype=ax.fp32), eps_t), output_dtype=ax.fp32)
    score = ax.dsl.mul(
        ax.dsl.div(dot, ax.dsl.mul(src_rms, key_rms, output_dtype=ax.fp32), output_dtype=ax.fp32),
        ax.dsl.full((1,), ax.fp32, fill_value=full_hidden**-0.5),
        output_dtype=ax.fp32,
    )
    abs_score = ax.dsl.maximum(score, ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, fill_value=-1.0), output_dtype=ax.fp32), output_dtype=ax.fp32)
    magnitude = ax.dsl.sqrt(ax.dsl.maximum(abs_score, ax.dsl.full((1,), ax.fp32, fill_value=clamp_value), output_dtype=ax.fp32), output_dtype=ax.fp32)
    pos = ax.dsl.clip(ax.dsl.mul(score, ax.dsl.full((1,), ax.fp32, fill_value=1e12), output_dtype=ax.fp32), min=0.0, max=1.0)
    sign = ax.dsl.add(ax.dsl.mul(pos, ax.dsl.full((1,), ax.fp32, fill_value=2.0), output_dtype=ax.fp32), ax.dsl.full((1,), ax.fp32, fill_value=-1.0), output_dtype=ax.fp32)
    gate = ax.dsl.mul(ax.dsl.sigmoid(ax.dsl.mul(magnitude, sign, output_dtype=ax.fp32), output_dtype=ax.fp32), ax.dsl.load(token_valid).reshape(rows, 1), output_dtype=ax.fp32)
    updated = ax.dsl.add(src_c, ax.dsl.mul(gate.reshape(rows, streams, 1), val_c, output_dtype=ax.fp32), output_dtype=ax.bf16)
    ax.dsl.store(updated, r=residual_out[:, :, d_slice])


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_engram_c4_oc4_opt(
    residual,
    features_bf16,
    token_valid,
    wkv_weight_oc4,
    wkv_scale_oc4,
    q_weight,
    k_weight,
    residual_out,
    clamp_value=ENGRAM_GATE_CLAMP,
    rms_eps=ENGRAM_RMS_EPS,
):
    """Single-chip OC-4 sharded Engram kernel (1x DDR weight read, zero DDR spill)."""
    src_c, val_c, part_buf, d_slice = _engram_oc4_project_stats(
        residual, features_bf16, wkv_weight_oc4, wkv_scale_oc4, q_weight, k_weight, "dsv41_engram_oc4"
    )
    stats = ax.dsl.sum(part_buf, dim=0, output_dtype=ax.fp32)
    _engram_apply_gate(src_c, val_c, stats, token_valid, residual_out, d_slice, residual.shape[2], clamp_value, rms_eps)
    return residual_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_engram_tp4_stage1_oc4(
    residual_chip,
    features_bf16,
    wkv_weight_oc4,
    wkv_scale_oc4,
    q_weight_chip,
    k_weight_chip,
    val_chip_out,
    stats_partial_out,
):
    """TP4 Engram Stage 1 (AXCCL path): OC-4 projection + local [3, T, 4] partial stats."""
    rows = residual_chip.shape[0]
    src_c, val_c, part_buf, d_slice = _engram_oc4_project_stats(
        residual_chip, features_bf16, wkv_weight_oc4, wkv_scale_oc4, q_weight_chip, k_weight_chip, "dsv41_engram_tp4"
    )
    ax.dsl.store(ax.dsl.cast(val_c.reshape(rows, d_slice.stop - d_slice.start), dtype=ax.bf16), r=val_chip_out[:, d_slice])
    if ax.program_id(0) == 0:
        ax.dsl.store(ax.dsl.sum(part_buf, dim=0, output_dtype=ax.fp32), r=stats_partial_out)
    return val_chip_out, stats_partial_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_engram_tp4_stage2_apply(
    residual_chip,
    val_chip,
    stats_global,
    token_valid,
    residual_chip_out,
    full_hidden=5120,
    clamp_value=ENGRAM_GATE_CLAMP,
    rms_eps=ENGRAM_RMS_EPS,
):
    """TP4 Engram Stage 2 (AXCCL path): signed-sqrt gate from global stats + residual update."""
    rows, _, d_chip = residual_chip.shape
    core = ax.program_id(0)
    per_core_d = d_chip // CORE_COUNT
    d_slice = slice(core * per_core_d, (core + 1) * per_core_d)
    src_c = ax.dsl.cast(ax.dsl.load(residual_chip[:, :, d_slice]), dtype=ax.fp32)
    val_c = ax.dsl.cast(ax.dsl.load(val_chip[:, d_slice]), dtype=ax.fp32).reshape(rows, 1, per_core_d)
    _engram_apply_gate(src_c, val_c, ax.dsl.load(stats_global), token_valid, residual_chip_out, d_slice, full_hidden, clamp_value, rms_eps)
    return residual_chip_out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_engram_tp4_fused_neulink(
    residual_chip,
    features_bf16,
    wkv_weight_oc4,
    wkv_scale_oc4,
    q_weight_chip,
    k_weight_chip,
    token_valid,
    stats_slots,
    sync_signal,
    residual_chip_out,
    chip_id=0,
    card_size=4,
    full_hidden=5120,
    clamp_value=ENGRAM_GATE_CLAMP,
    rms_eps=ENGRAM_RMS_EPS,
):
    """Route-K 1-launch fused TP4+OC-4 Engram with in-graph NeuLink FP32 stats AllReduce."""
    from axnn.dsl import parallel as axd

    rows, streams, _ = residual_chip.shape
    core = ax.program_id(0)
    slot_views = [stats_slots[c : c + 1, :, :, :] for c in range(card_size)]
    src_c, val_c, part_buf, d_slice = _engram_oc4_project_stats(
        residual_chip, features_bf16, wkv_weight_oc4, wkv_scale_oc4, q_weight_chip, k_weight_chip, "dsv41_engram_fused"
    )

    global_stats = ax.dsl.create_tensor((3, rows, streams), ax.fp32, ax.MemoryType.SHARED_OCM)
    if core == 0:
        local_sum = ax.dsl.sum(part_buf, dim=0, output_dtype=ax.fp32)
        if card_size > 1:
            ax.dsl.store(local_sum.reshape(1, 3, rows, streams), r=slot_views[chip_id])
        else:
            ax.dsl.move(local_sum, r=global_stats)
    if card_size > 1:
        publish(stats_slots)
        if core == 0:
            right = (chip_id + 1) % card_size
            for step in range(card_size - 1):
                slot = slot_views[(chip_id - step) % card_size]
                axd.shmem_put(dst=slot, src=slot, pe=right)
                axd.shmem_signal_update(sync_signal, step + 1, ax.SigOp.SET, right)
                axd.signal_wait(sync_signal, step + 1)
        publish(stats_slots)
        if core == 0:
            acc = ax.dsl.load(slot_views[0]).reshape(3, rows, streams)
            for c in range(1, card_size):
                acc = ax.dsl.add(acc, ax.dsl.load(slot_views[c]).reshape(3, rows, streams), output_dtype=ax.fp32)
            ax.dsl.move(acc, r=global_stats)
    publish(global_stats)

    _engram_apply_gate(src_c, val_c, global_stats, token_valid, residual_chip_out, d_slice, full_hidden, clamp_value, rms_eps)
    return residual_chip_out
