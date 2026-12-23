"""Fused final mHC collapse + RMSNorm + TP4 BF16/MXFP8/NVFP4 LM-Head with On-Chip Top-1 / Top-256.

Wave-8 P2/P3 upgrades:
  - Uses `linear_opt.linear` for hardware-native NVFP4-G16 (93 MB/chip vs 171 MB MXFP8, -46% DDR).
  - Supports streaming per-core Top-64 (`local_topk_val` BF16[T, 256] + `local_topk_idx` I32[T, 256])
    for 3L MTP Head: cuts D2H 42x (323 KB -> 7.7 KB at T=5; 1.29 MB -> 30.7 KB at T=20) and cuts
    Host Markov-256 scan 126x (32,320 -> 256).

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 modifications to upstream ax-kernels).
"""
from __future__ import annotations

import numpy as np
import torch
import axnn.dsl as ax

from ax_kernels.deepseek_v4_1_flash_c4.common import mix_streams, publish, value
from ax_kernels.utils import rmsnorm, token_slice
from .linear_opt import linear

CORE_COUNT = 4
LM_HEAD_SLAB_OC = 512


def _merge_topk_rows(scores, ids, tile_scores, tile_ids, k: int):
    """Exact streaming Top-K merge across slabs for [rows, k] FP32 scores and I32 global ids."""
    rows = scores.shape[0]
    merged_s = ax.dsl.concat(scores, tile_scores, dim=-1)  # [rows, 2k]
    merged_i = ax.dsl.concat(ids, tile_ids, dim=-1)        # [rows, 2k]
    new_s, order = ax.dsl.topk(merged_s, k=k)              # [rows, k], [rows, k]
    row_base = ax.dsl.from_numpy((np.arange(rows, dtype=np.int32) * (2 * k)).reshape(rows, 1))
    flat_idx = ax.dsl.add(order, row_base, output_dtype=ax.int32).reshape(-1)
    new_i = ax.dsl.index_select(merged_i.reshape(-1), flat_idx, dim=0).reshape(rows, k)
    return new_s, new_i


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_final_mhc_lm_head_c4(
    residual,
    incoming_pre,
    norm_weight,
    head_weight,
    head_scale,
    out_logits,
    local_max_val=None,
    local_argmax=None,
    *,
    vocab_offset: int = 0,
    prev_branch=None,
    prev_post=None,
    prev_comb=None,
    rms_eps: float = 1e-20,
    local_topk_val=None,
    local_topk_idx=None,
    topk_per_core: int = 64,
):
    """4-core fused final mHC collapse + RMSNorm + TP4 LM-Head (Top-1 / Top-256 / full logits)."""
    rows, streams, hidden = residual.shape
    vocab_local = head_weight.shape[0]
    core = ax.program_id(0)
    assert ax.num_programs(0) == CORE_COUNT and vocab_local % CORE_COUNT == 0

    # 1. 4-core cooperative mHC collapse + final RMSNorm into SHARED_OCM BF16[T, 5120]
    x_shared = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    t_slice = token_slice(core, CORE_COUNT, rows)
    if t_slice.stop > t_slice.start:
        n_loc = t_slice.stop - t_slice.start
        r_loc = ax.dsl.load(residual[t_slice])
        if prev_branch is not None:
            pb = ax.dsl.load(prev_branch[t_slice])
            pp = ax.dsl.load(prev_post[t_slice]).reshape(n_loc, streams, 1)
            pc = ax.dsl.load(prev_comb[t_slice]).reshape(n_loc, streams, streams, 1)
            for first in range(0, hidden, 256):
                cols = slice(first, min(first + 256, hidden))
                mix_streams(r_loc[:, :, cols], pb[:, cols], pp, pc, r=r_loc[:, :, cols])
        p_loc = ax.dsl.load(incoming_pre[t_slice]).reshape(n_loc, streams, 1)
        folded = ax.dsl.sum(ax.dsl.mul(r_loc, p_loc, output_dtype=ax.fp32), dim=1, output_dtype=ax.bf16)
        rmsnorm(folded, value(norm_weight), eps=rms_eps, r=x_shared[t_slice])
    publish(x_shared)

    x_ocm = ax.dsl.create_tensor((rows, hidden), ax.bf16)
    ax.dsl.move(x_shared, r=x_ocm)

    # 2. Vocab-sharded LM-Head GEMM in 512-col slabs (BF16 / MXFP8 / NVFP4 auto-dispatched)
    chunk = vocab_local // CORE_COUNT
    base_col = core * chunk
    want_top1 = local_max_val is not None and local_argmax is not None
    want_topk = local_topk_val is not None and local_topk_idx is not None
    if want_top1 and not want_topk:
        best_val = ax.dsl.full((rows, 1), ax.fp32, fill_value=-1e30)
        best_idx = ax.dsl.full((rows, 1), ax.int32, fill_value=0)
    top_val, top_idx = None, None

    oc_tile = 128 if rows <= 32 else 256
    for off in range(0, chunk, LM_HEAD_SLAB_OC):
        hi = min(off + LM_HEAD_SLAB_OC, chunk)
        w_s = head_weight[base_col + off : base_col + hi, :]
        ws_s = head_scale[base_col + off : base_col + hi, :] if head_scale is not None else None
        y_ocm = linear(
            x_ocm,
            w_s,
            ws_s,
            f"lm_head_{off}",
            output_dtype=ax.bf16,
            oc_tile_size=oc_tile,
            ic_tile_size=1024,
            prefetch_weights=True,
        )
        if out_logits is not None:
            ax.dsl.store(y_ocm, r=out_logits[:, base_col + off : base_col + hi])
        if want_top1 or want_topk:
            y_f32 = ax.dsl.cast(y_ocm, dtype=ax.fp32)
            col_off = ax.dsl.from_numpy(np.array([[vocab_offset + base_col + off]], dtype=np.int32))
            if want_top1 and not want_topk:
                slab_val, slab_pos = ax.dsl.topk(y_f32, k=1)
                slab_global = ax.dsl.add(slab_pos, col_off, output_dtype=ax.int32)
                better = ax.dsl.cast(
                    ax.dsl.clip((slab_val - best_val) * ax.dsl.full((1,), ax.fp32, fill_value=1e6), min=0.0, max=1.0),
                    dtype=ax.uint8,
                )
                best_val = ax.dsl.where(better, slab_val, best_val)
                best_idx = ax.dsl.where(better, slab_global, best_idx)
            if want_topk:
                sv, sp = ax.dsl.topk(y_f32, k=topk_per_core)
                si = ax.dsl.add(sp, col_off, output_dtype=ax.int32)
                if top_val is None:
                    top_val, top_idx = sv, si
                else:
                    top_val, top_idx = _merge_topk_rows(top_val, top_idx, sv, si, topk_per_core)

    if want_top1:
        if want_topk:
            # top_val / top_idx are sorted descending by ax.dsl.topk: col 0 is exact per-core Top-1.
            ax.dsl.store(top_val[:, :1], r=local_max_val[:, core : core + 1])
            ax.dsl.store(top_idx[:, :1], r=local_argmax[:, core : core + 1])
        else:
            ax.dsl.store(best_val, r=local_max_val[:, core : core + 1])
            ax.dsl.store(best_idx, r=local_argmax[:, core : core + 1])
    if want_topk:
        k0 = core * topk_per_core
        ax.dsl.store(ax.dsl.cast(top_val, dtype=ax.bf16), r=local_topk_val[:, k0 : k0 + topk_per_core])
        ax.dsl.store(top_idx, r=local_topk_idx[:, k0 : k0 + topk_per_core])
    return out_logits, local_max_val, local_argmax, local_topk_val, local_topk_idx


def lm_head_reference_torch(
    residual: torch.Tensor,
    incoming_pre: torch.Tensor,
    norm_weight: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact official model.py reference for final mHC collapse + RMSNorm + LM-Head."""
    folded = (residual.float() * incoming_pre[:, :, None].float()).sum(dim=1).bfloat16()
    x = (folded.float() * (folded.float().square().mean(-1, keepdim=True) + rms_eps).rsqrt() * norm_weight.float()).bfloat16()
    logits = x.float() @ head_weight.float().T
    return logits, logits.argmax(dim=-1)
