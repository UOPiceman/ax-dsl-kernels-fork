"""Wave-10 Native MXFP8/NVFP4 KV Quantize, Dequantize & Overlapped QK/PV Helpers.

Shared by BOTH Prefill (`attention_prefill_opt`, `attention_prefill_v2_opt`) and
Verify/Decode (`attention_batched_opt`) to eliminate code duplication (`code_format.md` s5.2).

Key hardware optimizations (verified via CRUN micro-probes):
  1. Single-op `ax.dsl.quantize` / `ax.dsl.dequantize` (`mxfp8_e4m3`, `nvfp4`, `mxfp4`),
     100% bit-compatible with existing DDR KV pool layouts.
  2. Native MXFP8 SWA QK + Native NVFP4 Main QK with `output_add_assign=True` onto
     pre-filled `key_bias`, overlapping TENG `ax.dsl.dequantize` for V behind CONV QK.
  3. Adaptive `shocm_main_scale` preload into SHARED_OCM when `main_cap * 32 <= 2 MiB`
     (auto-falls back to DDR gather at 128K/256K context with zero OCM overflow).
  4. FP32 Softmax reduction (`exp`, `sum`, `div` in FP32) preserved per Red Line R-01.

Strictly isolated under models/deepseek_v4_1_flash/kernels/ (0 upstream ax-kernels changes).
"""
from __future__ import annotations

import numpy as np
import axnn.dsl as ax
from axnn.opset import datatype
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar

SHOCM_MAIN_SCALE_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB cap (auto-disables at 128K/256K)
NEG_INF_BF16 = -3.0e38



def quantize_swa_mxfp8(kv_bf16):
    """Quantize BF16 [R, 512] SWA KV -> (FP8_E4M3 [R, 512], U8 [R, 16])."""
    return ax.dsl.quantize(kv_bf16, format=ax.mxfp8_e4m3)


def dequantize_swa_mxfp8(payload_fp8, scale_u8, *, r=None):
    """Dequantize MXFP8 SWA KV -> BF16 [R, 512] via hardware TENG op."""
    return ax.dsl.dequantize(payload_fp8, scale_u8, format=ax.mxfp8_e4m3, r=r)


def quantize_main_nvfp4(latent_bf16):
    """Quantize BF16 [R, 512] compressed main KV -> (U8 [R, 256], FP8_E4M3 [R, 32])."""
    return ax.dsl.quantize(latent_bf16, format=ax.nvfp4)


def quantize_index_mxfp4(key_bf16):
    """Quantize BF16 [R, 128] indexer key -> (U8 [R, 64], U8 [R, 4])."""
    return ax.dsl.quantize(key_bf16, format=ax.mxfp4)


def dequantize_main_nvfp4(payload_u8_or_nv, scale_e4m3, *, r=None):
    """Dequantize NVFP4 main KV -> BF16 [R, 512] via hardware TENG op."""
    return ax.dsl.dequantize(payload_u8_or_nv, scale_e4m3, format=ax.nvfp4, r=r)


def maybe_preload_main_scale_shocm(main_scale, core: int):
    """Preload full `main_scale` [main_cap, 32] into SHARED_OCM when <= 2 MiB; else return DDR tensor."""
    if main_scale is None:
        return main_scale
    total_rows, scale_cols = main_scale.shape
    total_bytes = int(total_rows) * int(scale_cols)
    if total_bytes > SHOCM_MAIN_SCALE_MAX_BYTES:
        return main_scale
    sh_scale = ax.dsl.create_tensor((total_rows, scale_cols), main_scale.dtype, ax.MemoryType.SHARED_OCM)
    own_rows = token_slice(core, 4, total_rows)
    if own_rows.start < own_rows.stop:
        ax.dsl.load(main_scale[own_rows], r=sh_scale[own_rows])
    publish(sh_scale)
    return sh_scale


def maybe_preload_slot_main_scale_shocm(main_scale, main_base_0, cap_per_seq: int, core: int):
    """Preload active slot `main_scale[mb0 : mb0 + cap_per_seq]` into SHARED_OCM when <= 2 MiB.

    Returns `(scale_tensor, is_slot_relative)`. Works at 64K/128K even with `max_slots=8`
    because only the single active prefill slot (<= 1.0 MiB @ 64K, <= 2.0 MiB @ 128K) is loaded.
    """
    if main_scale is None or cap_per_seq <= 0:
        return main_scale, False
    scale_cols = int(main_scale.shape[1])
    slot_bytes = int(cap_per_seq) * scale_cols
    if slot_bytes > SHOCM_MAIN_SCALE_MAX_BYTES:
        return main_scale, False
    sh_scale = ax.dsl.create_tensor((cap_per_seq, scale_cols), main_scale.dtype, ax.MemoryType.SHARED_OCM)
    own_rows = token_slice(core, 4, cap_per_seq)
    if own_rows.start < own_rows.stop:
        phys_idx = ax.dsl.add(
            ax.dsl.from_numpy(np.arange(own_rows.start, own_rows.stop, dtype=np.int32)),
            main_base_0,
            output_dtype=ax.int32,
        )
        ax.dsl.index_select(main_scale, phys_idx, dim=0, r=sh_scale[own_rows])
    publish(sh_scale)
    return sh_scale, True


def subtract_row_max_inplace(x, *, max_width=None):
    """Subtract trailing-axis row max in place, fusing into DAU reduce_max_sub."""
    src = x if max_width is None else x[..., :max_width]
    row_max = ax.dsl.max(src, dim=-1, keepdim=True)
    return ax.dsl.sub(x, row_max, r=x)


def exp_and_sum_tee(logits, *, sum_r=None):
    """Compute (BF16 exp(logits), FP32 sum(exp(logits), dim=-1)) via hardware exp_sum Tee fusion."""
    weights = ax.dsl.exp(logits, output_dtype=ax.bf16)
    exp_fp32 = ax.dsl.exp(logits, output_dtype=ax.fp32)
    denom = ax.dsl.sum(exp_fp32, dim=-1, output_dtype=ax.fp32, r=sum_r)
    return weights, denom


def _as_nvfp4_view(payload):
    """View packed U8 [K, 256] payload as native `nvfp4_x2` [K, 512] for hardware CONV QK."""
    if payload.dtype == ax.uint8:
        return payload.view(datatype.nvfp4_x2)
    return payload


def _softmax_and_pv_split(
    scores_bf16,
    v_swa_bf16,
    v_main_bf16,
    sink_bf16,
    *,
    swa_len: int,
    main_len: int,
    out_r,
):
    """FP32 Softmax (Red Line R-01, hardware reduce_max_sub + exp_sum Tee) + BF16 split PV."""
    heads = scores_bf16.shape[0]
    total_keys = swa_len + main_len
    score_width = total_keys + 1
    sink_col = scores_bf16[:, total_keys:score_width]
    ax.dsl.expand(sink_bf16.reshape(heads, 1), shape=sink_col.shape, r=sink_col)
    if scores_bf16.shape[1] > score_width:
        ax.dsl.expand(
            scalar(NEG_INF_BF16, ax.bf16),
            shape=(heads, scores_bf16.shape[1] - score_width),
            r=scores_bf16[:, score_width:],
        )

    subtract_row_max_inplace(scores_bf16, max_width=score_width)
    den_1d = ax.dsl.create_tensor((heads,), ax.fp32)
    weights_bf16, _ = exp_and_sum_tee(scores_bf16[:, :score_width], sum_r=den_1d)

    num_bf16 = ax.dsl.create_tensor((heads, v_swa_bf16.shape[1]), ax.bf16)
    ax.dsl.matmul(weights_bf16[:, :swa_len], v_swa_bf16, output_dtype=ax.bf16, r=num_bf16)
    if main_len > 0 and v_main_bf16 is not None:
        ax.dsl.matmul(
            weights_bf16[:, swa_len:total_keys],
            v_main_bf16,
            output_dtype=ax.bf16,
            output_add_assign=True,
            r=num_bf16,
        )
    recip = ax.dsl.div(scalar(1.0, ax.fp32), den_1d.reshape(heads, 1), output_dtype=ax.fp32)
    return ax.dsl.mul(num_bf16, recip, output_dtype=ax.bf16, r=out_r)


def _compute_native_qk_and_values(
    q_2d, scores, swa_v_bf16, swa_fp8, swa_scale_u8, main_payload, main_scale_e4m3,
    *, swa_len: int, main_len: int,
):
    """Compute Native MXFP8 SWA QK + Native NVFP4 Main QK overlapped with TENG V dequant."""
    total_keys = swa_len + main_len
    if swa_fp8 is not None:
        ax.dsl.matmul(
            q_2d, swa_fp8, w_scale=swa_scale_u8.view(ax.mxe8m0),
            transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=scores[:, :swa_len],
        )
        v_swa = swa_v_bf16 if swa_v_bf16 is not None else dequantize_swa_mxfp8(swa_fp8, swa_scale_u8)
    else:
        ax.dsl.matmul(
            q_2d, swa_v_bf16, transposed=True, output_dtype=ax.bf16,
            output_add_assign=True, r=scores[:, :swa_len],
        )
        v_swa = swa_v_bf16
    v_main = None
    if main_len > 0:
        ax.dsl.matmul(
            q_2d, _as_nvfp4_view(main_payload), w_scale=main_scale_e4m3,
            transposed=True, output_dtype=ax.bf16, output_add_assign=True, r=scores[:, swa_len:total_keys],
        )
        v_main = dequantize_main_nvfp4(main_payload, main_scale_e4m3)
    return v_swa, v_main


def native_sparse_attention_row(
    q_row_bf16,
    swa_v_bf16,
    swa_fp8,
    swa_scale_u8,
    main_payload,
    main_scale_e4m3,
    valid_all,
    sink_bf16,
    *,
    out_r,
):
    """Single-row Native MXFP8 SWA QK + Native NVFP4 Main QK + TENG-overlapped V dequant + FP32 Softmax.

    Args:
        q_row_bf16: [1, H, 512] BF16 rotated & scaled query.
        swa_v_bf16: [128, 512] BF16 pre-decoded SWA V (or None to dequantize `swa_fp8` on TENG).
        swa_fp8:    [128, 512] FP8_E4M3 SWA keys (or None to use `swa_v_bf16` directly).
        swa_scale_u8: [128, 16] U8 E8M0 SWA scales (required if `swa_fp8` is set).
        main_payload: [K, 256] U8 or [K, 512] NVFP4_X2 gathered Main KV (or None for SWA-only).
        main_scale_e4m3: [K, 32] FP8_E4M3 gathered Main KV scales (or None for SWA-only).
        valid_all:  [1, 128 + K] mask (nonzero = valid).
        sink_bf16:  [H] BF16 attention sink logits.
        out_r:      [1, H, 512] BF16 destination tensor.
    """
    _, heads, head_dim = q_row_bf16.shape
    q_2d = q_row_bf16.reshape(heads, head_dim)
    swa_len = swa_fp8.shape[0] if swa_fp8 is not None else swa_v_bf16.shape[0]
    main_len = main_payload.shape[0] if main_payload is not None else 0
    total_keys = swa_len + main_len

    # Pre-fill scores with additive mask bias (0.0 valid, -3e38 invalid) for fused CONV NMC writeback.
    key_bias = ax.dsl.where(
        valid_all.reshape(1, total_keys),
        scalar(0.0, ax.bf16),
        scalar(NEG_INF_BF16, ax.bf16),
    )
    norm_width = ((total_keys + 1) + 15) // 16 * 16
    scores = ax.dsl.create_tensor((heads, norm_width), ax.bf16)
    ax.dsl.expand(key_bias, shape=(heads, total_keys), r=scores[:, :total_keys])

    v_swa, v_main = _compute_native_qk_and_values(
        q_2d, scores, swa_v_bf16, swa_fp8, swa_scale_u8, main_payload, main_scale_e4m3,
        swa_len=swa_len, main_len=main_len,
    )

    # 3. FP32 Softmax + BF16 split PV -> out_r.
    _softmax_and_pv_split(
        scores,
        v_swa,
        v_main,
        sink_bf16,
        swa_len=swa_len,
        main_len=main_len,
        out_r=out_r.reshape(heads, head_dim),
    )
    return out_r
