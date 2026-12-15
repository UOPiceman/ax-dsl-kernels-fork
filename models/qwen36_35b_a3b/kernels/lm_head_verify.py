"""4-core AX8860 MXFP4 fused RMSNorm + LM Head + ArgMax/top_logits for DFlash verify (R=8).

Exact IO contract compatible with official llama.cpp `lm_head.verify` role, generalized to R=8:
  Inputs:
    x      : [R, 2048]        BF16
    norm_w : [2048]           FP32  (plain GGUF output_norm.weight, NOT +1 offset)
    w      : [248320, 2048]   NVFP4/MXFP4 packed ([248320, 1024] bytes)
    s      : [248320, 64]     MXE8M0 (group=32)
    m      : [1]              INT32 (valid row count; preserved in ABI)
  Outputs:
    ids        : [R]          INT32
    top_logits : [R]          FP32
    out        : [R, 248320]  FP32
"""
from __future__ import annotations

import math

import axnn.dsl as ax
from axnn.dsl import parallel as axd

from ax_kernels.config import RUN_MODE
from ax_kernels.models.common.lm_head import rmsnorm_gemm

ARGMAX_VOCAB_ALIGN = 65536


def _argmax_rows_with_top(logits, output_ids, output_top_logits, m_scalar):
    """4-core vocabulary ArgMax over [M, V] FP32 logits -> [M] INT32 ids + [M] FP32 top_logits."""
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    assert core_num == 4
    rows, vocab = logits.shape
    max_id = vocab - 1
    chunk_count = max(4, math.ceil(vocab / ARGMAX_VOCAB_ALIGN))
    chunk_width = math.ceil(vocab / chunk_count)
    chunk_count = math.ceil(vocab / chunk_width)
    row_tile = min(rows, 4)

    m_val = ax.dsl.load(m_scalar)
    m_zero = ax.dsl.sub(m_val, m_val)

    for r0 in range(0, rows, row_tile):
        r1 = min(rows, r0 + row_tile)
        rm = r1 - r0
        r_slice = slice(r0, r1)
        shared_vals = ax.dsl.create_tensor(
            (rm, chunk_count), logits.dtype, ax.MemoryType.SHARED_OCM, name=f"lmv_argmax_vals_{r0}"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rm, chunk_count), ax.int32, ax.MemoryType.SHARED_OCM, name=f"lmv_argmax_idxs_{r0}"
        )
        for chunk_id in range(core_id, chunk_count, core_num):
            v0 = chunk_id * chunk_width
            v1 = min(vocab, v0 + chunk_width)
            tile = ax.dsl.load(logits[r_slice, v0:v1])
            dest_idx = shared_idxs[:, chunk_id : chunk_id + 1]
            idx = ax.dsl.argmax(tile, dim=1, keepdim=1)
            ax.dsl.gather(tile, idx, dim=1, r=shared_vals[:, chunk_id : chunk_id + 1])
            if v0 != 0:
                ax.dsl.add(idx, ax.dsl.full(shape=(1,), dtype=ax.int32, fill_value=v0), r=dest_idx)
            else:
                ax.dsl.move(idx, r=dest_idx)
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core_id == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
            top_val = ax.dsl.gather(shared_vals, winner, dim=1).reshape(rm)
            result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rm)
            result = ax.dsl.add(result, m_zero)
            result = ax.dsl.clip(result, min=0, max=max_id)
            ax.dsl.store(r=output_ids[r_slice], x=result)
            ax.dsl.store(r=output_top_logits[r_slice], x=top_val)
    axd.pub(output_ids)
    axd.pub(output_top_logits)
    axd.sub(output_ids)
    axd.sub(output_top_logits)


@ax.builder(run_mode=RUN_MODE)
def lm_head_verify_m8(
    x,
    norm_w,
    w,
    s,
    m,
    *,
    ids,
    top_logits,
    out,
):
    rows = x.shape[0]
    tile_m = min(rows, 16)
    rmsnorm_gemm(
        x,
        norm_weight=norm_w,
        b_t=w,
        b_scale=s,
        b_scale2=None,
        bias=None,
        output=out,
        normalized_ddr=None,
        eps=1e-6,
        tile_size=(tile_m, 256, tile_m),
        argmax_ids=ids,
        argmax_top_logits=top_logits,
        store_output=True,
        m_scalar=m,
    )
    return ids, top_logits, out
