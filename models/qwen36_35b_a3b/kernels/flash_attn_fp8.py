"""Paged attention compute kernels with runtime-tensor inputs."""

# Qwen activations/KV are BF16; page/position indices are INT32.
# Hq/Hkv are query/KV heads, D is head width, and a KV page has 256 tokens.

from __future__ import annotations

import os

import numpy as np
import torch

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from axnn.opset import datatype
from ax_kernels.config import CORE_NUM, RUN_MODE
from ax_kernels.models.metadata import divide_by_page_size, load_batch_attention
from ax_kernels.models.bank_access import (
    gather_rows,
    load_tile,
    load_shared_scale_rows,
    scatter_rows,
    store_tile,
)
from ax_kernels.attention.attn_utils import (
    gather_mrope_cos_sin,
    rmsnorm,
    rmsnorm_sqrt,
    rope_impl,
)

FLASH_ATTN_BR = 128
BASELINE_PAGE_SIZE = 256
# Compact SGLang decode often has one history page. SDMA gather on a size-1 or
# size-2 page axis / page-id table lowers to index ``2**31``, which is
# ``tensor_base + 2**31 * row_bytes`` and misses the mapped DDR window. The
# axnn decode tests keep ``MAX_NUM_PAGES >= 32``; match that floor so both the
# 5D page axis and the 1-D page-id table stay out of that lowering.
_MIN_PAGED_GATHER_PAGES = 32
# Decode kernels are compiled per input shape. The page-id and RoPE position
# tables grow with the sequence length, so always hand the kernel a fixed-size
# buffer; the dynamic trip counts ignore the padding slots. Otherwise every
# decode step past the previous length triggers a fresh kernel compile.
# Raise PAGED_ATTN_POSITION_ROWS when running with a longer context.
_PAGED_INDICES_ROWS = _MIN_PAGED_GATHER_PAGES
_PAGED_POSITION_ROWS = max(
    _MIN_PAGED_GATHER_PAGES,
    int(os.environ.get("PAGED_ATTN_POSITION_ROWS", "2048")),
)
# Qwen3-0.6B is GQA=2, so each KV head attends two query heads. Concat-padding
# that size-2 view is still a size-2 SDMA gather source (8B is GQA=4 and already
# clears it). Select dummy rows from the full local Q instead, then drop them.
_MIN_DECODE_QUERY_HEADS = 4
_KV_PAGE_SIZE = BASELINE_PAGE_SIZE
KV_FP8_SCALE = 8.0
KV_FP8_E8M0 = 127 + int(round(np.log2(1.0 / KV_FP8_SCALE)))


def _kv_fp8_kscale(rows, head_dim):
    return ax.dsl.full((rows, head_dim // 32), ax.mxe8m0, fill_value=KV_FP8_E8M0)


def _kv_fp8_vscale(ic_rows, oc_cols):
    return ax.dsl.full((oc_cols, ic_rows // 32), ax.mxe8m0, fill_value=KV_FP8_E8M0)
_SUPPORTED_QUERY_LENGTHS = (4, 8, 16, 32, 64, 128, 256)
_QKV_WEIGHT_OC_TILE = 128
_QKV_WEIGHT_IC_LOAD_TILE = 1024
_KV_PROJECTION_TOKEN_TILE = 128
_PAGE_UNROLL_FACTOR = 4
_PACKED_FP4_WEIGHT_TYPENAMES = frozenset(("MXFP4_X2", "NVFP4_X2"))
_ATTENTION_OC_TILE = 64
_PROJECTION_WEIGHT_OC_LOAD_TILE = 512
_OUTPUT_PROJECTION_WEIGHT_IC_LOAD_TILE = 512
_OUTPUT_PROJECTION_WEIGHT_OC_LOAD_TILE = 512


def _shared_kv_query_head_range(core_id, query_head_count, kv_head_count, core_count):
    """Return ``(query_head_start, local_query_head_count)`` for shared-KV GQA.

    Adjacent cores share one KV head and split that group's query heads. When the
    group size is odd (Qwen2-0.5B: 7 = 4+3), the even core of the pair takes the
    larger half so every head is covered exactly once.
    """
    assert core_count % kv_head_count == 0
    assert query_head_count % kv_head_count == 0
    cores_per_kv = core_count // kv_head_count
    query_heads_per_kv = query_head_count // kv_head_count
    kv_head = core_id // cores_per_kv
    pair_rank = core_id % cores_per_kv
    # Balanced split across all cores sharing this KV head (e.g. 7 -> 4+3 for
    # 2 cores, 14 -> 4+4+3+3 for 4 cores) so every head is covered once.
    base, rem = divmod(query_heads_per_kv, cores_per_kv)
    local = base + (1 if pair_rank < rem else 0)
    assert local > 0
    start = kv_head * query_heads_per_kv + pair_rank * base + min(pair_rank, rem)
    return start, local


def store_paged_kv(values, cache, location, plane, head_start, banks=None, valid_tokens=None):
    """Scatter this core's token/head rows directly into the retained KV pool.

    Supports both [P, 2, H, L=256, D] (head-major) and [P, 2, L=256, H, D]
    (token-major, official 256K FP8 split-KV layout) with BF16 or FP8_E4M3
    (x * KV_FP8_SCALE) cache storage.
    """
    tokens, local_heads, head_dim = values.shape
    token_major = cache.shape[2] == _KV_PAGE_SIZE and cache.shape[3] < _KV_PAGE_SIZE
    if token_major:
        page_size, heads = cache.shape[2], cache.shape[3]
    else:
        heads, page_size = cache.shape[2], cache.shape[3]
    target = load_tile(location, banks=banks) if location.memory_type == ax.MemoryType.DDR else location
    page_rows = 2 * heads * page_size
    factor_dtype = ax.uint16 if page_rows <= 65535 else ax.uint32
    if token_major:
        # cache [P,2,L,H,D]: row = ((page*2*L + plane*L + slot) * H) + head.
        head_offsets = np.arange(head_start, head_start + local_heads, dtype=np.int32)
        if len(target.shape) == 2:
            assert target.shape == (tokens, 2)
            if valid_tokens is not None:
                token_rows = ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32))
                count = load_tile(valid_tokens, banks=banks) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
                token_rows = ax.dsl.minimum(token_rows, count - ax.dsl.full((1,), ax.int32, 1))
                values = ax.dsl.index_select(values, token_rows, dim=0)
                target = ax.dsl.index_select(target, token_rows, dim=0)
            pages_u32 = ax.dsl.mul(
                target[:, 0:1], ax.dsl.full((1, 1), factor_dtype, page_rows), high_precision=True, output_dtype=ax.uint32
            )
            slot_u32 = ax.dsl.mul(
                ax.dsl.add(target[:, 1:2], ax.dsl.full((1, 1), ax.int32, plane * page_size), output_dtype=ax.uint32),
                ax.dsl.full((1, 1), ax.uint16, heads),
                high_precision=True,
                output_dtype=ax.uint32,
            )
            token_base = ax.dsl.add(pages_u32, slot_u32, output_dtype=ax.uint32)
            row_indices = ax.dsl.add(
                token_base,
                ax.dsl.from_numpy(head_offsets).reshape(1, -1),
                output_dtype=ax.uint32,
            ).reshape(-1)
        else:
            first_row = ax.dsl.mul(
                target[:1], ax.dsl.full((1,), factor_dtype, page_rows), high_precision=True, output_dtype=ax.uint32
            )
            slot_u32 = ax.dsl.mul(
                ax.dsl.add(target[1:2], ax.dsl.full((1,), ax.int32, plane * page_size), output_dtype=ax.uint32),
                ax.dsl.full((1,), ax.uint16, heads),
                high_precision=True,
                output_dtype=ax.uint32,
            )
            first_row = ax.dsl.add(first_row, slot_u32, output_dtype=ax.uint32)
            if valid_tokens is None:
                local_rows = ax.dsl.from_numpy(
                    (np.arange(tokens, dtype=np.int32)[:, None] * heads + head_offsets[None, :]).reshape(-1)
                )
            else:
                token_rows = ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32))
                count = load_tile(valid_tokens, banks=banks) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
                token_rows = ax.dsl.minimum(token_rows, count - ax.dsl.full((1,), ax.int32, 1))
                values = ax.dsl.index_select(values, token_rows, dim=0)
                local_rows = ax.dsl.mul(token_rows.reshape(-1, 1), ax.dsl.full((1, 1), ax.int32, heads))
                local_rows = local_rows + ax.dsl.from_numpy(head_offsets).reshape(1, -1)
            row_indices = ax.dsl.add(first_row, local_rows.reshape(-1), output_dtype=ax.uint32)
    else:
        head_rows = (plane * heads + np.arange(head_start, head_start + local_heads, dtype=np.int32)) * page_size
        if len(target.shape) == 2:
            assert target.shape == (tokens, 2)
            if valid_tokens is not None:
                token_rows = ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32))
                count = load_tile(valid_tokens, banks=banks) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
                token_rows = ax.dsl.minimum(token_rows, count - ax.dsl.full((1,), ax.int32, 1))
                values = ax.dsl.index_select(values, token_rows, dim=0)
                target = ax.dsl.index_select(target, token_rows, dim=0)
            pages_u32 = ax.dsl.mul(
                target[:, 0:1], ax.dsl.full((1, 1), factor_dtype, page_rows), high_precision=True, output_dtype=ax.uint32
            )
            token_base = ax.dsl.add(pages_u32, target[:, 1:2], output_dtype=ax.uint32)
            row_indices = ax.dsl.add(
                token_base,
                ax.dsl.from_numpy(head_rows).reshape(1, -1),
                output_dtype=ax.uint32,
            ).reshape(-1)
        else:
            first_row = ax.dsl.mul(
                target[:1], ax.dsl.full((1,), factor_dtype, page_rows), high_precision=True, output_dtype=ax.uint32
            )
            first_row = ax.dsl.add(first_row, target[1:2], output_dtype=ax.uint32)
            if valid_tokens is None:
                local_rows = ax.dsl.from_numpy((np.arange(tokens, dtype=np.int32)[:, None] + head_rows).reshape(-1))
            else:
                token_rows = ax.dsl.from_numpy(np.arange(tokens, dtype=np.int32))
                count = load_tile(valid_tokens, banks=banks) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
                token_rows = ax.dsl.minimum(token_rows, count - ax.dsl.full((1,), ax.int32, 1))
                values = ax.dsl.index_select(values, token_rows, dim=0)
                local_rows = token_rows.reshape(-1, 1)
                local_rows = local_rows + ax.dsl.from_numpy(head_rows).reshape(1, -1)
            row_indices = ax.dsl.add(first_row, local_rows.reshape(-1), output_dtype=ax.uint32)
    if cache.dtype == ax.fp8_e4m3:
        values = ax.dsl.mul(
            values,
            ax.dsl.full((1,), ax.bf16, fill_value=KV_FP8_SCALE),
            output_dtype=ax.fp8_e4m3,
        )
    scatter_rows(
        values.reshape(tokens * local_heads, head_dim),
        row_indices,
        dim=0,
        r=cache.reshape(-1, head_dim),
        banks=banks,
    )


def _history_tail_mask(page_index, slot_positions, page_size_scalar, valid_kv_len, page_size, dtype):
    """Additive ``[1, page_size]`` mask that hides slots past the valid history.

    A partially filled last page carries uninitialized cache rows after
    ``valid_kv_len``; masking their scores with a large negative bias keeps
    them out of the online softmax. Returns ``None`` when no masking is needed.
    The DSL has no comparison op, so ``keep`` is built with clamped integer
    arithmetic: ``keep = 1`` for valid slots and ``0`` otherwise.
    """
    if valid_kv_len is None:
        return None
    # mul: page_index page_index.shape/page_index.dtype, page_size_scalar
    # page_size_scalar.shape/page_size_scalar.dtype -> broadcast(page_index.shape,
    # page_size_scalar.shape)/page_index.dtype.
    # add: mul result broadcast(page_index.shape, page_size_scalar.shape)/page_index.dtype, slot_positions
    # slot_positions.shape/slot_positions.dtype -> broadcast(broadcast(page_index.shape,
    # page_size_scalar.shape), slot_positions.shape)/page_index.dtype.
    global_slot_pos = ax.dsl.add(ax.dsl.mul(page_index, page_size_scalar), slot_positions)
    # sub: valid_kv_len valid_kv_len.shape/valid_kv_len.dtype, global_slot_pos
    # broadcast(broadcast(page_index.shape, page_size_scalar.shape), slot_positions.shape)/page_index.dtype ->
    # broadcast(valid_kv_len.shape, broadcast(broadcast(page_index.shape, page_size_scalar.shape),
    # slot_positions.shape))/dtype.
    diff = ax.dsl.sub(valid_kv_len, global_slot_pos, output_dtype=dtype)
    one = ax.dsl.from_numpy(np.array([1], dtype=dtype.nptype))
    zero = ax.dsl.from_numpy(np.array([0], dtype=dtype.nptype))
    # maximum: diff diff.shape/dtype, zero [1]/dtype.nptype -> diff.shape/dtype.
    # minimum: maximum result diff.shape/dtype, one [1]/dtype.nptype -> diff.shape/dtype.
    keep = ax.dsl.minimum(ax.dsl.maximum(diff, zero), one)
    neg_bias = ax.dsl.from_numpy(np.array([3e38], dtype=dtype.nptype))
    # sub: keep diff.shape/dtype, one [1]/dtype.nptype -> diff.shape/dtype.
    # mul: sub result diff.shape/dtype, neg_bias [1]/dtype.nptype -> diff.shape/dtype.
    return ax.dsl.mul(ax.dsl.sub(keep, one), neg_bias).reshape(1, page_size)


def paged_attn_update(
    q,
    k_tiles,
    v_tiles,
    max_state,
    normalizer,
    accumulator,
    state_scores,
    active_mask=None,
    tail_mask=None,
):
    """Merge one history page or causal current block into online-softmax state.

    ``q`` is ``[query_rows, head_dim]``. K is tiled by rows and V by output
    channels. A missing ``active_mask`` denotes a complete history page and
    writes the updated maximum. A supplied additive ``[query_rows, kv_len]``
    mask denotes the final causal block, where the maximum is no longer
    consumed. Active positions are zero and inactive positions are negative.
    ``tail_mask`` is an additive ``[1, kv_len]`` mask that hides the invalid
    tail of a partially filled history page while keeping the history-page
    maximum-writing behaviour.
    """
    query_rows, head_dim = q.shape
    kv_len = sum(k_tile.shape[0] for k_tile in k_tiles)
    ax.dsl.move(max_state, r=state_scores[:, :1])
    if active_mask is None:
        state_scores = state_scores[:, : 1 + kv_len + 1]
        ax.dsl.expand(
            ax.dsl.zeros((1,), dtype=q.dtype),
            shape=(query_rows, 1),
            r=state_scores[:, -1:],
        )
    else:
        state_scores = state_scores[:, : 1 + kv_len]

    # Keep Q@K and the causal/tail masks on this 2-D slice of ``state_scores``.
    # Reshaping the same storage to 3-D before MatMul/Add can drop the alias,
    # so online-softmax then reduces uninitialized scores to Inf.
    score_rows = state_scores[:, 1 : 1 + kv_len]
    score_start = 0
    for k_tile in k_tiles:
        score_stop = score_start + k_tile.shape[0]
        if k_tile.dtype == ax.fp8_e4m3:
            ax.dsl.matmul(
                q,
                k_tile,
                transposed=True,
                w_scale=_kv_fp8_kscale(k_tile.shape[0], head_dim),
                r=score_rows[:, score_start:score_stop],
            )
        else:
            ax.dsl.matmul(q, k_tile, transposed=True, r=score_rows[:, score_start:score_stop])
        score_start = score_stop

    if active_mask is not None:
        # add: score_rows score_rows.shape/score_rows.dtype, active_mask active_mask.shape/active_mask.dtype
        # -> score_rows.shape/score_rows.dtype.
        ax.dsl.add(score_rows, active_mask, r=score_rows)
    if tail_mask is not None:
        # add: score_rows score_rows.shape/score_rows.dtype, tail_mask tail_mask.shape/tail_mask.dtype ->
        # score_rows.shape/score_rows.dtype.
        ax.dsl.add(score_rows, tail_mask, r=score_rows)

    # max: state_scores[:, :1 + kv_len] state_scores[:, :1 + kv_len].shape/state_scores[:, :1 + kv_len].dtype ->
    # reduce(state_scores[:, :1 + kv_len].shape, axis=-1, keepdim=True)/state_scores[:, :1 + kv_len].dtype.
    updated_max = ax.dsl.max(state_scores[:, : 1 + kv_len], dim=-1, keepdim=True)
    # sub: state_scores state_scores.shape/state_scores.dtype, updated_max reduce(state_scores[:, :1 +
    # kv_len].shape, axis=-1, keepdim=True)/state_scores[:, :1 + kv_len].dtype ->
    # state_scores.shape/state_scores.dtype.
    ax.dsl.sub(state_scores, updated_max, r=state_scores)
    shifted_scores = state_scores[:, 1 : 1 + kv_len].reshape(1, query_rows, kv_len)

    # Keep BF16 probabilities for P @ V and FP32 probabilities for the softmax sum.
    # exp: shifted_scores [1, query_rows, kv_len]/state_scores[:, 1:1 + kv_len].dtype -> [1, query_rows,
    # kv_len]/state_scores[:, 1:1 + kv_len].dtype.
    probabilities = ax.dsl.exp(shifted_scores)
    # exp: shifted_scores [1, query_rows, kv_len]/state_scores[:, 1:1 + kv_len].dtype -> [1, query_rows,
    # kv_len]/FP32.
    probabilities_fp32 = ax.dsl.exp(shifted_scores, output_dtype=ax.fp32)
    # sum: probabilities_fp32 [1, query_rows, kv_len]/FP32 -> [1, query_rows]/FP32.
    block_sum = ax.dsl.sum(probabilities_fp32, dim=-1, output_dtype=ax.fp32)
    # exp: state_scores[:, :1] state_scores[:, :1].shape/state_scores[:, :1].dtype -> state_scores[:,
    # :1].shape/FP32.
    previous_state_ratio = ax.dsl.exp(state_scores[:, :1], output_dtype=ax.fp32).reshape(1, query_rows)
    # mul: previous_state_ratio [1, query_rows]/FP32, normalizer normalizer.shape/normalizer.dtype ->
    # broadcast([1, query_rows], normalizer.shape)/normalizer.dtype.
    scaled_previous_sum = ax.dsl.mul(previous_state_ratio, normalizer, output_dtype=normalizer.dtype)
    # add: scaled_previous_sum broadcast([1, query_rows], normalizer.shape)/normalizer.dtype, block_sum [1,
    # query_rows]/FP32 -> normalizer.shape/normalizer.dtype.
    ax.dsl.add(scaled_previous_sum, block_sum, r=normalizer, output_dtype=normalizer.dtype)

    weighted_values = ax.dsl.create_tensor((1, query_rows, head_dim), dtype=accumulator.dtype)
    value_start = 0
    for v_tile in v_tiles:
        value_stop = value_start + v_tile.shape[1]
        if v_tile.dtype == ax.fp8_e4m3:
            ax.dsl.matmul(
                probabilities.reshape(query_rows, kv_len),
                v_tile,
                w_scale=_kv_fp8_vscale(kv_len, v_tile.shape[1]),
                r=weighted_values[:, :, value_start:value_stop].reshape(query_rows, v_tile.shape[1]),
            )
        else:
            ax.dsl.matmul(
                probabilities.reshape(query_rows, kv_len),
                v_tile,
                r=weighted_values[:, :, value_start:value_stop].reshape(query_rows, v_tile.shape[1]),
            )
        value_start = value_stop

    # mul: reshape result [1, query_rows, 1]/FP32, accumulator accumulator.shape/accumulator.dtype ->
    # broadcast([1, query_rows, 1], accumulator.shape)/FP32.
    scaled_previous_output = ax.dsl.mul(
        previous_state_ratio.reshape(1, query_rows, 1),
        accumulator,
        output_dtype=ax.fp32,
    )
    # add: scaled_previous_output broadcast([1, query_rows, 1], accumulator.shape)/FP32, weighted_values [1,
    # query_rows, head_dim]/accumulator.dtype -> accumulator.shape/accumulator.dtype.
    ax.dsl.add(
        scaled_previous_output,
        weighted_values,
        r=accumulator,
        output_dtype=accumulator.dtype,
    )

    if active_mask is None:
        minus_one = ax.dsl.from_numpy(np.full((1,), -1, dtype=max_state.dtype.nptype))
        # mul: state_scores[:, -1:] state_scores[:, -1:].shape/state_scores[:, -1:].dtype, minus_one
        # [1]/max_state.dtype.nptype -> max_state.shape/max_state.dtype.
        ax.dsl.mul(state_scores[:, -1:], minus_one, r=max_state)


def gather_rope_cos_sin(
    cos,
    sin,
    position_ids,
    query_len,
    mrope_section,
    mrope_interleaved,
    has_mrope,
    cos_sin_cache=None,
    banks=None,
):
    """Gather rotary rows, optionally from the framework's merged cache."""
    valid_tokens = position_ids.shape[-1]
    if valid_tokens < query_len:
        # Padded queries follow all valid queries, so their positions cannot
        # affect valid causal outputs. Position zero keeps RoPE gathers in range.
        padding = ax.dsl.zeros((*position_ids.shape[:-1], query_len - valid_tokens), dtype=ax.int32)
        position_ids = ax.dsl.concat(position_ids, padding, dim=len(position_ids.shape) - 1)
    if has_mrope:
        return gather_mrope_cos_sin(
            cos,
            sin,
            position_ids,
            mrope_section,
            interleaved=mrope_interleaved,
            cos_sin_cache=cos_sin_cache,
            banks=banks,
        )
    if cos_sin_cache is not None:
        rows = gather_rows(cos_sin_cache, position_ids, dim=0, banks=banks)
        half = cos_sin_cache.shape[-1] // 2
        return rows[:, :half], rows[:, half:]
    return (
        gather_rows(cos, position_ids, dim=0, banks=banks),
        gather_rows(sin, position_ids, dim=0, banks=banks),
    )


def project_component(
    x,
    input_rms,
    weight,
    weight_scale,
    weight_scale2,
    global_oc_start,
    output_channel_count,
    token_tile_size,
    name,
    banks=None,
    r=None,
):
    """Project one core's complete local Q, Q/Gate, K, or V shard.

    Q consumes each output-channel tile immediately after loading it. K and V
    keep their two local output-channel tiles resident and consume them in
    token-major order. The latter order lets both CONV jobs for one token tile
    become ready together while reusing the resident weights. Once all MatMuls
    for this component are recorded, apply the folded input RMS denominator in
    one pass. The caller owns the model-specific head layout and postprocessing.
    """
    token_count = x.shape[0] * x.shape[1]
    input_dim = x.shape[-1]
    ic_slice_factor = 2 if datatype.DType(weight.dtype).typename in _PACKED_FP4_WEIGHT_TYPENAMES else 1
    assert input_dim % ic_slice_factor == 0
    weight_oc_tile = min(
        output_channel_count,
        256
        if datatype.DType(weight.dtype).typename in ("NVFP4", "MXFP4", "NVFP4_X2", "MXFP4_X2")
        else _QKV_WEIGHT_OC_TILE,
    )
    local_oc_count = output_channel_count
    assert token_count % token_tile_size == 0
    # NVFP4 prefers OC256; a 7B Q shard of 896 = 3*256+128 leaves a shorter
    # final tile. Size each load/matmul to the actual remaining channels.
    local_oc_tiles = tuple(
        (start, min(weight_oc_tile, local_oc_count - start)) for start in range(0, local_oc_count, weight_oc_tile)
    )

    projected = ax.dsl.create_tensor(
        (x.shape[0], x.shape[1], local_oc_count),
        dtype=ax.bf16,
        name=f"{name}_projected",
    )
    projected_2d = projected.reshape(token_count, local_oc_count)
    x_2d = x.reshape(token_count, input_dim)

    weight_scale2_local = load_tile(weight_scale2, banks=banks)

    # Keep every local scale tile live before MatMulV2 starts. Loading later
    # tiles inside the weight loop lets the allocator alias them with earlier
    # MatMulV2 scratch, which serializes SDMA behind the preceding CONV wave.
    if weight_scale.shape_size > 1:
        weight_scale_tiles = []
        for local_oc_start, tile_oc in local_oc_tiles:
            global_tile_start = global_oc_start + local_oc_start
            global_oc_slice = slice(global_tile_start, global_tile_start + tile_oc)
            weight_scale_tiles.append(load_tile(weight_scale[global_oc_slice, :], banks=banks))
    else:
        weight_scale_local = load_tile(weight_scale, banks=banks)
        weight_scale_tiles = [weight_scale_local] * len(local_oc_tiles)

    reduction_tile = min(input_dim, 1024) if weight.dtype.typename in ("NVFP4", "NVFP4_X2") else input_dim

    def load_weight_tiles(local_oc_start, tile_oc):
        global_tile_start = global_oc_start + local_oc_start
        global_oc_slice = slice(global_tile_start, global_tile_start + tile_oc)
        tiles = []
        for ic_start in range(0, input_dim, reduction_tile):
            ic_stop = min(ic_start + reduction_tile, input_dim)
            # Runtime NVFP4 MatMul consumes a dense reduction tile. A column
            # view into the full-K weight has a larger row stride and corrupts
            # some channels during native FC accumulation. Load the exact DDR
            # tile directly, retaining it for all token tiles without a copy.
            weight_tile = ax.dsl.create_tensor(
                (tile_oc, (ic_stop - ic_start) // ic_slice_factor),
                dtype=weight.dtype,
                name=f"{name}_weight_oc{local_oc_start}_ic{ic_start}",
            )
            for load_start in range(ic_start, ic_stop, _QKV_WEIGHT_IC_LOAD_TILE):
                load_stop = min(load_start + _QKV_WEIGHT_IC_LOAD_TILE, ic_stop)
                source = slice(load_start // ic_slice_factor, load_stop // ic_slice_factor)
                destination = slice(
                    (load_start - ic_start) // ic_slice_factor,
                    (load_stop - ic_start) // ic_slice_factor,
                )
                load_tile(
                    weight[global_oc_slice, source],
                    r=weight_tile[:, destination],
                    banks=banks,
                )
            tiles.append((slice(ic_start, ic_stop), weight_tile))
        return tiles

    def project_tile(activation, weight_tiles, scale_tile, result):
        # [M,Kt] BF16 @ [OC,Kt] NVFP4 -> [M,OC] BF16; OC256/K1024
        # occupies 128KiB of weights and 16KiB of group-16 E4M3 scales.
        scale_group = input_dim // scale_tile.shape[-1] if scale_tile.shape_size > 1 else input_dim
        for channels, weight_tile in weight_tiles:
            scale = (
                scale_tile[
                    :,
                    channels.start // scale_group : (channels.stop + scale_group - 1) // scale_group,
                ]
                if scale_tile.shape_size > 1
                else scale_tile
            )
            # matmul: activation[:, channels] activation[:, channels].shape/activation[:,
            # channels].dtype, weight_tile weight_tile.shape/weight_tile.dtype, scale scale_tile[:,
            # channels.start // scale_group:(channels.stop + scale_group - 1) //
            # scale_group].shape/scale.dtype, weight_scale2_local
            # weight_scale2.shape/weight_scale2.dtype -> result.shape/result.dtype.
            ax.dsl.matmul(
                activation[:, channels],
                weight_tile,
                w_scale=scale,
                w_scale2=weight_scale2_local,
                transposed=True,
                output_dtype=ax.bf16,
                output_add_assign=channels.start != 0,
                r=result,
            )

    if token_tile_size == token_count:
        # Q keeps the full token dimension M and splits only output channels N:
        # load and consume all dense IC tiles before proceeding to the next
        # OC tile. FP4 uses OC256; FP8/BF16 use OC128. The last tile may be a
        # shorter remainder (e.g. 128 after three OC256 tiles).
        for tile_index, (local_oc_start, tile_oc) in enumerate(local_oc_tiles):
            local_oc_slice = slice(local_oc_start, local_oc_start + tile_oc)
            weight_tile = load_weight_tiles(local_oc_start, tile_oc)
            project_tile(
                x_2d,
                weight_tile,
                weight_scale_tiles[tile_index],
                projected_2d[:, local_oc_slice],
            )

    else:
        # K/V split both M and N:
        #   [M=token_tile_size, K=input_dim] @ [N=OC128, K=input_dim]^T.
        # Keep the local KV weights resident across the M128 token tiles.
        # Record token-major so independent M/OC shards can use the CONV EUs.
        resident_tiles = [
            (
                load_weight_tiles(local_oc_start, tile_oc),
                weight_scale_tiles[tile_index],
                local_oc_start,
                tile_oc,
            )
            for tile_index, (local_oc_start, tile_oc) in enumerate(local_oc_tiles)
        ]
        for token_start in range(0, token_count, token_tile_size):
            token_slice = slice(token_start, token_start + token_tile_size)
            for weight_tile, weight_scale_tile, local_oc_start, tile_oc in resident_tiles:
                local_oc_slice = slice(local_oc_start, local_oc_start + tile_oc)
                project_tile(
                    x_2d[token_slice, :],
                    weight_tile,
                    weight_scale_tile,
                    projected_2d[token_slice, local_oc_slice],
                )

    destination = projected if r is None else r.reshape(*projected.shape)
    # div: projected [x.shape[0], x.shape[1], local_oc_count]/BF16, input_rms input_rms.shape/input_rms.dtype ->
    # [x.shape[0], x.shape[1], local_oc_count]/BF16.
    return ax.dsl.div(projected, input_rms, output_dtype=ax.bf16, r=destination)


def prepare_shared_projection_input(
    x,
    input_norm_weight,
    query_row_slice,
    residual,
    post_residual_addition,
    query_indices=None,
    output=None,
    banks=None,
):
    """Load residual rows and prepare the folded-RMSNorm projection input."""
    query_len = x.shape[1] if query_indices is None else query_indices.shape_size
    tile_shape = (1, query_len, x.shape[-1])
    memory_type = ax.MemoryType.SHARED_OCM
    shared_output = (
        output
        if output is not None and output.memory_type != ax.MemoryType.DDR
        else ax.dsl.create_tensor(tile_shape, x.dtype, memory_type, name="paged_prefill_output")
    )
    if input_norm_weight is None:
        assert query_indices is None and residual is None and post_residual_addition is None
        scaled_x = ax.dsl.create_tensor(tile_shape, x.dtype, memory_type, name="paged_prefill_x_scaled")
        input_rms = ax.dsl.create_tensor((1, query_len, 1), ax.fp32, memory_type, name="paged_prefill_x_rms")
        local_rows = query_row_slice[1].stop - query_row_slice[1].start
        ax.dsl.move(ax.dsl.zeros((1, local_rows, x.shape[-1]), x.dtype), r=shared_output[query_row_slice])
        if x.memory_type == ax.MemoryType.DDR:
            load_tile(
                x[query_row_slice].reshape(-1, x.shape[-1]),
                r=scaled_x[query_row_slice].reshape(-1, x.shape[-1]),
                banks=banks,
            )
        else:
            ax.dsl.move(x[query_row_slice], r=scaled_x[query_row_slice])
        ax.dsl.move(ax.dsl.full((1, local_rows, 1), ax.fp32, 1.0), r=input_rms[query_row_slice])
        for tensor in (shared_output, scaled_x, input_rms):
            axd.pub(tensor)
            axd.sub(tensor)
        return shared_output, scaled_x, input_rms
    if query_indices is None:
        local_x_rows = shared_output[query_row_slice]
        if x.memory_type == ax.MemoryType.DDR:
            load_tile(
                x[query_row_slice].reshape(-1, x.shape[-1]),
                r=local_x_rows.reshape(-1, x.shape[-1]),
                banks=banks,
            )
        else:
            ax.dsl.move(x[query_row_slice], r=local_x_rows)
    else:
        rows = query_indices[query_row_slice[1]]
        local_x_rows = gather_rows(
            x.reshape(-1, x.shape[-1]),
            rows,
            dim=0,
            r=shared_output[query_row_slice].reshape(rows.shape_size, x.shape[-1]),
            banks=banks,
        ).reshape(1, rows.shape_size, x.shape[-1])
    if residual is not None:
        # add: local_x_rows local_x_rows.shape/local_x_rows.dtype, load_tile(residual[query_row_slice],
        # banks=banks) if query_indices is None else gather_rows(residual.reshape(-1, x.shape[-1]), rows,
        # dim=0, banks=banks).reshape(*local_x_rows.shape)
        # residual[query_row_slice].shape/residual[query_row_slice].dtype ->
        # local_x_rows.shape/local_x_rows.dtype.
        ax.dsl.add(
            local_x_rows,
            (
                load_tile(residual[query_row_slice], banks=banks)
                if query_indices is None
                else gather_rows(residual.reshape(-1, x.shape[-1]), rows, dim=0, banks=banks).reshape(
                    *local_x_rows.shape
                )
            ),
            r=local_x_rows,
        )
    if post_residual_addition is not None:
        # add: local_x_rows local_x_rows.shape/local_x_rows.dtype,
        # load_tile(post_residual_addition[query_row_slice], banks=banks) if query_indices is None else
        # gather_rows(post_residual_addition.reshape(-1, x.shape[-1]), rows, dim=0,
        # banks=banks).reshape(*local_x_rows.shape)
        # post_residual_addition[query_row_slice].shape/post_residual_addition[query_row_slice].dtype ->
        # local_x_rows.shape/local_x_rows.dtype.
        ax.dsl.add(
            local_x_rows,
            (
                load_tile(post_residual_addition[query_row_slice], banks=banks)
                if query_indices is None
                else gather_rows(
                    post_residual_addition.reshape(-1, x.shape[-1]),
                    rows,
                    dim=0,
                    banks=banks,
                ).reshape(*local_x_rows.shape)
            ),
            r=local_x_rows,
        )
    input_norm_weight = load_tile(input_norm_weight, banks=banks)
    scaled_x = ax.dsl.create_tensor(
        tile_shape,
        x.dtype,
        memory_type,
        name="paged_prefill_x_scaled",
    )
    input_rms = ax.dsl.create_tensor(
        (1, query_len, 1),
        ax.fp32,
        memory_type,
        name="paged_prefill_x_rms",
    )
    # mul: local_x_rows local_x_rows.shape/local_x_rows.dtype, input_norm_weight
    # input_norm_weight.shape/input_norm_weight.dtype ->
    # scaled_x[query_row_slice].shape/scaled_x[query_row_slice].dtype.
    ax.dsl.mul(local_x_rows, input_norm_weight, r=scaled_x[query_row_slice])
    rmsnorm_sqrt(x=local_x_rows, r=input_rms[query_row_slice])
    for tensor in (shared_output, scaled_x, input_rms):
        axd.pub(tensor)
        axd.sub(tensor)
    return shared_output, scaled_x, input_rms


def _load_kv_head_page(cache, physical_page, head, *, banks):
    if cache.shape[2] == _KV_PAGE_SIZE and cache.shape[3] < _KV_PAGE_SIZE:
        page_size, kv_heads, head_dim = cache.shape[2], cache.shape[3], cache.shape[4]
        token_row_offsets = np.arange(page_size, dtype=np.int32) * kv_heads + head
        k_row_offsets = ax.dsl.from_numpy(token_row_offsets)
        v_row_offsets = ax.dsl.from_numpy(page_size * kv_heads + token_row_offsets)
        page_row_stride = ax.dsl.from_numpy(np.array([2 * page_size * kv_heads], dtype=np.int32))
        page_row_base = ax.dsl.mul(physical_page, page_row_stride, high_precision=True, output_dtype=ax.uint32)
        flat_cache = cache.reshape(-1, head_dim)
        k_page = gather_rows(flat_cache, ax.dsl.add(page_row_base, k_row_offsets, output_dtype=ax.uint32), dim=0, banks=banks)
        v_page = gather_rows(flat_cache, ax.dsl.add(page_row_base, v_row_offsets, output_dtype=ax.uint32), dim=0, banks=banks)
        return k_page, v_page
    kv = load_tile(cache[:, :, head : head + 1], index=physical_page, banks=banks, kv_page=True)
    head_shape = cache.shape[-2:]
    return kv[0:1].reshape(*head_shape), kv[1:2].reshape(*head_shape)


def paged_flash_attention(
    q,
    k,
    v,
    paged_kv_cache,
    indices,
    page_start,
    history_page_count,
    kv_head_start,
    banks=None,
    is_causal=True,
    valid_kv_len=None,
    sliding_window_pages=None,
):
    """Update all local Q-head states over history and current KV.

    Complete history pages need no causal mask: every history token precedes
    every query token. The current query block has a causal bias. Independent
    per-head state tensors expose the parallel head chains to the scheduler.
    """
    query_len, q_head_count, head_dim = q.shape
    kv_head_count = k.shape[1]
    assert v.shape == k.shape
    assert q_head_count % kv_head_count == 0
    kv_repeat = q_head_count // kv_head_count

    if (
        banks
        and banks.get(("pointer", paged_kv_cache.name), False)
        and ("kv_layer_base", paged_kv_cache.name) not in banks
    ):
        _, (page_base, _, _) = banks[paged_kv_cache.name]
        # add: local page IDs [P_req] S32 + layer base [1] U32 -> global IDs [P_req] U32.
        indices = ax.dsl.add(indices, page_base, output_dtype=ax.uint32)
        # Reads now use global page IDs. Keep the pointer marker for Gather;
        # the caller's banks still translate local coordinates for KV writes.
        banks = {name: value for name, value in banks.items() if name != paged_kv_cache.name}

    active_mask_np = np.zeros((query_len, query_len), dtype=q.dtype.nptype)
    if is_causal:
        active_mask_np[np.triu_indices(query_len, k=1)] = -3e38
    slot_positions = None
    page_size_scalar = None
    if valid_kv_len is not None:
        if valid_kv_len.memory_type == ax.MemoryType.DDR:
            valid_kv_len = load_tile(valid_kv_len, banks=banks)
        slot_positions = ax.dsl.from_numpy(np.arange(_KV_PAGE_SIZE, dtype=np.int32).reshape(1, _KV_PAGE_SIZE))
        page_size_scalar = ax.dsl.full((1,), ax.int32, _KV_PAGE_SIZE)

    page_index = ax.dsl.zeros((1,), dtype=ax.int32)
    range_start = ax.dsl.zeros((1,), dtype=ax.int32)
    if sliding_window_pages is not None and sliding_window_pages > 0:
        win_p = ax.dsl.full((1,), ax.int32, int(sliding_window_pages))
        range_start = ax.dsl.maximum(
            ax.dsl.sub(history_page_count, win_p, output_dtype=ax.int32),
            ax.dsl.zeros((1,), dtype=ax.int32),
        )
    range_step = ax.dsl.from_numpy(np.ones((1,), dtype=np.int32))

    # GQA Group-Batching fast path for small verify/draft queries (e.g. T=8, kv_repeat=4 -> M=32):
    # Folds all kv_repeat Q heads sharing one KV head into the MatMul M dimension with zero transpose,
    # cutting MatMul/Exp/Max/Sub launches and OCM workspaces by kv_repeat (4x).
    if query_len <= 16 and kv_repeat > 1:
        group_rows = query_len * kv_repeat
        group_mask = ax.dsl.from_numpy(np.repeat(active_mask_np, kv_repeat, axis=0))
        states = []
        packed_attention_workspaces = []
        for local_kv_head in range(kv_head_count):
            states.extend(
                (
                    ax.dsl.full((group_rows, 1), dtype=q.dtype, fill_value=-3e38),
                    ax.dsl.zeros((1, group_rows), dtype=ax.fp32),
                    ax.dsl.zeros((1, group_rows, head_dim), dtype=q.dtype),
                )
            )
            packed_attention_workspaces.append(
                ax.dsl.create_tensor(
                    (group_rows, 1 + _KV_PAGE_SIZE + 1),
                    dtype=q.dtype,
                    name=f"paged_attn_group_scores_kv{local_kv_head}",
                )
            )

        q_groups = []
        for local_kv_head in range(kv_head_count):
            qh0 = local_kv_head * kv_repeat
            if kv_head_count == 1:
                q_groups.append(q.reshape(group_rows, head_dim))
            else:
                qg = ax.dsl.create_tensor((query_len, kv_repeat, head_dim), dtype=q.dtype, name=f"q_group_kv{local_kv_head}")
                ax.dsl.move(q[:, qh0 : qh0 + kv_repeat, :], r=qg)
                q_groups.append(qg.reshape(group_rows, head_dim))

        def group_page_loop_body(
            page_index,
            paged_kv_cache,
            paged_kv_indices,
            page_start,
            *rest,
        ):
            q_gs = rest[:kv_head_count]
            kv_states = rest[kv_head_count:]
            physical_page = gather_rows(paged_kv_indices, page_start + page_index, dim=0, banks=banks)
            kv_page_heads = [
                _load_kv_head_page(paged_kv_cache, physical_page, kv_head_start + local_kv_head, banks=banks)
                for local_kv_head in range(kv_head_count)
            ]
            tail_mask = _history_tail_mask(
                page_index,
                slot_positions,
                page_size_scalar,
                valid_kv_len,
                _KV_PAGE_SIZE,
                q.dtype,
            )
            for local_kv_head in range(kv_head_count):
                k_page, v_page = kv_page_heads[local_kv_head]
                max_state, normalizer_state, accumulator_state = kv_states[local_kv_head * 3 : local_kv_head * 3 + 3]
                paged_attn_update(
                    q_gs[local_kv_head],
                    (k_page,),
                    (v_page,),
                    max_state,
                    normalizer_state,
                    accumulator_state,
                    packed_attention_workspaces[local_kv_head],
                    tail_mask=tail_mask,
                )
            return (
                paged_kv_cache,
                paged_kv_indices,
                page_start,
                *q_gs,
                *kv_states,
            )

        loop_results = ax.dsl.range(
            page_index,
            range_start,
            history_page_count,
            range_step,
            group_page_loop_body,
            paged_kv_cache,
            indices,
            page_start,
            *q_groups,
            *states,
            unroll_factor=_PAGE_UNROLL_FACTOR,
        )
        final_states = loop_results[-3 * kv_head_count :]
        attention = ax.dsl.create_tensor((query_len, q_head_count * head_dim), dtype=q.dtype, name="prefill_attention")
        for local_kv_head in range(kv_head_count):
            qh0 = local_kv_head * kv_repeat
            max_state, normalizer, accumulator = final_states[local_kv_head * 3 : local_kv_head * 3 + 3]
            paged_attn_update(
                q_groups[local_kv_head],
                (k[:, local_kv_head : local_kv_head + 1, :].reshape(query_len, head_dim),),
                (v[:, local_kv_head : local_kv_head + 1, :].reshape(query_len, head_dim),),
                max_state,
                normalizer,
                accumulator,
                packed_attention_workspaces[local_kv_head][:, : 1 + query_len],
                group_mask,
            )
            ch0 = qh0 * head_dim
            ch1 = (qh0 + kv_repeat) * head_dim
            if kv_head_count == 1:
                target = attention.reshape(1, group_rows, head_dim)
                ax.dsl.div(accumulator, normalizer.reshape(1, group_rows, 1), r=target)
            else:
                gout = ax.dsl.div(accumulator, normalizer.reshape(1, group_rows, 1), output_dtype=q.dtype).reshape(query_len, kv_repeat * head_dim)
                ax.dsl.move(gout, r=attention[:, ch0:ch1])
        return attention

    active_mask = ax.dsl.from_numpy(active_mask_np)
    # Per head: max [T,1] BF16, normalizer [1,T] FP32, output [1,T,D] BF16.
    states = []
    for local_q_head in range(q_head_count):
        states.extend(
            (
                ax.dsl.full((query_len, 1), dtype=q.dtype, fill_value=-3e38),
                ax.dsl.zeros((1, query_len), dtype=ax.fp32),
                ax.dsl.zeros((1, query_len, head_dim), dtype=q.dtype),
            )
        )

    packed_attention_workspaces = []
    for local_q_head in range(q_head_count):
        packed_attention_workspaces.append(
            ax.dsl.create_tensor(
                (query_len, 1 + _KV_PAGE_SIZE + 1),
                dtype=q.dtype,
                name=f"paged_attn_state_scores_h{local_q_head}",
            )
        )

    def page_loop_body(
        page_index,
        paged_kv_cache,
        paged_kv_indices,
        page_start,
        q,
        *head_states,
    ):
        physical_page = gather_rows(paged_kv_indices, page_start + page_index, dim=0, banks=banks)

        kv_page_heads = [
            _load_kv_head_page(paged_kv_cache, physical_page, kv_head_start + local_kv_head, banks=banks)
            for local_kv_head in range(kv_head_count)
        ]

        tail_mask = _history_tail_mask(
            page_index,
            slot_positions,
            page_size_scalar,
            valid_kv_len,
            _KV_PAGE_SIZE,
            q.dtype,
        )
        for local_q_head in range(q_head_count):
            local_kv_head = local_q_head // kv_repeat
            q_head = q[:, local_q_head : local_q_head + 1, :].reshape(query_len, head_dim)
            k_page, v_page = kv_page_heads[local_kv_head]
            max_state, normalizer_state, accumulator_state = head_states[local_q_head * 3 : local_q_head * 3 + 3]
            paged_attn_update(
                q_head,
                (k_page,),
                (v_page,),
                max_state,
                normalizer_state,
                accumulator_state,
                packed_attention_workspaces[local_q_head],
                tail_mask=tail_mask,
            )

        return (
            paged_kv_cache,
            paged_kv_indices,
            page_start,
            q,
            *head_states,
        )

    loop_results = ax.dsl.range(
        page_index,
        range_start,
        history_page_count,
        range_step,
        page_loop_body,
        paged_kv_cache,
        indices,
        page_start,
        q,
        *states,
        unroll_factor=_PAGE_UNROLL_FACTOR,
    )
    final_states = loop_results[-3 * q_head_count :]
    attention = ax.dsl.create_tensor((query_len, q_head_count * head_dim), dtype=q.dtype, name="prefill_attention")
    for local_q_head in range(q_head_count):
        local_kv_head = local_q_head // kv_repeat
        max_state, normalizer, accumulator = final_states[local_q_head * 3 : local_q_head * 3 + 3]
        paged_attn_update(
            q[:, local_q_head : local_q_head + 1, :].reshape(query_len, head_dim),
            (k[:, local_kv_head : local_kv_head + 1, :].reshape(query_len, head_dim),),
            (v[:, local_kv_head : local_kv_head + 1, :].reshape(query_len, head_dim),),
            max_state,
            normalizer,
            accumulator,
            packed_attention_workspaces[local_q_head][:, : 1 + query_len],
            active_mask,
        )
        target = attention[:, local_q_head * head_dim : (local_q_head + 1) * head_dim].reshape(1, query_len, head_dim)
        ax.dsl.div(accumulator, normalizer.reshape(1, query_len, 1), r=target)

    return attention


def project_attention_output(
    attention,
    weight,
    weight_scale,
    weight_scale2,
    shared_output,
    output_dtype,
    core_id,
    core_count,
    global_ic_start,
    hidden_dim_per_core,
    banks=None,
):
    """Project a contiguous local head shard and add it to output banks."""
    query_len, local_input_dim = attention.shape
    ic_slice_factor = 2 if datatype.DType(weight.dtype).typename in _PACKED_FP4_WEIGHT_TYPENAMES else 1
    weight_input_dim = local_input_dim // ic_slice_factor
    # Bound each resident weight tile to about 1MiB on every supported grid.
    capacity_oc = (8 * 1024 * 1024) // (weight_input_dim * weight.dtype.num_bits)
    oc_tile = min(hidden_dim_per_core, max(128, min(1024, capacity_oc // 128 * 128)))
    weight_ic = slice(
        global_ic_start // ic_slice_factor,
        (global_ic_start + local_input_dim) // ic_slice_factor,
    )
    weight_scale2_local = load_tile(weight_scale2, banks=banks)
    for reduction_round in range(core_count):
        target_shard = (core_id + reduction_round) % core_count
        shard_start = target_shard * hidden_dim_per_core
        for local_oc in range(0, hidden_dim_per_core, oc_tile):
            oc_count = min(oc_tile, hidden_dim_per_core - local_oc)
            target_slice = slice(shard_start + local_oc, shard_start + local_oc + oc_count)
            local_weight = load_tile(weight[target_slice, weight_ic], banks=banks)
            if weight_scale.shape_size == 1:
                local_scale = load_tile(weight_scale, banks=banks)
            elif weight_scale.shape[-1] == 1:
                local_scale = load_tile(weight_scale[target_slice, :], banks=banks)
            else:
                scale_group = weight.shape[-1] * ic_slice_factor // weight_scale.shape[-1]
                group_slice = slice(
                    global_ic_start // scale_group,
                    (global_ic_start + local_input_dim) // scale_group,
                )
                local_scale = load_tile(weight_scale[target_slice, group_slice], banks=banks)
            # matmul: [T,IC] BF16 @ [OC,IC] FP4/BF16 -> [T,OC] output_dtype.
            projected = ax.dsl.matmul(
                attention,
                local_weight,
                w_scale=local_scale,
                w_scale2=weight_scale2_local,
                transposed=True,
                output_dtype=output_dtype,
            )
            # Keep projection independent of the shared accumulator so the
            # next MatMul can overlap this BF16 NMC update.
            contribution = projected.reshape(1, query_len, oc_count)
            residual = shared_output[:, :, target_slice]
            # move-add: contribution and residual [1,T,OC] output_dtype -> residual.
            ax.dsl.move(contribution, r=residual, op="add")
        axd.pub(shared_output)
        axd.sub(shared_output)


def prefill_attention_tile(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    query_indices=None,
    valid_tokens=None,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    cache_location=None,
    kv_write_page_cursor,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    kv_page_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    core_id,
    core_count,
    banks=None,
    is_causal=True,
    valid_kv_len=None,
    store_kv=True,
    sliding_window_pages=None,
):
    """Record one bounded page of head-sharded attention.

    The graph has four stages: row-parallel input preparation, head-sharded Q
    projection, paged attention, and IC-sharded output projection with residual
    accumulation. K/V projections are head-sharded when there are at least as
    many KV heads as cores; otherwise adjacent cores share one projection.
    This fragment processes query lengths 128 and 256; single-token decode remains owned
    by the decode kernel. Optional gated Q rows use per-head [Q, Gate] packing,
    and partial RoPE rotates only the prefix selected by
    ``partial_rotary_factor``.
    """
    batch_size, total_query_len, hidden_dim = x.shape
    query_len = total_query_len if query_indices is None else query_indices.shape_size
    head_dim = q_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_gate_row_factor = 2 if attn_output_gate else 1
    assert w_q.shape[0] % (q_gate_row_factor * head_dim) == 0
    q_head_count = w_q.shape[0] // (q_gate_row_factor * head_dim)
    kv_head_count = w_k.shape[0] // head_dim

    assert _PAGE_UNROLL_FACTOR > 0
    assert batch_size == 1
    assert indptr.shape == (2,)
    assert query_len in _SUPPORTED_QUERY_LENGTHS
    assert paged_kv_cache.shape[1] == 2
    assert paged_kv_cache.shape[2:4] in ((kv_head_count, _KV_PAGE_SIZE), (_KV_PAGE_SIZE, kv_head_count))
    assert paged_kv_cache.dtype in (ax.bf16, ax.fp8_e4m3)
    assert w_k.shape == w_v.shape
    assert q_head_count % kv_head_count == 0
    assert hidden_dim % core_count == 0
    assert query_len % core_count == 0
    assert output.shape == x.shape
    shared_kv_projection = kv_head_count < core_count
    if shared_kv_projection:
        assert core_count % kv_head_count == 0
        kv_heads_per_core = 1
        kv_head_start = core_id // (core_count // kv_head_count)
        pair_rank = core_id % (core_count // kv_head_count)
        q_head_start, q_heads_per_core = _shared_kv_query_head_range(core_id, q_head_count, kv_head_count, core_count)
    else:
        assert q_head_count % core_count == 0
        assert kv_head_count % core_count == 0
        q_heads_per_core = q_head_count // core_count
        q_head_start = core_id * q_heads_per_core
        kv_heads_per_core = kv_head_count // core_count
        kv_head_start = core_id * kv_heads_per_core
        pair_rank = 0
    assert q_heads_per_core % kv_heads_per_core == 0 or shared_kv_projection
    assert paged_kv_cache.shape[4:] == (head_dim,)
    if store_kv and cache_location is None:
        assert kv_page_out.shape == (2, _KV_PAGE_SIZE, kv_head_count, head_dim)
        assert kv_page_out.dtype == ax.bf16
    assert 0 < partial_rotary_factor <= 1.0
    assert rotary_dim % 2 == 0
    if cos_sin_cache is None:
        assert cos.shape[-1] == sin.shape[-1] == rotary_dim // 2
    else:
        assert cos_sin_cache.shape[-1] == rotary_dim

    query_rows_per_core = query_len // core_count
    query_row_start = core_id * query_rows_per_core
    query_row_slice = (
        slice(None),
        slice(query_row_start, query_row_start + query_rows_per_core),
        slice(None),
    )
    hidden_dim_per_core = hidden_dim // core_count

    # Stage 1: row-parallel input preparation. The shared tensors become
    # complete after the helper's barrier and serve both Q/K/V and residual.
    shared_output, shared_x_scaled, shared_x_rms = prepare_shared_projection_input(
        x,
        x_norm_w,
        query_row_slice,
        residual,
        post_residual_addition,
        query_indices,
        output,
        banks=banks,
    )

    q_head_stop = q_head_start + q_heads_per_core
    q_gate_dim_slice = slice(
        q_head_start * q_gate_row_factor * head_dim,
        q_head_stop * q_gate_row_factor * head_dim,
    )
    kv_head_stop = kv_head_start + kv_heads_per_core
    kv_dim_slice = slice(kv_head_start * head_dim, kv_head_stop * head_dim)

    q_norm_w = load_tile(q_norm_w, banks=banks)
    k_norm_w = load_tile(k_norm_w, banks=banks)
    indptr = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    indices = load_tile(indices, banks=banks) if indices.memory_type == ax.MemoryType.DDR else indices
    if store_kv and cache_location is None:
        kv_write_page_cursor_u32 = load_tile(kv_write_page_cursor, banks=banks)
    if query_indices is not None:
        position_ids = gather_rows(position_ids, query_indices, dim=1 if has_mrope else 0, banks=banks)
    elif position_ids.memory_type == ax.MemoryType.DDR:
        position_ids = load_tile(position_ids, banks=banks)

    page_start_value = indptr[:1]
    history_page_count = indptr[1:2] - page_start_value

    # A slice view does not retain a stable base address across AX8860 Range
    # runtime re-entry. Materialize only the page-table start; computed scalar
    # results can be consumed directly and do not need loop-carried aliases.
    page_start = ax.dsl.create_tensor(page_start_value.shape, dtype=page_start_value.dtype)
    ax.dsl.move(x=page_start_value, r=page_start)

    rope_cos, rope_sin = gather_rope_cos_sin(
        cos,
        sin,
        position_ids,
        query_len,
        mrope_section,
        mrope_interleaved,
        has_mrope,
        cos_sin_cache,
        banks=banks,
    )

    # Stage 2: OC-parallel Q/K/V projection. Gated checkpoints keep each
    # head's Q and Gate rows adjacent, so one packed projection preserves the
    # checkpoint layout without host-side repacking.
    projected_q_gate = project_component(
        shared_x_scaled,
        shared_x_rms,
        w_q,
        w_scale_q,
        w_scale2_q,
        q_gate_dim_slice.start,
        q_gate_dim_slice.stop - q_gate_dim_slice.start,
        query_len,
        "q_gate" if attn_output_gate else "q",
        banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(query_len, q_heads_per_core, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(query_len, q_heads_per_core, head_dim)
        gate = None

    if shared_kv_projection:
        # The even core in each pair computes one K/V projection and publishes it to its partner.
        shared_projected_k = [
            ax.dsl.create_tensor(
                (query_len, 1, head_dim),
                x.dtype,
                ax.MemoryType.SHARED_OCM,
                name=f"shared_projected_k_h{kv_head}",
            )
            for kv_head in range(kv_head_count)
        ]
        shared_projected_v = [
            ax.dsl.create_tensor(
                (query_len, 1, head_dim),
                x.dtype,
                ax.MemoryType.SHARED_OCM,
                name=f"shared_projected_v_h{kv_head}",
            )
            for kv_head in range(kv_head_count)
        ]
        if pair_rank == 0:
            project_component(
                shared_x_scaled,
                shared_x_rms,
                w_k,
                w_scale_k,
                w_scale2_k,
                kv_dim_slice.start,
                head_dim,
                min(_KV_PROJECTION_TOKEN_TILE, query_len),
                "k",
                banks=banks,
                r=shared_projected_k[kv_head_start],
            )
            project_component(
                shared_x_scaled,
                shared_x_rms,
                w_v,
                w_scale_v,
                w_scale2_v,
                kv_dim_slice.start,
                head_dim,
                min(_KV_PROJECTION_TOKEN_TILE, query_len),
                "v",
                banks=banks,
                r=shared_projected_v[kv_head_start],
            )
        for tensor in (*shared_projected_k, *shared_projected_v):
            axd.pub(tensor)
        for tensor in (*shared_projected_k, *shared_projected_v):
            axd.sub(tensor)

        projected_k = shared_projected_k[kv_head_start]
        v = shared_projected_v[kv_head_start]
    else:
        projected_k = project_component(
            shared_x_scaled,
            shared_x_rms,
            w_k,
            w_scale_k,
            w_scale2_k,
            kv_dim_slice.start,
            kv_heads_per_core * head_dim,
            min(_KV_PROJECTION_TOKEN_TILE, query_len),
            "k",
            banks=banks,
        ).reshape(query_len, kv_heads_per_core, head_dim)
        v = project_component(
            shared_x_scaled,
            shared_x_rms,
            w_v,
            w_scale_v,
            w_scale2_v,
            kv_dim_slice.start,
            kv_heads_per_core * head_dim,
            min(_KV_PROJECTION_TOKEN_TILE, query_len),
            "v",
            banks=banks,
        ).reshape(query_len, kv_heads_per_core, head_dim)

    projected_k = projected_k.reshape(query_len, kv_heads_per_core, head_dim)
    # Qwen3 RMSNorms Q/K. Qwen2 has no QK norm: scale Q by 1/sqrt(head_dim),
    # carried in q_norm_w, and add the per-core projection bias before RoPE.
    # Shared-KV cores each add their own Q bias; every core adds the assembled
    # K/V bias after the pair publishes the projected head.
    if b_q is not None and not attn_output_gate:
        projected_q = ax.dsl.add(
            projected_q,
            load_tile(b_q[q_gate_dim_slice], banks=banks).reshape(1, q_heads_per_core, head_dim),
        )
    if b_k is not None:
        projected_k = ax.dsl.add(
            projected_k,
            load_tile(b_k[kv_dim_slice], banks=banks).reshape(1, kv_heads_per_core, head_dim),
        )
    if b_v is not None:
        v = ax.dsl.add(
            v,
            load_tile(b_v[kv_dim_slice], banks=banks).reshape(1, kv_heads_per_core, head_dim),
        )
    if apply_qk_norm:
        normalized_k = rmsnorm(projected_k, k_norm_w)
        normalized_q = rmsnorm(projected_q, q_norm_w)
    else:
        normalized_k = projected_k
        normalized_q = ax.dsl.mul(projected_q, q_norm_w, output_dtype=projected_q.dtype)
    k = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="k")
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)

    # K is the final producer on the Q@K critical path. Record its postprocess
    # before Q so the scheduler prioritizes K once its projection completes;
    # Q is ready earlier and can use otherwise idle TENG slots in the meantime.
    q = ax.dsl.create_tensor(projected_q.shape, dtype=ax.bf16, name="q")
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)

    # Flatten token/head into cache rows and scatter the runtime-selected rows
    # directly to DDR. Each core owns disjoint row indices, so this uses the
    # existing AxScatter path without requiring strided DynamicSt support.
    if store_kv and (not shared_kv_projection or pair_rank == 0):
        if cache_location is not None:
            store_paged_kv(k, paged_kv_cache, cache_location, 0, kv_head_start, banks=banks, valid_tokens=valid_tokens)
            store_paged_kv(v, paged_kv_cache, cache_location, 1, kv_head_start, banks=banks, valid_tokens=valid_tokens)
        else:
            local_kv_row_indices = (
                np.arange(query_len, dtype=np.uint32)[:, None] * kv_head_count
                + np.arange(kv_head_start, kv_head_stop, dtype=np.uint32)[None, :]
            ).reshape(-1)
            # add: kv_write_page_cursor_u32 * ax.dsl.from_numpy(np.array([kv_head_count],
            # dtype=np.uint32)) kv_write_page_cursor_u32.shape/kv_write_page_cursor_u32.dtype,
            # from_numpy result local_kv_row_indices.shape/np.arange(query_len, dtype=np.uint32)[:,
            # None].dtype -> broadcast(kv_write_page_cursor_u32.shape,
            # local_kv_row_indices.shape)/kv_write_page_cursor_u32.dtype.
            kv_write_row_indices = ax.dsl.add(
                kv_write_page_cursor_u32 * ax.dsl.from_numpy(np.array([kv_head_count], dtype=np.uint32)),
                ax.dsl.from_numpy(local_kv_row_indices),
            )
            for kv_plane, projected_kv in enumerate((k, v)):
                cache_rows = kv_page_out[kv_plane : kv_plane + 1].reshape(_KV_PAGE_SIZE * kv_head_count, head_dim)
                scatter_rows(
                    projected_kv.reshape(query_len * kv_heads_per_core, head_dim),
                    kv_write_row_indices,
                    dim=0,
                    r=cache_rows,
                    banks=banks,
                )

    # Stage 3: statically expanded, head-parallel paged FlashAttention.
    local_attention_heads = paged_flash_attention(
        q,
        k,
        v,
        paged_kv_cache,
        indices,
        page_start,
        history_page_count,
        kv_head_start,
        banks=banks,
        is_causal=is_causal,
        valid_kv_len=valid_kv_len,
        sliding_window_pages=sliding_window_pages,
    )
    if gate is not None:
        # Gate rows are strided views of packed [Q, Gate] projections.
        # Sigmoid produces contiguous [T,H,D] BF16 before the view is flattened.
        # sigmoid: gate gate.shape/gate.dtype -> gate.shape/x.dtype.
        gate = ax.dsl.sigmoid(gate, output_dtype=x.dtype).reshape(query_len, q_heads_per_core * head_dim)
        # mul: local_attention_heads local_attention_heads.shape/local_attention_heads.dtype, gate
        # [query_len, q_heads_per_core * head_dim]/x.dtype ->
        # local_attention_heads.shape/local_attention_heads.dtype.
        ax.dsl.mul(
            local_attention_heads,
            gate,
            r=local_attention_heads,
            output_dtype=x.dtype,
        )

    # Stage 4: consume all local head channels in each W_o projection and add
    # the complete per-core contribution to each residual bank through NMC.
    project_attention_output(
        local_attention_heads,
        w_o,
        w_scale_o,
        w_scale2_o,
        shared_output,
        output.dtype,
        core_id,
        core_count,
        q_head_start * head_dim,
        hidden_dim_per_core,
        banks=banks,
    )

    # NMC completion is not a normal tensor producer edge. Close all remote
    # additions before the participating cores store disjoint output shards.
    axd.pub(shared_output)
    axd.sub(shared_output)
    if query_indices is None:
        if output.memory_type == ax.MemoryType.DDR:
            store_tile(x=shared_output[query_row_slice], r=output[query_row_slice], banks=banks)
    else:
        # Close every NMC contributor before the next tile reuses shared storage.
        axd.pub(shared_output)
        axd.sub(shared_output)
        axd.pub(paged_kv_cache)
        axd.sub(paged_kv_cache)
        scatter_rows(
            shared_output[query_row_slice].reshape(query_rows_per_core, hidden_dim),
            query_indices[query_row_slice[1]],
            dim=0,
            r=output.reshape(total_query_len, hidden_dim),
            banks=banks,
        )
    return output, kv_page_out



def dflash_store_context_kv(
    shared_ctx_scaled,
    shared_ctx_rms,
    *,
    position_ids,
    cache_location,
    valid_tokens,
    paged_kv_cache,
    w_k,
    w_scale_k,
    w_scale2_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    cos,
    sin,
    cos_sin_cache=None,
    partial_rotary_factor=1.0,
    apply_qk_norm=True,
    core_id,
    core_count,
    banks=None,
):
    """Project pre-normalized DFlash target context features into paged KV cache.

    Matches Qwen3DFlashAttention: target_hidden (already normalized by
    DFlashDraftModel.hidden_norm, NOT layer input_layernorm) is projected by
    each layer's k_proj (+ k_norm + RoPE) and v_proj, then scattered into
    paged_kv_cache at cache_location (up to valid_tokens rows).
    """
    ctx_len = shared_ctx_scaled.shape[1]
    head_dim = k_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    kv_head_count = w_k.shape[0] // head_dim
    assert kv_head_count % core_count == 0
    kv_heads_per_core = kv_head_count // core_count
    kv_head_start = core_id * kv_heads_per_core
    kv_dim_start = kv_head_start * head_dim

    k_norm_local = load_tile(k_norm_w, banks=banks)
    pos_local = load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    rope_cos, rope_sin = gather_rope_cos_sin(
        cos,
        sin,
        pos_local,
        ctx_len,
        (16, 24, 24),
        False,
        False,
        cos_sin_cache,
        banks=banks,
    )
    projected_k = project_component(
        shared_ctx_scaled,
        shared_ctx_rms,
        w_k,
        w_scale_k,
        w_scale2_k,
        kv_dim_start,
        kv_heads_per_core * head_dim,
        min(_KV_PROJECTION_TOKEN_TILE, ctx_len),
        "dflash_k_ctx",
        banks=banks,
    ).reshape(ctx_len, kv_heads_per_core, head_dim)
    v_ctx = project_component(
        shared_ctx_scaled,
        shared_ctx_rms,
        w_v,
        w_scale_v,
        w_scale2_v,
        kv_dim_start,
        kv_heads_per_core * head_dim,
        min(_KV_PROJECTION_TOKEN_TILE, ctx_len),
        "dflash_v_ctx",
        banks=banks,
    ).reshape(ctx_len, kv_heads_per_core, head_dim)
    norm_k = rmsnorm(projected_k, k_norm_local) if apply_qk_norm else projected_k
    k_ctx = ax.dsl.create_tensor(projected_k.shape, dtype=ax.bf16, name="dflash_k_ctx_rot")
    rope_impl(norm_k, rope_cos, rope_sin, r=k_ctx, rotary_dim=rotary_dim, banks=banks)

    # Guard scatter with a 0/1 Range so valid_tokens == 0 performs no cache write.
    cnt = load_tile(valid_tokens, banks=banks) if valid_tokens.memory_type == ax.MemoryType.DDR else valid_tokens
    do_store = ax.dsl.clip(cnt, min=0, max=1)
    idx0 = ax.dsl.zeros((1,), ax.int32)
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, 1)
    state = ax.dsl.zeros((1,), ax.int32)

    def _store_step(_, st):
        store_paged_kv(k_ctx, paged_kv_cache, cache_location, 0, kv_head_start, banks=banks, valid_tokens=cnt)
        store_paged_kv(v_ctx, paged_kv_cache, cache_location, 1, kv_head_start, banks=banks, valid_tokens=cnt)
        return (st,)

    ax.dsl.range(idx0, zero, do_store, one, _store_step, state, unroll_factor=1)
    axd.pub(paged_kv_cache)
    axd.sub(paged_kv_cache)

def prefill_attention(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    valid_tokens=None,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    cache_location=None,
    kv_write_page_cursor,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    kv_page_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    banks=None,
):
    """Run one request using bounded 256-token pages for long prefill.

    Long prefill requires complete pages, a zero write offset, full positions,
    and page-table entries for the history and every new page.
    """
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    core_id, core_count = ax.program_id(0), ax.num_programs(0)
    attention_weights = dict(
        x_norm_w=x_norm_w,
        w_q=w_q,
        w_scale_q=w_scale_q,
        w_scale2_q=w_scale2_q,
        w_zeropoint_q=w_zeropoint_q,
        q_norm_w=q_norm_w,
        w_k=w_k,
        w_scale_k=w_scale_k,
        w_scale2_k=w_scale2_k,
        w_zeropoint_k=w_zeropoint_k,
        k_norm_w=k_norm_w,
        w_v=w_v,
        w_scale_v=w_scale_v,
        w_scale2_v=w_scale2_v,
        w_zeropoint_v=w_zeropoint_v,
        w_o=w_o,
        w_scale_o=w_scale_o,
        w_scale2_o=w_scale2_o,
        w_zeropoint_o=w_zeropoint_o,
        cos=cos,
        sin=sin,
        cos_sin_cache=cos_sin_cache,
        apply_qk_norm=apply_qk_norm,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
    )
    if x.shape[1] <= 256:
        return prefill_attention_tile(
            x,
            position_ids=position_ids,
            valid_tokens=valid_tokens,
            residual=residual,
            post_residual_addition=post_residual_addition,
            paged_kv_cache=paged_kv_cache,
            indptr=indptr,
            indices=indices,
            cache_location=cache_location,
            kv_write_page_cursor=kv_write_page_cursor,
            output=output,
            kv_page_out=kv_page_out,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            has_mrope=has_mrope,
            partial_rotary_factor=partial_rotary_factor,
            attn_output_gate=attn_output_gate,
            core_id=core_id,
            core_count=core_count,
            banks=banks,
            **attention_weights,
        )
    assert x.shape[1] % 256 == 0
    assert cache_location is not None
    assert indices.shape_size >= x.shape[1] // 256
    offsets = ax.dsl.from_numpy(np.arange(256, dtype=np.int32))
    stride = ax.dsl.full((1,), ax.int32, fill_value=256)
    start = load_tile(indptr[:1], banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr[:1]
    prefix_end = load_tile(indptr[1:2], banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr[1:2]
    zero = ax.dsl.zeros((1,), ax.int32)
    one = ax.dsl.full((1,), ax.int32, fill_value=1)
    # The first page can have empty history; subsequent pages always have it.
    prefill_attention_tile(
        x,
        position_ids=position_ids,
        query_indices=offsets,
        residual=residual,
        post_residual_addition=post_residual_addition,
        paged_kv_cache=paged_kv_cache,
        indptr=indptr,
        indices=indices,
        cache_location=cache_location,
        kv_write_page_cursor=kv_write_page_cursor,
        output=output,
        kv_page_out=kv_page_out,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        has_mrope=has_mrope,
        partial_rotary_factor=partial_rotary_factor,
        attn_output_gate=attn_output_gate,
        core_id=core_id,
        core_count=core_count,
        banks=banks,
        **attention_weights,
    )

    def tile_body(tile, loop_cache, loop_output):
        query_indices = tile * stride + offsets
        tile_indptr = ax.dsl.concat(start, prefix_end + tile, dim=0)
        page = gather_rows(
            load_tile(indices, banks=banks) if indices.memory_type == ax.MemoryType.DDR else indices,
            prefix_end + tile,
            dim=0,
            banks=banks,
        )
        tile_location = ax.dsl.concat(page, zero, dim=0)
        prefill_attention_tile(
            x,
            position_ids=position_ids,
            query_indices=query_indices,
            residual=residual,
            post_residual_addition=post_residual_addition,
            paged_kv_cache=loop_cache,
            indptr=tile_indptr,
            indices=indices,
            cache_location=tile_location,
            kv_write_page_cursor=kv_write_page_cursor,
            x_norm_w=x_norm_w,
            w_q=w_q,
            w_scale_q=w_scale_q,
            w_scale2_q=w_scale2_q,
            w_zeropoint_q=w_zeropoint_q,
            q_norm_w=q_norm_w,
            w_k=w_k,
            w_scale_k=w_scale_k,
            w_scale2_k=w_scale2_k,
            w_zeropoint_k=w_zeropoint_k,
            k_norm_w=k_norm_w,
            w_v=w_v,
            w_scale_v=w_scale_v,
            w_scale2_v=w_scale2_v,
            w_zeropoint_v=w_zeropoint_v,
            w_o=w_o,
            w_scale_o=w_scale_o,
            w_scale2_o=w_scale2_o,
            w_zeropoint_o=w_zeropoint_o,
            cos=cos,
            sin=sin,
            cos_sin_cache=cos_sin_cache,
            output=loop_output,
            kv_page_out=kv_page_out,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            has_mrope=has_mrope,
            partial_rotary_factor=partial_rotary_factor,
            attn_output_gate=attn_output_gate,
            core_id=core_id,
            core_count=core_count,
            banks=banks,
        )
        return loop_cache, loop_output

    ax.dsl.range(
        ax.dsl.zeros((1,), ax.int32),
        one,
        ax.dsl.full((1,), ax.int32, fill_value=x.shape[1] // 256),
        one,
        tile_body,
        paged_kv_cache,
        output,
        unroll_factor=1,
    )
    return output, kv_page_out


@ax.builder(
    run_mode=RUN_MODE,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def flash_attn_with_kvcache(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    valid_tokens=None,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    cache_location=None,
    kv_write_page_cursor,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    kv_page_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    banks=None,
):
    """Standalone KernelBuilder entry for prefill_attention."""
    prefill_attention(
        x,
        position_ids=position_ids,
        valid_tokens=valid_tokens,
        residual=residual,
        post_residual_addition=post_residual_addition,
        paged_kv_cache=paged_kv_cache,
        indptr=indptr,
        indices=indices,
        cache_location=cache_location,
        kv_write_page_cursor=kv_write_page_cursor,
        x_norm_w=x_norm_w,
        w_q=w_q,
        w_scale_q=w_scale_q,
        w_scale2_q=w_scale2_q,
        w_zeropoint_q=w_zeropoint_q,
        q_norm_w=q_norm_w,
        w_k=w_k,
        w_scale_k=w_scale_k,
        w_scale2_k=w_scale2_k,
        w_zeropoint_k=w_zeropoint_k,
        k_norm_w=k_norm_w,
        w_v=w_v,
        w_scale_v=w_scale_v,
        w_scale2_v=w_scale2_v,
        w_zeropoint_v=w_zeropoint_v,
        w_o=w_o,
        w_scale_o=w_scale_o,
        w_scale2_o=w_scale2_o,
        w_zeropoint_o=w_zeropoint_o,
        cos=cos,
        sin=sin,
        cos_sin_cache=cos_sin_cache,
        output=output,
        kv_page_out=kv_page_out,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        has_mrope=has_mrope,
        partial_rotary_factor=partial_rotary_factor,
        attn_output_gate=attn_output_gate,
        apply_qk_norm=apply_qk_norm,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
        banks=banks,
    )
    return (output, kv_page_out)


def project_token(
    x,
    weight,
    weight_scale,
    weight_scale2,
    output_channel_start,
    output_channel_count,
    name,
    banks=None,
    r=None,
):
    """Project one core's Q, K, or V output-channel shard."""
    output_shape = (x.shape[0], x.shape[1], output_channel_count)
    destination = None if r is None else r.reshape(-1, output_channel_count)
    if weight.dtype.typename in ("NVFP4", "NVFP4_X2") and weight_scale.dtype.typename == "FP8_E4M3":
        # Dynamic blocks expose static views plus explicit bank coordinates.
        # Stage every weight/scale through those coordinates; ordinary linear
        # loads would keep selecting block zero. Retain FP32 NMC and IC tiles.
        input_dim = x.shape[-1]
        packed_factor = 2 if weight.dtype.typename == "NVFP4_X2" else 1
        input_tiles = [slice(start, min(start + 1024, input_dim)) for start in range(0, input_dim, 1024)]
        if len(input_tiles) > 1 and input_tiles[-1].stop - input_tiles[-1].start < 1024:
            input_tiles[-2:] = [slice(input_tiles[-2].start, input_dim)]
        output_tiles = [
            slice(start, min(start + 512, output_channel_count)) for start in range(0, output_channel_count, 512)
        ]
        if len(output_tiles) > 1 and output_tiles[-1].stop - output_tiles[-1].start < 512:
            output_tiles[-2:] = [slice(output_tiles[-2].start, output_channel_count)]
        split_ic = len(input_tiles) > 1
        projected = (
            ax.dsl.create_tensor(
                (x.shape[0], output_channel_count),
                ax.fp32 if split_ic else x.dtype,
                name=f"{name}_accumulator",
            )
            if split_ic or destination is None
            else destination
        )
        if split_ic:
            zero = ax.dsl.zeros((1,), ax.fp32)
            for output_slice in output_tiles:
                tile = projected[:, output_slice]
                ax.dsl.expand(zero, shape=tile.shape, r=tile)
        scale2 = load_tile(weight_scale2, banks=banks)
        specs = [(output_slice, input_slice) for output_slice in output_tiles for input_slice in input_tiles]
        pending = None
        for spec in [*specs, None]:
            next_tile = None
            if spec is not None:
                output_slice, input_slice = spec
                channels = slice(
                    output_channel_start + output_slice.start,
                    output_channel_start + output_slice.stop,
                )
                packed = slice(
                    input_slice.start // packed_factor,
                    input_slice.stop // packed_factor,
                )
                groups = slice(input_slice.start // 16, input_slice.stop // 16)
                next_tile = (
                    output_slice,
                    input_slice,
                    load_tile(weight[channels, packed], banks=banks),
                    load_tile(weight_scale[channels, groups], banks=banks),
                )
            # Stage the next tile before consuming the pending one, preserving
            # the existing overlap between bank transfers and MatMul.
            if pending is not None:
                output_slice, input_slice, values, scales = pending
                # matmul: x.reshape(-1, input_dim)[:, input_slice] [x.shape_size // (input_dim),
                # len(input_slice)]/x.dtype, values values.shape/values.dtype, scales
                # scales.shape/scales.dtype, scale2 weight_scale2.shape/weight_scale2.dtype ->
                # [x.shape[0], len(output_slice)]/ax.fp32 if split_ic else x.dtype.
                ax.dsl.matmul(
                    x.reshape(-1, input_dim)[:, input_slice],
                    values,
                    w_scale=scales,
                    w_scale2=scale2,
                    transposed=True,
                    output_dtype=projected.dtype,
                    output_add_assign=split_ic,
                    r=projected[:, output_slice],
                )
            pending = next_tile
        # Multiple IC waves round only after their FP32 sum. A single wave
        # writes the final dtype and destination directly.
        if split_ic:
            # cast: projected [x.shape[0], output_channel_count]/ax.fp32 if split_ic else x.dtype ->
            # [r.shape_size // (output_channel_count), output_channel_count]/r.dtype.
            projected = ax.dsl.cast(projected, dtype=x.dtype, r=destination)
        return projected.reshape(*output_shape)
    input_dim = x.shape[-1]
    ic_slice_factor = 2 if datatype.DType(weight.dtype).typename in _PACKED_FP4_WEIGHT_TYPENAMES else 1
    assert input_dim % ic_slice_factor == 0
    weight_input_dim = input_dim // ic_slice_factor
    matmul_oc_tile = min(output_channel_count, 256 if ic_slice_factor == 2 else 128)
    # Keep each runtime NVFP4 FC weight at offset zero, as in prefill's dense
    # reduction tiles. Other formats retain the larger OC prefetch group.
    weight_load_oc_tile = (
        matmul_oc_tile
        if weight.dtype.typename in ("NVFP4", "NVFP4_X2")
        else min(output_channel_count, _PROJECTION_WEIGHT_OC_LOAD_TILE)
    )
    # Allow a shorter final OC tile (e.g. 896 = 3*256+128) instead of requiring
    # exact divisibility by the preferred matmul tile.
    local_oc_tiles = tuple(
        (start, min(matmul_oc_tile, output_channel_count - start))
        for start in range(0, output_channel_count, matmul_oc_tile)
    )

    projected = (
        ax.dsl.create_tensor(
            (x.shape[0] * x.shape[1], output_channel_count),
            dtype=ax.bf16,
            name=f"{name}_projected",
        )
        if destination is None
        else destination
    )
    x_2d = x.reshape(-1, input_dim)

    scale2 = load_tile(weight_scale2, banks=banks)

    if weight_scale.shape_size == 1:
        scalar_scale = load_tile(weight_scale, banks=banks)
        scale_tiles = [scalar_scale] * len(local_oc_tiles)
    else:
        scale_tiles = []
        for local_oc_start, tile_oc in local_oc_tiles:
            global_oc_start = output_channel_start + local_oc_start
            global_oc_slice = slice(global_oc_start, global_oc_start + tile_oc)
            scale_tiles.append(load_tile(weight_scale[global_oc_slice, :], banks=banks))

    # Consume one OC group before loading the next. Keeping a complete 27B Q
    # shard live would make the allocator swap its MXFP8 weights through DDR.
    tile_index = 0
    for load_oc_start in range(0, output_channel_count, weight_load_oc_tile):
        load_oc_count = min(weight_load_oc_tile, output_channel_count - load_oc_start)
        global_oc_start = output_channel_start + load_oc_start
        global_oc_slice = slice(global_oc_start, global_oc_start + load_oc_count)
        loaded_weight = ax.dsl.create_tensor(
            (load_oc_count, weight_input_dim),
            dtype=weight.dtype,
            name=f"{name}_weight_oc{load_oc_start}",
        )
        # Load the complete IC row once. Splitting a packed DDR row into
        # strided IC views makes DMA fetch the full source row for each view.
        load_tile(weight[global_oc_slice, :], r=loaded_weight, banks=banks)
        tile_oc_start = 0
        while tile_oc_start < load_oc_count:
            local_oc_start, tile_oc = local_oc_tiles[tile_index]
            assert local_oc_start == load_oc_start + tile_oc_start
            local_oc_slice = slice(local_oc_start, local_oc_start + tile_oc)
            # matmul: x_2d [x.shape_size // (input_dim), input_dim]/x.dtype,
            # loaded_weight[tile_oc_start:tile_oc_start + tile_oc, :] [tile_oc,
            # weight_input_dim]/weight.dtype, scale_tiles[tile_index]
            # scale_tiles[tile_index].shape/scale_tiles[tile_index].dtype, scale2
            # weight_scale2.shape/weight_scale2.dtype -> [x.shape[0] * x.shape[1], tile_oc]/BF16.
            ax.dsl.matmul(
                x_2d,
                loaded_weight[tile_oc_start : tile_oc_start + tile_oc, :],
                w_scale=scale_tiles[tile_index],
                w_scale2=scale2,
                transposed=True,
                output_dtype=ax.bf16,
                r=projected[:, local_oc_slice],
            )
            tile_oc_start += tile_oc
            tile_index += 1
    return projected.reshape(*output_shape)


def _decode_query_head_ids(head_start, head_count, min_heads=_MIN_DECODE_QUERY_HEADS):
    """Row ids for one KV head's queries, repeating the first id to the gather floor."""
    ids = np.arange(head_start, head_start + head_count, dtype=np.int32)
    if ids.size < min_heads:
        ids = np.concatenate([ids, np.full(min_heads - ids.size, int(ids[0]), dtype=np.int32)])
    return ids


def _select_decode_query_rows(q_heads, head_start, head_count, banks=None, r=None):
    """Take query rows from the full local Q, never a size-1/2 slice.

    GQA=2 would slice two heads and concat dummy rows. That size-2 source is the
    same SDMA gather lowering as a short page table. Index-select from the parent
    keeps the gather axis at ``local_query_head_count``. Dummy rows repeat the
    first real head and are discarded after softmax. A supplied ``r`` lets
    the gather write the private snapshot directly.
    """
    if head_count >= _MIN_DECODE_QUERY_HEADS:
        rows = q_heads[head_start : head_start + head_count]
        if r is None:
            return rows
        ax.dsl.move(rows, r=r)
        return r
    return gather_rows(
        q_heads,
        ax.dsl.from_numpy(_decode_query_head_ids(head_start, head_count)),
        dim=0,
        r=r,
        banks=banks,
    )


def _load_history_page_tiles(
    paged_kv_cache,
    physical_page,
    kv_head_index,
    value_tile=_ATTENTION_OC_TILE,
    banks=None,
):
    """Read the K/V head page together, then slice the OCM tiles."""
    k_page, v_page = _load_kv_head_page(paged_kv_cache, physical_page, kv_head_index, banks=banks)
    k_partitions = [
        k_page[start : start + _ATTENTION_OC_TILE] for start in range(0, k_page.shape[0], _ATTENTION_OC_TILE)
    ]
    v_partitions = [v_page[:, start : start + value_tile] for start in range(0, v_page.shape[1], value_tile)]
    return k_partitions, v_partitions


def paged_attention(
    q,
    paged_kv_cache,
    paged_kv_indices,
    page_start,
    page_count,
    current_k,
    current_v,
    output,
    page_size,
    kv_head_index,
    accumulator_dtype,
    valid_kv_len,
    banks=None,
):
    """Attend all local KV heads in one runtime history-page loop.

    H is the number of local KV heads, G their padded GQA query count, D the
    head dimension, and P the page size. Each head owns separate maximum,
    FP32 normalizer and accumulator tensors. Only page IDs and lengths are
    runtime values; neither controls the compiled tensor shapes.
    """
    local_query_head_count, head_dim = q.shape
    kv_head_count = current_k.shape[0]
    real_query_head_count = local_query_head_count // kv_head_count
    query_head_count = max(real_query_head_count, _MIN_DECODE_QUERY_HEADS)
    slot_positions = ax.dsl.from_numpy(np.arange(page_size, dtype=np.int32))
    page_size_scalar = ax.dsl.from_numpy(np.array([page_size], dtype=np.int32))
    assert page_size % _ATTENTION_OC_TILE == 0
    assert head_dim % _ATTENTION_OC_TILE == 0

    # Each triple is [G, 1] BF16, [1, G] FP32, [1, G, D] accumulator_dtype.
    states = []
    for head in range(kv_head_count):
        states.extend(
            (
                ax.dsl.full((query_head_count, 1), dtype=q.dtype, fill_value=-3e38),
                ax.dsl.zeros((1, query_head_count), dtype=ax.fp32),
                ax.dsl.zeros((1, query_head_count, head_dim), dtype=accumulator_dtype),
            )
        )
    # Compute current-token QK early; merge it after the history recurrence.
    current_scores = []
    for head in range(kv_head_count):
        local_q = _select_decode_query_rows(q, head * real_query_head_count, real_query_head_count, banks=banks)
        # [G, D] BF16 * [1, D] BF16 -> [G, D] FP32.
        # mul: local_q local_q.shape/local_q.dtype, reshape result [1, head_dim]/current_k[head:head +
        # 1].dtype -> broadcast(local_q.shape, [1, head_dim])/FP32.
        score_products = ax.dsl.mul(
            local_q,
            current_k[head : head + 1].reshape(1, head_dim),
            output_dtype=ax.fp32,
        )
        # sum: score_products broadcast(local_q.shape, [1, head_dim])/FP32 ->
        # reduce(broadcast(local_q.shape, [1, head_dim]), axis=-1, keepdim=True)/q.dtype.
        score = ax.dsl.sum(score_products, dim=-1, keepdim=True, output_dtype=q.dtype)
        current_scores.append(score)
    page_index = ax.dsl.zeros((1,), dtype=ax.int32)
    range_start = ax.dsl.zeros((1,), dtype=ax.int32)
    range_step = ax.dsl.from_numpy(np.ones((1,), dtype=np.int32))

    def load_page(logical_page, indices, start, cache):
        # Runtime [1] INT32 table lookup -> [1] INT32 physical page ID.
        physical_page = gather_rows(indices, start + logical_page, dim=0, banks=banks)
        buffers = []
        for head in range(kv_head_count):
            buffers.extend(_load_kv_head_page(cache, physical_page, kv_head_index + head, banks=banks))
        return buffers

    def consume_page(logical_page, local_q, valid_len, positions, buffers, states):
        # [1, P] BF16 additive mask shared by all heads; invalid slots are hidden.
        tail_mask = _history_tail_mask(
            logical_page,
            positions,
            page_size_scalar,
            valid_len,
            page_size,
            local_q.dtype,
        )
        for head in range(kv_head_count):
            k_page, v_page = buffers[head * 2 : head * 2 + 2]
            # Views only: K tiles [64, D], V tiles [P, 64], both BF16.
            k_tiles = [k_page[i : i + _ATTENTION_OC_TILE] for i in range(0, page_size, _ATTENTION_OC_TILE)]
            v_tiles = [v_page[:, i : i + _ATTENTION_OC_TILE] for i in range(0, head_dim, _ATTENTION_OC_TILE)]
            scores = ax.dsl.create_tensor((query_head_count, page_size + 2), dtype=local_q.dtype)
            head_q = _select_decode_query_rows(
                local_q,
                head * real_query_head_count,
                real_query_head_count,
                banks=banks,
            )
            # [G, D] BF16 Q + page tiles update only this head's state triple.
            paged_attn_update(
                head_q,
                k_tiles,
                v_tiles,
                *states[head * 3 : head * 3 + 3],
                scores,
                tail_mask=tail_mask,
            )

    # Keep gathered pages inside their consuming iteration. Carrying primed
    # page buffers through the exported Range produces Inf on the board for
    # single-page history, despite a finite simulator result.

    def history_body(page_index, indices, start, cache, local_q, valid_len, positions, *states):
        buffers = load_page(page_index, indices, start, cache)
        consume_page(page_index, local_q, valid_len, positions, buffers, states)
        return indices, start, cache, local_q, valid_len, positions, *states

    results = ax.dsl.range(
        page_index,
        range_start,
        page_count,
        range_step,
        history_body,
        paged_kv_indices,
        page_start,
        paged_kv_cache,
        q,
        valid_kv_len,
        slot_positions,
        *states,
        unroll_factor=_PAGE_UNROLL_FACTOR,
    )
    states = results[-3 * kv_head_count :]
    current_values, output_heads = current_v, output
    for head in range(kv_head_count):
        current_score = current_scores[head]
        max_state, normalizer, accumulator = states[head * 3 : head * 3 + 3]
        current_v = current_values[head : head + 1].reshape(1, head_dim)
        output = output_heads[:, head * real_query_head_count : (head + 1) * real_query_head_count]
        # The current KV row has N=1. Compute all query heads as vector operations
        # instead of padding one QK MatMul per head to the backend's N=64 tile.
        # maximum: max_state max_state.shape/max_state.dtype, current_score
        # current_score.shape/current_score.dtype -> broadcast(max_state.shape,
        # current_score.shape)/max_state.dtype.
        updated_max = ax.dsl.maximum(max_state, current_score)
        # sub: max_state max_state.shape/max_state.dtype, updated_max broadcast(max_state.shape,
        # current_score.shape)/max_state.dtype -> broadcast(max_state.shape, broadcast(max_state.shape,
        # current_score.shape))/max_state.dtype.
        shifted_previous_max = ax.dsl.sub(max_state, updated_max)
        # sub: current_score current_score.shape/current_score.dtype, updated_max broadcast(max_state.shape,
        # current_score.shape)/max_state.dtype -> broadcast(current_score.shape, broadcast(max_state.shape,
        # current_score.shape))/current_score.dtype.
        shifted_current_score = ax.dsl.sub(current_score, updated_max)

        # exp: shifted_previous_max broadcast(max_state.shape, broadcast(max_state.shape,
        # current_score.shape))/max_state.dtype -> broadcast(max_state.shape, broadcast(max_state.shape,
        # current_score.shape))/FP32.
        previous_ratio = ax.dsl.exp(shifted_previous_max, output_dtype=ax.fp32).reshape(1, query_head_count)
        # exp: shifted_current_score broadcast(current_score.shape, broadcast(max_state.shape,
        # current_score.shape))/current_score.dtype -> broadcast(current_score.shape,
        # broadcast(max_state.shape, current_score.shape))/current_score.dtype.
        current_probability = ax.dsl.exp(shifted_current_score)
        # exp: shifted_current_score broadcast(current_score.shape, broadcast(max_state.shape,
        # current_score.shape))/current_score.dtype -> broadcast(current_score.shape,
        # broadcast(max_state.shape, current_score.shape))/FP32.
        current_probability_fp32 = ax.dsl.exp(shifted_current_score, output_dtype=ax.fp32).reshape(1, query_head_count)
        # mul: previous_ratio [1, query_head_count]/FP32, normalizer normalizer.shape/normalizer.dtype ->
        # broadcast([1, query_head_count], normalizer.shape)/normalizer.dtype.
        scaled_previous_sum = ax.dsl.mul(previous_ratio, normalizer, output_dtype=normalizer.dtype)
        # add: scaled_previous_sum broadcast([1, query_head_count], normalizer.shape)/normalizer.dtype,
        # current_probability_fp32 [1, query_head_count]/FP32 -> normalizer.shape/normalizer.dtype.
        ax.dsl.add(
            scaled_previous_sum,
            current_probability_fp32,
            r=normalizer,
            output_dtype=normalizer.dtype,
        )

        # mul: reshape result [1, query_head_count, 1]/current_score.dtype, reshape result [1, 1,
        # head_dim]/current_values[head:head + 1].dtype -> [1, query_head_count,
        # head_dim]/accumulator.dtype.
        weighted_current_value = ax.dsl.mul(
            current_probability.reshape(1, query_head_count, 1),
            current_v.reshape(1, 1, head_dim),
            output_dtype=accumulator.dtype,
        )
        # mul: reshape result [1, query_head_count, 1]/FP32, accumulator accumulator.shape/accumulator.dtype
        # -> broadcast([1, query_head_count, 1], accumulator.shape)/FP32.
        scaled_previous_output = ax.dsl.mul(
            previous_ratio.reshape(1, query_head_count, 1),
            accumulator,
            output_dtype=ax.fp32,
        )
        # add: scaled_previous_output broadcast([1, query_head_count, 1], accumulator.shape)/FP32,
        # weighted_current_value [1, query_head_count, head_dim]/accumulator.dtype ->
        # accumulator.shape/accumulator.dtype.
        ax.dsl.add(
            scaled_previous_output,
            weighted_current_value,
            r=accumulator,
            output_dtype=accumulator.dtype,
        )
        # div: accumulator[:, :real_query_head_count] accumulator[:,
        # :real_query_head_count].shape/accumulator[:, :real_query_head_count].dtype, reshape result [1,
        # real_query_head_count, 1]/normalizer[:, :real_query_head_count].dtype ->
        # output.shape/output.dtype.
        ax.dsl.div(
            accumulator[:, :real_query_head_count],
            normalizer[:, :real_query_head_count].reshape(1, real_query_head_count, 1),
            r=output,
        )


def decode_attention(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    last_page_len,
    cache_location=None,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    k_cache_out,
    v_cache_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    PAGE_SIZE,
    kv_offset=0,
    banks=None,
):
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)

    B, seq_len, hidden_dim = x.shape
    assert B == 1
    assert seq_len == 1
    q_gate_row_factor = 2 if attn_output_gate else 1
    assert w_q.shape[0] % (q_gate_row_factor * q_norm_w.shape[-1]) == 0
    query_projection_dim = w_q.shape[0] // q_gate_row_factor
    kv_projection_dim = w_k.shape[0]
    head_dim = q_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    assert hidden_dim % core_num == 0
    assert _PAGE_UNROLL_FACTOR > 0
    assert 0 < partial_rotary_factor <= 1.0
    assert rotary_dim % 2 == 0
    if cos_sin_cache is None:
        assert cos.shape[-1] == sin.shape[-1] == rotary_dim // 2
    else:
        assert cos_sin_cache.shape[-1] == rotary_dim
    if cache_location is None:
        assert kv_offset + 1 <= k_cache_out.shape[1]
        k_cache_out_cur = k_cache_out[:, kv_offset : kv_offset + 1, :, :]
        v_cache_out_cur = v_cache_out[:, kv_offset : kv_offset + 1, :, :]

    query_head_count = query_projection_dim // head_dim
    kv_head_count = kv_projection_dim // head_dim
    query_heads_per_kv = query_head_count // kv_head_count
    assert query_head_count % core_num == 0
    assert kv_head_count >= core_num
    assert kv_head_count % core_num == 0
    local_query_head_count = query_head_count // core_num
    local_kv_head_count = kv_head_count // core_num
    kv_head_start = core_id * local_kv_head_count
    assert local_query_head_count == local_kv_head_count * query_heads_per_kv

    # Each projection core loads one contiguous hidden-dimension shard. The
    # first barrier publishes the complete token to core 0 for normalization.
    hidden_dims_per_core = hidden_dim // core_num
    hidden_slice = slice(core_id * hidden_dims_per_core, (core_id + 1) * hidden_dims_per_core)
    if x.memory_type == ax.MemoryType.DDR:
        x_shocm = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        load_tile(r=x_shocm[:, :, hidden_slice], x=x[:, :, hidden_slice], banks=banks)
    else:
        # The fused producer published the complete shared activation.
        assert residual is None and post_residual_addition is None
        x_shocm = x
    if residual is not None:
        # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x_shocm.dtype,
        # load_tile(residual[:, :, hidden_slice], banks=banks) residual[:, :,
        # hidden_slice].shape/residual[:, :, hidden_slice].dtype -> [B, seq_len,
        # hidden_dims_per_core]/x_shocm.dtype.
        ax.dsl.add(
            x_shocm[:, :, hidden_slice],
            load_tile(residual[:, :, hidden_slice], banks=banks),
            r=x_shocm[:, :, hidden_slice],
        )
    if post_residual_addition is not None:
        # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x_shocm.dtype,
        # load_tile(post_residual_addition[:, :, hidden_slice], banks=banks) post_residual_addition[:, :,
        # hidden_slice].shape/post_residual_addition[:, :, hidden_slice].dtype -> [B, seq_len,
        # hidden_dims_per_core]/x_shocm.dtype.
        ax.dsl.add(
            x_shocm[:, :, hidden_slice],
            load_tile(post_residual_addition[:, :, hidden_slice], banks=banks),
            r=x_shocm[:, :, hidden_slice],
        )

    # Only core 0 records the full RMSNorm. The second barrier publishes the
    # normalized token before every core starts its local Q/K/V projections.
    r_norm_tmp = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
    if core_id == 0:
        x_norm_ocm = load_tile(x_norm_w, banks=banks)
    if x.memory_type == ax.MemoryType.DDR:
        axd.pub(x_shocm)
        axd.sub(x_shocm)
    if core_id == 0:
        # mul: x_shocm [B, seq_len, hidden_dim]/x_shocm.dtype, x_shocm [B, seq_len,
        # hidden_dim]/x_shocm.dtype -> [B, seq_len, hidden_dim]/FP32.
        squared = ax.dsl.mul(x_shocm, x_shocm, output_dtype=ax.fp32)
        # sum: squared [B, seq_len, hidden_dim]/FP32 -> [B, seq_len, 1]/FP32.
        square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
        hidden_size = ax.dsl.full((1,), dtype=ax.fp32, fill_value=hidden_dim)
        # div: square_sum [B, seq_len, 1]/FP32, hidden_size [1]/FP32 -> [B, seq_len, 1]/FP32.
        square_mean = ax.dsl.div(square_sum, hidden_size)
        epsilon = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1e-6)
        # add: square_mean [B, seq_len, 1]/FP32, epsilon [1]/FP32 -> [B, seq_len, 1]/FP32.
        # sqrt: add result [B, seq_len, 1]/FP32 -> [B, seq_len, 1]/FP32.
        denominator = ax.dsl.sqrt(ax.dsl.add(square_mean, epsilon))
        # div: x_shocm [B, seq_len, hidden_dim]/x_shocm.dtype, denominator [B, seq_len, 1]/FP32 -> [B,
        # seq_len, hidden_dim]/FP32.
        normalized = ax.dsl.div(x_shocm, denominator, output_dtype=ax.fp32)
        # mul: normalized [B, seq_len, hidden_dim]/FP32, x_norm_ocm x_norm_ocm.shape/x_norm_ocm.dtype -> [B,
        # seq_len, hidden_dim]/x.dtype.
        ax.dsl.mul(normalized, x_norm_ocm, output_dtype=x.dtype, r=r_norm_tmp)
    axd.pub(r_norm_tmp)
    axd.sub(r_norm_tmp)

    # Query and KV heads are split evenly across cores. Each core projects,
    # stores, and attends its complete local KV-head group.
    query_head_start = core_id * local_query_head_count
    query_head_stop = query_head_start + local_query_head_count
    query_channel_slice = slice(query_head_start * head_dim, query_head_stop * head_dim)
    q_gate_channel_slice = slice(
        query_head_start * q_gate_row_factor * head_dim,
        query_head_stop * q_gate_row_factor * head_dim,
    )
    kv_channel_start = kv_head_start * head_dim
    kv_channel_count = local_kv_head_count * head_dim
    kv_head_slice = slice(kv_head_start, kv_head_start + local_kv_head_count)
    projected_q_gate = project_token(
        r_norm_tmp,
        w_q,
        w_scale_q,
        w_scale2_q,
        q_gate_channel_slice.start,
        q_gate_channel_slice.stop - q_gate_channel_slice.start,
        "q_gate" if attn_output_gate else "q",
        banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(B, 1, local_query_head_count, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(B, 1, local_query_head_count, head_dim)
        gate = None

    projected_k = project_token(
        r_norm_tmp,
        w_k,
        w_scale_k,
        w_scale2_k,
        kv_channel_start,
        kv_channel_count,
        "k",
        banks=banks,
    )

    projected_v = project_token(
        r_norm_tmp,
        w_v,
        w_scale_v,
        w_scale2_v,
        kv_channel_start,
        kv_channel_count,
        "v",
        banks=banks,
    )

    # Explicit destinations let the two rotary halves write directly into one
    # contiguous tensor. Returning from rope_impl would record an AxConcat for
    # Q and K on every core.
    q = ax.dsl.create_tensor((B, 1, local_query_head_count, head_dim), dtype=x.dtype)
    k = ax.dsl.create_tensor((B, 1, local_kv_head_count, head_dim), dtype=x.dtype)
    projected_k = projected_k.reshape(B, 1, local_kv_head_count, head_dim)
    projected_v = projected_v.reshape(B, 1, local_kv_head_count, head_dim)
    if b_q is not None and not attn_output_gate:
        projected_q = ax.dsl.add(
            projected_q,
            load_tile(b_q[query_channel_slice], banks=banks).reshape(1, 1, local_query_head_count, head_dim),
        )
    kv_bias_slice = slice(kv_channel_start, kv_channel_start + kv_channel_count)
    if b_k is not None:
        projected_k = ax.dsl.add(
            projected_k,
            load_tile(b_k[kv_bias_slice], banks=banks).reshape(1, 1, local_kv_head_count, head_dim),
        )
    if b_v is not None:
        projected_v = ax.dsl.add(
            projected_v,
            load_tile(b_v[kv_bias_slice], banks=banks).reshape(1, 1, local_kv_head_count, head_dim),
        )

    # Qwen3 RMSNorms Q/K. Qwen2 scales Q by the vector in q_norm_w and skips K norm.
    if apply_qk_norm:
        normalized_q = rmsnorm(projected_q, load_tile(q_norm_w, banks=banks))
        normalized_k = rmsnorm(projected_k, load_tile(k_norm_w, banks=banks))
    else:
        normalized_q = ax.dsl.mul(projected_q, load_tile(q_norm_w, banks=banks), output_dtype=projected_q.dtype)
        normalized_k = projected_k

    if cache_location is None:
        store_tile(r=v_cache_out_cur[:, :, kv_head_slice, :], x=projected_v, banks=banks)
    else:
        store_paged_kv(
            projected_v.reshape(1, local_kv_head_count, head_dim),
            paged_kv_cache,
            cache_location,
            1,
            kv_head_start,
            banks=banks,
        )

    indptr = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    indices = load_tile(indices, banks=banks) if indices.memory_type == ax.MemoryType.DDR else indices
    last_page_len = (
        load_tile(last_page_len, banks=banks) if last_page_len.memory_type == ax.MemoryType.DDR else last_page_len
    )
    position_ids = (
        load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    )
    one_i32 = ax.dsl.from_numpy(np.ones(shape=(1,), dtype=np.int32))
    page_size_i32 = ax.dsl.from_numpy(np.array([PAGE_SIZE], dtype=np.int32))

    num_pages = indptr[1:2] - indptr[:1]
    # maximum: (num_pages - one_i32) * page_size_i32 + last_page_len[:1] broadcast(broadcast(indptr[1:2].shape,
    # indptr[:1].shape), last_page_len[:1].shape)/indptr[1:2].dtype, zeros result [1]/INT32 ->
    # broadcast(broadcast(indptr[1:2].shape, indptr[:1].shape), last_page_len[:1].shape)/indptr[1:2].dtype.
    cached_len = ax.dsl.maximum(
        (num_pages - one_i32) * page_size_i32 + last_page_len[:1],
        ax.dsl.zeros((1,), dtype=ax.int32),
    )
    rope_cos, rope_sin = gather_rope_cos_sin(
        cos,
        sin,
        position_ids,
        1,
        mrope_section,
        mrope_interleaved,
        has_mrope,
        cos_sin_cache,
        banks=banks,
    )
    rope_impl(normalized_q, rope_cos, rope_sin, r=q, rotary_dim=rotary_dim, banks=banks)
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)

    if cache_location is None:
        store_tile(r=k_cache_out_cur[:, :, kv_head_slice, :], x=k, banks=banks)
    else:
        store_paged_kv(
            k.reshape(1, local_kv_head_count, head_dim),
            paged_kv_cache,
            cache_location,
            0,
            kv_head_start,
            banks=banks,
        )

    # History pages are the only dynamic-loop work. Current K/V are passed to
    # paged_attention and updated after the range finishes.
    r_attn = ax.dsl.create_tensor((B, 1, local_query_head_count, head_dim), dtype=x.dtype)
    # Flatten local Q heads for selecting each KV head's GQA query group.
    q_heads = q.reshape(local_query_head_count, head_dim)
    # Random MXFP4 projections have enough dynamic range to amplify BF16
    # online-softmax accumulation error in the output projection.
    attention_accumulator_dtype = (
        ax.fp32 if datatype.DType(w_o.dtype).typename in _PACKED_FP4_WEIGHT_TYPENAMES else x.dtype
    )
    paged_attention(
        q_heads,
        paged_kv_cache,
        indices,
        indptr[:1],
        indptr[1:2] - indptr[:1],
        k.reshape(local_kv_head_count, 1, head_dim),
        projected_v.reshape(local_kv_head_count, 1, head_dim),
        r_attn.reshape(1, local_query_head_count, head_dim),
        PAGE_SIZE,
        kv_head_start,
        attention_accumulator_dtype,
        valid_kv_len=cached_len,
        banks=banks,
    )

    if gate is not None:
        # mul: r_attn [B, 1, local_query_head_count, head_dim]/x.dtype, sigmoid result gate.shape/x.dtype ->
        # broadcast([B, 1, local_query_head_count, head_dim], gate.shape)/x.dtype.
        r_attn = ax.dsl.mul(
            r_attn,
            # sigmoid: gate gate.shape/gate.dtype -> gate.shape/x.dtype.
            ax.dsl.sigmoid(gate, output_dtype=x.dtype),
            output_dtype=x.dtype,
        )
    r_attn = r_attn.reshape(B, query_projection_dim // core_num)

    # Project local attention heads and reduce them into each output shard.
    output_scale2 = load_tile(w_scale2_o, banks=banks)
    scalar_output_scale = load_tile(w_scale_o, banks=banks) if w_scale_o.shape_size == 1 else None
    shared_output_scale = None
    if (
        w_scale_o.ndim == 2
        and w_scale_o.shape[0] == w_o.shape[0]
        and w_scale_o.shape[-1] > 1
        and w_scale_o.shape_size * w_scale_o.dtype.num_bits <= 2 * 1024 * 1024 * 8
    ):
        shared_output_scale = load_shared_scale_rows(w_scale_o, banks=banks)
    ic_slice_factor = 2 if datatype.DType(w_o.dtype).typename in _PACKED_FP4_WEIGHT_TYPENAMES else 1
    assert r_attn.shape[-1] % ic_slice_factor == 0
    output_weight_storage_ic = r_attn.shape[-1] // ic_slice_factor
    output_matmul_oc_tile = min(hidden_dims_per_core, 256 if ic_slice_factor == 2 else 128)
    output_weight_load_oc_tile = min(hidden_dims_per_core, _OUTPUT_PROJECTION_WEIGHT_OC_LOAD_TILE)
    assert hidden_dims_per_core % output_matmul_oc_tile == 0
    if w_scale_o.shape_size > 1 and w_scale_o.shape[-1] != 1:
        w_o_ic = w_o.shape[-1] * ic_slice_factor
        scale_group_size = w_o_ic // w_scale_o.shape[-1]
        w_scale_ic_slice = slice(
            query_channel_slice.start // scale_group_size,
            query_channel_slice.stop // scale_group_size,
        )
    else:
        w_scale_ic_slice = slice(0, 1)

    r_fc_o_shocm = ax.dsl.create_tensor(
        (core_num, B, 1, hidden_dim),
        x_shocm.dtype,
        ax.MemoryType.SHARED_OCM,
        name="r_fc_o_shocm",
    )
    r_fc_o = r_fc_o_shocm[core_id : core_id + 1].reshape(B, hidden_dim)
    for bank_id in range(core_num):
        slice_emb_dim = slice(bank_id * hidden_dims_per_core, (bank_id + 1) * hidden_dims_per_core)
        output_local_oc_starts = tuple(range(0, hidden_dims_per_core, output_matmul_oc_tile))

        output_scales = []
        for local_oc_start in output_local_oc_starts:
            global_oc_start = slice_emb_dim.start + local_oc_start
            global_oc_slice = slice(global_oc_start, global_oc_start + output_matmul_oc_tile)
            output_scale = scalar_output_scale
            if output_scale is None:
                output_scale = (
                    shared_output_scale[global_oc_slice, w_scale_ic_slice]
                    if shared_output_scale is not None
                    else load_tile(w_scale_o[global_oc_slice, w_scale_ic_slice], banks=banks)
                )
            output_scales.append(output_scale)

        output_weights = []
        for load_oc_start in range(0, hidden_dims_per_core, output_weight_load_oc_tile):
            load_oc_count = min(output_weight_load_oc_tile, hidden_dims_per_core - load_oc_start)
            assert load_oc_count % output_matmul_oc_tile == 0
            global_oc_start = slice_emb_dim.start + load_oc_start
            global_oc_slice = slice(global_oc_start, global_oc_start + load_oc_count)
            loaded_output_weight = ax.dsl.create_tensor(
                (load_oc_count, output_weight_storage_ic),
                dtype=w_o.dtype,
                name=f"o_weight_bank{bank_id}_oc{load_oc_start}",
            )
            for local_ic_start in range(0, r_attn.shape[-1], _OUTPUT_PROJECTION_WEIGHT_IC_LOAD_TILE):
                local_ic_stop = min(
                    local_ic_start + _OUTPUT_PROJECTION_WEIGHT_IC_LOAD_TILE,
                    r_attn.shape[-1],
                )
                local_ic_slice = slice(local_ic_start // ic_slice_factor, local_ic_stop // ic_slice_factor)
                global_ic_slice = slice(
                    (query_channel_slice.start + local_ic_start) // ic_slice_factor,
                    (query_channel_slice.start + local_ic_stop) // ic_slice_factor,
                )
                load_tile(
                    w_o[global_oc_slice, global_ic_slice],
                    r=loaded_output_weight[:, local_ic_slice],
                    banks=banks,
                )
            for tile_oc_start in range(0, load_oc_count, output_matmul_oc_tile):
                output_weights.append(loaded_output_weight[tile_oc_start : tile_oc_start + output_matmul_oc_tile, :])

        for tile_index, local_oc_start in enumerate(output_local_oc_starts):
            global_oc_start = slice_emb_dim.start + local_oc_start
            global_oc_slice = slice(global_oc_start, global_oc_start + output_matmul_oc_tile)
            # matmul: r_attn [B, query_projection_dim // core_num]/x.dtype, output_weights[tile_index]
            # output_weights[tile_index].shape/output_weights[tile_index].dtype,
            # output_scales[tile_index] output_scales[tile_index].shape/output_scales[tile_index].dtype,
            # output_scale2 w_scale2_o.shape/w_scale2_o.dtype -> [B,
            # output_matmul_oc_tile]/x_shocm.dtype.
            ax.dsl.matmul(
                r_attn,
                output_weights[tile_index],
                w_scale=output_scales[tile_index],
                w_scale2=output_scale2,
                transposed=True,
                output_dtype=ax.bf16,
                r=r_fc_o[:, global_oc_slice],
            )

    axd.pub(r_fc_o_shocm)
    axd.sub(r_fc_o_shocm)

    # The final BF16 add writes its owned output shard directly when it stays
    # on chip. Preserve the existing ordered rounding of the partial sums.
    destination = output[:, :, hidden_slice] if output.memory_type != ax.MemoryType.DDR else None
    # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x_shocm.dtype, reshape result [B, 1,
    # hidden_dims_per_core]/x_shocm.dtype -> [B, seq_len, hidden_dims_per_core]/x_shocm.dtype.
    bank_sum = ax.dsl.add(
        x_shocm[:, :, hidden_slice],
        r_fc_o_shocm[0:1, :, :, hidden_slice].reshape(B, 1, hidden_dims_per_core),
    )
    for reduce_core_id in range(1, core_num):
        # add: bank_sum [B, seq_len, hidden_dims_per_core]/x_shocm.dtype, reshape result [B, 1,
        # hidden_dims_per_core]/x_shocm.dtype -> [B, seq_len, hidden_dims_per_core]/x_shocm.dtype.
        bank_sum = ax.dsl.add(
            bank_sum,
            r_fc_o_shocm[reduce_core_id : reduce_core_id + 1, :, :, hidden_slice].reshape(B, 1, hidden_dims_per_core),
            r=destination if reduce_core_id == core_num - 1 else None,
        )
    if output.memory_type == ax.MemoryType.DDR:
        store_tile(r=output[:, :, hidden_slice], x=bank_sum, banks=banks)

    return output, k_cache_out, v_cache_out


@ax.builder(
    run_mode=RUN_MODE,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def decode_paged_kv_kernel(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    last_page_len,
    cache_location=None,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    k_cache_out,
    v_cache_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    PAGE_SIZE,
    kv_offset=0,
    banks=None,
):
    """Standalone KernelBuilder entry for decode_attention."""
    decode_attention(
        x,
        position_ids=position_ids,
        residual=residual,
        post_residual_addition=post_residual_addition,
        paged_kv_cache=paged_kv_cache,
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        cache_location=cache_location,
        x_norm_w=x_norm_w,
        w_q=w_q,
        w_scale_q=w_scale_q,
        w_scale2_q=w_scale2_q,
        w_zeropoint_q=w_zeropoint_q,
        q_norm_w=q_norm_w,
        w_k=w_k,
        w_scale_k=w_scale_k,
        w_scale2_k=w_scale2_k,
        w_zeropoint_k=w_zeropoint_k,
        k_norm_w=k_norm_w,
        w_v=w_v,
        w_scale_v=w_scale_v,
        w_scale2_v=w_scale2_v,
        w_zeropoint_v=w_zeropoint_v,
        w_o=w_o,
        w_scale_o=w_scale_o,
        w_scale2_o=w_scale2_o,
        w_zeropoint_o=w_zeropoint_o,
        cos=cos,
        sin=sin,
        cos_sin_cache=cos_sin_cache,
        output=output,
        k_cache_out=k_cache_out,
        v_cache_out=v_cache_out,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        has_mrope=has_mrope,
        partial_rotary_factor=partial_rotary_factor,
        attn_output_gate=attn_output_gate,
        apply_qk_norm=apply_qk_norm,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
        PAGE_SIZE=PAGE_SIZE,
        kv_offset=kv_offset,
        banks=banks,
    )
    return (output, k_cache_out, v_cache_out)


def paged_attention_history(
    q,
    paged_kv_cache,
    paged_kv_indices,
    page_start,
    page_count,
    page_size,
    kv_head_index,
    valid_kv_len,
    real_query_head_count,
    page_offset,
    page_stride=2,
    banks=None,
):
    """Update one core's alternating pages, carrying only the softmax state.

    Q is BF16 [Qpad,D]. Return max [Qreal,1] BF16, normalizer [1,Qreal]
    FP32 and accumulator [1,Qreal,D] BF16; page IDs/counts remain tensors.
    """
    query_head_count, head_dim = q.shape
    slot_positions = ax.dsl.from_numpy(np.arange(page_size, dtype=np.int32))
    page_size_scalar = ax.dsl.from_numpy(np.array([page_size], dtype=np.int32))
    assert page_size % _ATTENTION_OC_TILE == 0
    assert head_dim % _ATTENTION_OC_TILE == 0

    max_state = ax.dsl.full((query_head_count, 1), dtype=q.dtype, fill_value=-3e38)
    normalizer = ax.dsl.zeros((1, query_head_count), dtype=ax.fp32)
    accumulator = ax.dsl.zeros((1, query_head_count, head_dim), dtype=q.dtype)
    page_index = ax.dsl.zeros((1,), dtype=ax.int32)
    range_start = ax.dsl.zeros((1,), dtype=ax.int32)
    range_step = ax.dsl.from_numpy(np.ones((1,), dtype=np.int32))
    page_stride_tensor = ax.dsl.full((1,), dtype=ax.int32, fill_value=page_stride)
    first_page = ax.dsl.full((1,), dtype=ax.int32, fill_value=page_offset)
    count_bias = ax.dsl.full((1,), dtype=ax.int32, fill_value=page_stride - 1 - page_offset)
    # Iterate local ordinals with unit step so Range can unroll. Each rank
    # retains pages page_stride*i+rank: count=floor((page_count+stride-1-rank)/stride).
    # add/div: page_count/count_bias/page_stride_tensor [1] INT32 -> local_page_count
    # [1] INT32. Truncation equals floor for this nonnegative quotient.
    local_page_count = ax.dsl.div(
        page_count + count_bias,
        page_stride_tensor,
        output_dtype=ax.int32,
        output_rounding=1,
        high_precision=True,
    )

    def history_page_body(
        local_page,
        max_state,
        normalizer,
        accumulator,
    ):
        # mul/add: local_page/page_stride_tensor/first_page [1] INT32 -> page_index [1] INT32.
        page_index = local_page * page_stride_tensor + first_page
        physical_page = gather_rows(paged_kv_indices, page_start + page_index, dim=0, banks=banks)
        k_partitions, v_partitions = _load_history_page_tiles(
            paged_kv_cache,
            physical_page,
            kv_head_index,
            value_tile=32,
            banks=banks,
        )
        state_scores = ax.dsl.create_tensor(
            (query_head_count, 1 + page_size + 1),
            dtype=q.dtype,
        )
        tail_mask = _history_tail_mask(
            page_index,
            slot_positions,
            page_size_scalar,
            valid_kv_len,
            page_size,
            q.dtype,
        )
        paged_attn_update(
            q,
            k_partitions,
            v_partitions,
            max_state,
            normalizer,
            accumulator,
            state_scores,
            tail_mask=tail_mask,
        )
        return (
            max_state,
            normalizer,
            accumulator,
        )

    # Page bounds and the page/head ownership offset remain runtime loop inputs.
    history_results = ax.dsl.range(
        page_index,
        range_start,
        local_page_count,
        range_step,
        history_page_body,
        max_state,
        normalizer,
        accumulator,
        unroll_factor=_PAGE_UNROLL_FACTOR,
    )
    max_state, normalizer, accumulator = history_results[-3:]
    if real_query_head_count != query_head_count:
        return (
            max_state[:real_query_head_count],
            normalizer[:, :real_query_head_count],
            accumulator[:, :real_query_head_count],
        )
    return max_state, normalizer, accumulator


def finish_paged_attention(q, current_k, current_v, max_state, normalizer, accumulator, output):
    """Merge one current K/V row into the history online-softmax state."""
    query_head_count, head_dim = q.shape
    # mul: q [query_head_count, head_dim]/q.dtype, current_k current_k.shape/current_k.dtype ->
    # broadcast([query_head_count, head_dim], current_k.shape)/FP32.
    score_products = ax.dsl.mul(q, current_k, output_dtype=ax.fp32)
    # sum: score_products broadcast([query_head_count, head_dim], current_k.shape)/FP32 ->
    # reduce(broadcast([query_head_count, head_dim], current_k.shape), axis=-1, keepdim=True)/q.dtype.
    current_score = ax.dsl.sum(score_products, dim=-1, keepdim=True, output_dtype=q.dtype)
    # maximum: max_state max_state.shape/max_state.dtype, current_score reduce(broadcast([query_head_count,
    # head_dim], current_k.shape), axis=-1, keepdim=True)/q.dtype -> broadcast(max_state.shape,
    # reduce(broadcast([query_head_count, head_dim], current_k.shape), axis=-1, keepdim=True))/max_state.dtype.
    updated_max = ax.dsl.maximum(max_state, current_score)
    # sub: max_state max_state.shape/max_state.dtype, updated_max updated_max.shape/max_state.dtype ->
    # broadcast(max_state.shape, updated_max.shape)/max_state.dtype.
    shifted_previous_max = ax.dsl.sub(max_state, updated_max)
    # sub: current_score reduce(broadcast([query_head_count, head_dim], current_k.shape), axis=-1,
    # keepdim=True)/q.dtype, updated_max updated_max.shape/max_state.dtype ->
    # broadcast(reduce(broadcast([query_head_count, head_dim], current_k.shape), axis=-1, keepdim=True),
    # updated_max.shape)/q.dtype.
    shifted_current_score = ax.dsl.sub(current_score, updated_max)

    # exp: shifted_previous_max broadcast(max_state.shape, updated_max.shape)/max_state.dtype ->
    # broadcast(max_state.shape, updated_max.shape)/FP32.
    previous_ratio = ax.dsl.exp(shifted_previous_max, output_dtype=ax.fp32).reshape(1, query_head_count)
    # exp: shifted_current_score shifted_current_score.shape/q.dtype -> shifted_current_score.shape/q.dtype.
    current_probability = ax.dsl.exp(shifted_current_score)
    # exp: shifted_current_score shifted_current_score.shape/q.dtype -> shifted_current_score.shape/FP32.
    current_probability_fp32 = ax.dsl.exp(shifted_current_score, output_dtype=ax.fp32).reshape(1, query_head_count)
    # mul: previous_ratio [1, query_head_count]/FP32, normalizer normalizer.shape/normalizer.dtype ->
    # broadcast([1, query_head_count], normalizer.shape)/normalizer.dtype.
    scaled_previous_sum = ax.dsl.mul(previous_ratio, normalizer, output_dtype=normalizer.dtype)
    # add: scaled_previous_sum broadcast([1, query_head_count], normalizer.shape)/normalizer.dtype,
    # current_probability_fp32 [1, query_head_count]/FP32 -> normalizer.shape/normalizer.dtype.
    ax.dsl.add(
        scaled_previous_sum,
        current_probability_fp32,
        r=normalizer,
        output_dtype=normalizer.dtype,
    )

    # mul: reshape result [1, query_head_count, 1]/q.dtype, reshape result [1, 1, head_dim]/current_v.dtype ->
    # [1, query_head_count, head_dim]/accumulator.dtype.
    weighted_current_value = ax.dsl.mul(
        current_probability.reshape(1, query_head_count, 1),
        current_v.reshape(1, 1, head_dim),
        output_dtype=accumulator.dtype,
    )
    # mul: reshape result [1, query_head_count, 1]/FP32, accumulator accumulator.shape/accumulator.dtype ->
    # broadcast([1, query_head_count, 1], accumulator.shape)/FP32.
    scaled_previous_output = ax.dsl.mul(
        previous_ratio.reshape(1, query_head_count, 1),
        accumulator,
        output_dtype=ax.fp32,
    )
    # add: scaled_previous_output broadcast([1, query_head_count, 1], accumulator.shape)/FP32,
    # weighted_current_value [1, query_head_count, head_dim]/accumulator.dtype ->
    # accumulator.shape/accumulator.dtype.
    ax.dsl.add(
        scaled_previous_output,
        weighted_current_value,
        r=accumulator,
        output_dtype=accumulator.dtype,
    )
    # div: accumulator accumulator.shape/accumulator.dtype, reshape result [1, query_head_count,
    # 1]/normalizer.dtype -> output.shape/output.dtype.
    ax.dsl.div(accumulator, normalizer.reshape(1, query_head_count, 1), r=output)


def decode_attention_shared_kv(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    last_page_len,
    cache_location=None,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    k_cache_out,
    v_cache_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    PAGE_SIZE,
    kv_offset=0,
    banks=None,
):
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)

    B, seq_len, hidden_dim = x.shape
    assert B == 1
    assert seq_len == 1
    q_gate_row_factor = 2 if attn_output_gate else 1
    assert w_q.shape[0] % (q_gate_row_factor * q_norm_w.shape[-1]) == 0
    query_projection_dim = w_q.shape[0] // q_gate_row_factor
    kv_projection_dim = w_k.shape[0]
    head_dim = q_norm_w.shape[-1]
    rotary_dim = int(head_dim * partial_rotary_factor)
    assert hidden_dim % core_num == 0
    assert _PAGE_UNROLL_FACTOR > 0
    assert 0 < partial_rotary_factor <= 1.0
    assert rotary_dim % 2 == 0
    if cos_sin_cache is None:
        assert cos.shape[-1] == sin.shape[-1] == rotary_dim // 2
    else:
        assert cos_sin_cache.shape[-1] == rotary_dim
    if cache_location is None:
        assert kv_offset + 1 <= k_cache_out.shape[1]
        k_cache_out_cur = k_cache_out[:, kv_offset : kv_offset + 1, :, :]
        v_cache_out_cur = v_cache_out[:, kv_offset : kv_offset + 1, :, :]

    query_head_count = query_projection_dim // head_dim
    kv_head_count = kv_projection_dim // head_dim
    query_heads_per_kv = query_head_count // kv_head_count
    assert kv_head_count < core_num
    assert core_num % kv_head_count == 0
    assert query_head_count % kv_head_count == 0
    cores_per_kv = core_num // kv_head_count
    local_kv_head_count = 1
    kv_head_start = core_id // cores_per_kv
    pair_rank = core_id % cores_per_kv
    query_head_start, local_query_head_count = _shared_kv_query_head_range(
        core_id, query_head_count, kv_head_count, core_num
    )
    pair_query_head_start = query_head_start - kv_head_start * query_heads_per_kv

    # Publish loaded hidden shards before the shared input normalization.
    hidden_dims_per_core = hidden_dim // core_num
    hidden_slice = slice(core_id * hidden_dims_per_core, (core_id + 1) * hidden_dims_per_core)
    if x.memory_type != ax.MemoryType.DDR and residual is None and post_residual_addition is None:
        x_shocm = x
    else:
        x_shocm = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
        load_tile(r=x_shocm[:, :, hidden_slice], x=x[:, :, hidden_slice], banks=banks)
        if residual is not None:
            # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x.dtype,
            # load_tile(residual[:, :, hidden_slice], banks=banks) residual[:, :,
            # hidden_slice].shape/residual[:, :, hidden_slice].dtype -> [B, seq_len,
            # hidden_dims_per_core]/x.dtype.
            ax.dsl.add(
                x_shocm[:, :, hidden_slice],
                load_tile(residual[:, :, hidden_slice], banks=banks),
                r=x_shocm[:, :, hidden_slice],
            )
        if post_residual_addition is not None:
            # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x.dtype,
            # load_tile(post_residual_addition[:, :, hidden_slice], banks=banks)
            # post_residual_addition[:, :, hidden_slice].shape/post_residual_addition[:, :,
            # hidden_slice].dtype -> [B, seq_len, hidden_dims_per_core]/x.dtype.
            ax.dsl.add(
                x_shocm[:, :, hidden_slice],
                load_tile(post_residual_addition[:, :, hidden_slice], banks=banks),
                r=x_shocm[:, :, hidden_slice],
            )
        axd.pub(x_shocm)
        axd.sub(x_shocm)
    # Core 0 produces the shared normalized token consumed by all projections.
    r_norm_tmp = ax.dsl.create_tensor(x.shape, x.dtype, ax.MemoryType.SHARED_OCM)
    if core_id == 0:
        x_norm_ocm = load_tile(x_norm_w, banks=banks)
        # mul: x_shocm [B, seq_len, hidden_dim]/x_shocm.dtype, x_shocm [B, seq_len,
        # hidden_dim]/x_shocm.dtype -> [B, seq_len, hidden_dim]/FP32.
        squared = ax.dsl.mul(x_shocm, x_shocm, output_dtype=ax.fp32)
        # sum: squared [B, seq_len, hidden_dim]/FP32 -> [B, seq_len, 1]/FP32.
        square_sum = ax.dsl.sum(squared, dim=-1, keepdim=True, output_dtype=ax.fp32)
        hidden_size = ax.dsl.full((1,), dtype=ax.fp32, fill_value=hidden_dim)
        # div: square_sum [B, seq_len, 1]/FP32, hidden_size [1]/FP32 -> [B, seq_len, 1]/FP32.
        square_mean = ax.dsl.div(square_sum, hidden_size)
        epsilon = ax.dsl.full((1,), dtype=ax.fp32, fill_value=1e-6)
        # add: square_mean [B, seq_len, 1]/FP32, epsilon [1]/FP32 -> [B, seq_len, 1]/FP32.
        # sqrt: add result [B, seq_len, 1]/FP32 -> [B, seq_len, 1]/FP32.
        denominator = ax.dsl.sqrt(ax.dsl.add(square_mean, epsilon))
        # div: x_shocm [B, seq_len, hidden_dim]/x_shocm.dtype, denominator [B, seq_len, 1]/FP32 -> [B,
        # seq_len, hidden_dim]/FP32.
        normalized = ax.dsl.div(x_shocm, denominator, output_dtype=ax.fp32)
        # mul: normalized [B, seq_len, hidden_dim]/FP32, x_norm_ocm x_norm_w.shape/x_norm_w.dtype -> [B,
        # seq_len, hidden_dim]/x.dtype.
        ax.dsl.mul(normalized, x_norm_ocm, output_dtype=x.dtype, r=r_norm_tmp)
    axd.pub(r_norm_tmp)
    axd.sub(r_norm_tmp)

    # Adjacent cores share one KV head while keeping disjoint query heads.
    query_head_stop = query_head_start + local_query_head_count
    query_channel_slice = slice(query_head_start * head_dim, query_head_stop * head_dim)
    q_gate_channel_slice = slice(
        query_head_start * q_gate_row_factor * head_dim,
        query_head_stop * q_gate_row_factor * head_dim,
    )
    kv_channel_start = kv_head_start * head_dim
    kv_head_slice = slice(kv_head_start, kv_head_start + local_kv_head_count)
    projected_q_gate = project_token(
        r_norm_tmp,
        w_q,
        w_scale_q,
        w_scale2_q,
        q_gate_channel_slice.start,
        q_gate_channel_slice.stop - q_gate_channel_slice.start,
        "q_gate" if attn_output_gate else "q",
        banks=banks,
    )
    if attn_output_gate:
        projected_q_gate = projected_q_gate.reshape(B, 1, local_query_head_count, 2 * head_dim)
        projected_q = projected_q_gate[..., :head_dim]
        gate = projected_q_gate[..., head_dim:]
    else:
        projected_q = projected_q_gate.reshape(B, 1, local_query_head_count, head_dim)
        gate = None

    # Pair-shared K/V rows: [B,1,1,D] BF16, assembled from disjoint C halves.
    shared_projected_k = [
        ax.dsl.create_tensor(
            (B, 1, 1, head_dim),
            x.dtype,
            ax.MemoryType.SHARED_OCM,
            name=f"shared_projected_k_h{kv_head}",
        )
        for kv_head in range(kv_head_count)
    ]
    shared_projected_v = [
        ax.dsl.create_tensor(
            (B, 1, 1, head_dim),
            x.dtype,
            ax.MemoryType.SHARED_OCM,
            name=f"shared_projected_v_h{kv_head}",
        )
        for kv_head in range(kv_head_count)
    ]

    # Cores sharing one KV head load disjoint C shards of that head. This
    # balances Q/K/V weight bytes across all cores without duplicating weights.
    assert head_dim % cores_per_kv == 0
    shard_dim = head_dim // cores_per_kv
    shard_start = pair_rank * shard_dim
    for weight, scale, scale2, shared, name in (
        (w_k, w_scale_k, w_scale2_k, shared_projected_k, "k"),
        (w_v, w_scale_v, w_scale2_v, shared_projected_v, "v"),
    ):
        project_token(
            r_norm_tmp,
            weight,
            scale,
            scale2,
            kv_channel_start + shard_start,
            shard_dim,
            name,
            banks=banks,
            r=shared[kv_head_start][:, :, :, shard_start : shard_start + shard_dim],
        )
    for tensor in (*shared_projected_k, *shared_projected_v):
        axd.pub(tensor)
        axd.sub(tensor)

    projected_k = shared_projected_k[kv_head_start]
    projected_v = shared_projected_v[kv_head_start]

    # RoPE writes each core's query rows directly into their shared destination.
    # The complete Q tensor is also the gather parent for small GQA groups.
    shared_q = ax.dsl.create_tensor(
        (query_head_count, head_dim),
        x.dtype,
        ax.MemoryType.SHARED_OCM,
        name="decode_all_q",
    )
    q = shared_q[query_head_start:query_head_stop, :].reshape(B, 1, local_query_head_count, head_dim)
    k = ax.dsl.create_tensor((B, 1, local_kv_head_count, head_dim), dtype=x.dtype)
    # Each core adds its local Q bias; K/V bias is applied after the pair
    # assembles the full head so both halves see the same offset.
    if b_q is not None and not attn_output_gate:
        projected_q = ax.dsl.add(
            projected_q,
            load_tile(b_q[query_channel_slice], banks=banks).reshape(1, 1, local_query_head_count, head_dim),
        )
    kv_bias_slice = slice(kv_channel_start, kv_channel_start + head_dim)
    if b_k is not None:
        projected_k = ax.dsl.add(
            projected_k,
            load_tile(b_k[kv_bias_slice], banks=banks).reshape(1, 1, local_kv_head_count, head_dim),
        )
    if b_v is not None:
        projected_v = ax.dsl.add(
            projected_v,
            load_tile(b_v[kv_bias_slice], banks=banks).reshape(1, 1, local_kv_head_count, head_dim),
        )
    # Qwen3 RMSNorms Q/K. Qwen2 scales Q by the vector in q_norm_w and skips K norm.
    if apply_qk_norm:
        normalized_q = rmsnorm(projected_q, load_tile(q_norm_w, banks=banks))
        normalized_k = rmsnorm(projected_k, load_tile(k_norm_w, banks=banks))
    else:
        normalized_q = ax.dsl.mul(projected_q, load_tile(q_norm_w, banks=banks), output_dtype=projected_q.dtype)
        normalized_k = projected_k

    if core_id % 2 == 0:
        if cache_location is None:
            store_tile(r=v_cache_out_cur[:, :, kv_head_slice, :], x=projected_v, banks=banks)
        else:
            store_paged_kv(
                projected_v.reshape(1, local_kv_head_count, head_dim),
                paged_kv_cache,
                cache_location,
                1,
                kv_head_start,
                banks=banks,
            )

    indptr = load_tile(indptr, banks=banks) if indptr.memory_type == ax.MemoryType.DDR else indptr
    indices = load_tile(indices, banks=banks) if indices.memory_type == ax.MemoryType.DDR else indices
    last_page_len = (
        load_tile(last_page_len, banks=banks) if last_page_len.memory_type == ax.MemoryType.DDR else last_page_len
    )
    position_ids = (
        load_tile(position_ids, banks=banks) if position_ids.memory_type == ax.MemoryType.DDR else position_ids
    )
    one_i32 = ax.dsl.from_numpy(np.ones(shape=(1,), dtype=np.int32))
    page_size_i32 = ax.dsl.from_numpy(np.array([PAGE_SIZE], dtype=np.int32))

    num_pages = indptr[1:2] - indptr[:1]
    # maximum: (num_pages - one_i32) * page_size_i32 + last_page_len[:1] broadcast(broadcast(indptr[1:2].shape,
    # indptr[:1].shape), last_page_len[:1].shape)/indptr[1:2].dtype, zeros result [1]/INT32 ->
    # broadcast(broadcast(indptr[1:2].shape, indptr[:1].shape), last_page_len[:1].shape)/indptr[1:2].dtype.
    cached_len = ax.dsl.maximum(
        (num_pages - one_i32) * page_size_i32 + last_page_len[:1],
        ax.dsl.zeros((1,), dtype=ax.int32),
    )
    rope_cos, rope_sin = gather_rope_cos_sin(
        cos,
        sin,
        position_ids,
        1,
        mrope_section,
        mrope_interleaved,
        has_mrope,
        cos_sin_cache,
        banks=banks,
    )
    rope_impl(
        normalized_q,
        rope_cos,
        rope_sin,
        r=q,
        rotary_dim=rotary_dim,
        banks=banks,
    )
    rope_impl(normalized_k, rope_cos, rope_sin, r=k, rotary_dim=rotary_dim, banks=banks)

    if core_id % 2 == 0:
        if cache_location is None:
            store_tile(r=k_cache_out_cur[:, :, kv_head_slice, :], x=k, banks=banks)
        else:
            store_paged_kv(
                k.reshape(1, local_kv_head_count, head_dim),
                paged_kv_cache,
                cache_location,
                0,
                kv_head_start,
                banks=banks,
            )

    # Adjacent cores split history pages and retain all queries for their KV
    # head (eight rows, one BF16 M block for Qwen3.5). Each page is loaded once.
    axd.pub(shared_q)
    axd.sub(shared_q)
    head_start = kv_head_start * query_heads_per_kv
    # Snapshot shared-query reads before the cores enter page loops with different bounds.
    pair_q = ax.dsl.create_tensor(
        (max(query_heads_per_kv, _MIN_DECODE_QUERY_HEADS), head_dim), x.dtype, name="decode_kv_pair_q"
    )
    _select_decode_query_rows(shared_q, head_start, query_heads_per_kv, banks=banks, r=pair_q)
    max_state, normalizer, accumulator = paged_attention_history(
        pair_q,
        paged_kv_cache,
        indices,
        indptr[:1],
        indptr[1:2] - indptr[:1],
        PAGE_SIZE,
        kv_head_start,
        valid_kv_len=cached_len,
        real_query_head_count=query_heads_per_kv,
        page_offset=pair_rank,
        page_stride=cores_per_kv,
        banks=banks,
    )
    # Merge the two online-softmax states after both page loops. Every core
    # crosses the same Range boundary, so publications stay in one BODY.
    shared_max = ax.dsl.create_tensor(
        (core_num, query_heads_per_kv),
        x.dtype,
        ax.MemoryType.SHARED_OCM,
        name="decode_pair_max",
    )
    shared_sum = ax.dsl.create_tensor(
        (core_num, query_heads_per_kv),
        ax.fp32,
        ax.MemoryType.SHARED_OCM,
        name="decode_pair_sum",
    )
    shared_acc = ax.dsl.create_tensor(
        (core_num, query_heads_per_kv, head_dim),
        x.dtype,
        ax.MemoryType.SHARED_OCM,
        name="decode_pair_acc",
    )
    ax.dsl.move(max_state.reshape(1, query_heads_per_kv), r=shared_max[core_id : core_id + 1, :])
    ax.dsl.move(normalizer, r=shared_sum[core_id : core_id + 1, :])
    ax.dsl.move(accumulator, r=shared_acc[core_id : core_id + 1, :, :])
    for tensor in (shared_max, shared_sum, shared_acc):
        axd.pub(tensor)
        axd.sub(tensor)
    local_start = pair_query_head_start
    local_stop = local_start + local_query_head_count
    core0 = core_id - pair_rank
    peer_maxes = [
        shared_max[core0 + c : core0 + c + 1, local_start:local_stop].reshape(local_query_head_count, 1)
        for c in range(cores_per_kv)
    ]
    maximum = peer_maxes[0]
    for peer_max in peer_maxes[1:]:
        maximum = ax.dsl.maximum(maximum, peer_max)
    ratios = [
        ax.dsl.exp(ax.dsl.sub(peer_max, maximum), output_dtype=ax.fp32).reshape(1, local_query_head_count)
        for peer_max in peer_maxes
    ]
    normalizer = ax.dsl.mul(
        ratios[0],
        shared_sum[core0 : core0 + 1, local_start:local_stop],
        output_dtype=ax.fp32,
    )
    accumulator = ax.dsl.mul(
        ratios[0].reshape(1, local_query_head_count, 1),
        shared_acc[core0 : core0 + 1, local_start:local_stop, :],
        output_dtype=ax.fp32,
    )
    for c in range(1, cores_per_kv):
        normalizer = ax.dsl.add(
            normalizer,
            ax.dsl.mul(
                ratios[c],
                shared_sum[core0 + c : core0 + c + 1, local_start:local_stop],
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        )
        accumulator = ax.dsl.add(
            accumulator,
            ax.dsl.mul(
                ratios[c].reshape(1, local_query_head_count, 1),
                shared_acc[core0 + c : core0 + c + 1, local_start:local_stop, :],
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32 if c < cores_per_kv - 1 else x.dtype,
        )
    shared_attn = ax.dsl.create_tensor(
        (B, 1, query_projection_dim),
        x.dtype,
        ax.MemoryType.SHARED_OCM,
        name="decode_all_attn",
    )
    r_attn = shared_attn[:, :, query_channel_slice].reshape(1, local_query_head_count, head_dim)
    finish_paged_attention(
        q.reshape(local_query_head_count, head_dim),
        k.reshape(1, head_dim),
        projected_v.reshape(1, head_dim),
        maximum,
        normalizer,
        accumulator,
        r_attn,
    )
    if gate is not None:
        # mul: r_attn [1, local_query_head_count, head_dim]/x.dtype, sigmoid result [1,
        # local_query_head_count, head_dim]/x.dtype -> [1, local_query_head_count, head_dim]/x.dtype.
        r_attn = ax.dsl.mul(
            r_attn,
            # sigmoid: reshape result [1, local_query_head_count, head_dim]/gate.dtype -> [1,
            # local_query_head_count, head_dim]/x.dtype.
            ax.dsl.sigmoid(gate.reshape(1, local_query_head_count, head_dim), output_dtype=x.dtype),
            output_dtype=x.dtype,
            r=r_attn,
        )

    # All-gather the small attention rows once, then compute disjoint final
    # output channels. Full-IC weight rows need no partial-output reduction.
    axd.pub(shared_attn)
    axd.sub(shared_attn)
    projected_output = project_token(
        shared_attn,
        w_o,
        w_scale_o,
        w_scale2_o,
        hidden_slice.start,
        hidden_dims_per_core,
        "o",
        banks=banks,
    )
    if output.memory_type == ax.MemoryType.DDR:
        # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x_shocm.dtype,
        # projected_output projected_output.shape/projected_output.dtype -> broadcast([B, seq_len,
        # hidden_dims_per_core], projected_output.shape)/x.dtype.
        bank_sum = ax.dsl.add(x_shocm[:, :, hidden_slice], projected_output, output_dtype=x.dtype)
        store_tile(bank_sum, r=output[:, :, hidden_slice], banks=banks)
    else:
        # add: x_shocm[:, :, hidden_slice] [B, seq_len, hidden_dims_per_core]/x_shocm.dtype,
        # projected_output projected_output.shape/projected_output.dtype -> output[:, :,
        # hidden_slice].shape/output[:, :, hidden_slice].dtype.
        ax.dsl.add(
            x_shocm[:, :, hidden_slice],
            projected_output,
            output_dtype=x.dtype,
            r=output[:, :, hidden_slice],
        )

    return output, k_cache_out, v_cache_out


@ax.builder(
    run_mode=RUN_MODE,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def decode_paged_kv_shared_kv_kernel(
    # Inputs and runtime metadata.
    x,
    *,
    position_ids,
    residual=None,
    post_residual_addition=None,
    paged_kv_cache,
    indptr,
    indices,
    last_page_len,
    cache_location=None,
    # Weights.
    x_norm_w,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    q_norm_w,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    k_norm_w,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    k_cache_out,
    v_cache_out,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
    PAGE_SIZE,
    kv_offset=0,
    banks=None,
):
    """Standalone KernelBuilder entry for decode_attention_shared_kv."""
    decode_attention_shared_kv(
        x,
        position_ids=position_ids,
        residual=residual,
        post_residual_addition=post_residual_addition,
        paged_kv_cache=paged_kv_cache,
        indptr=indptr,
        indices=indices,
        last_page_len=last_page_len,
        cache_location=cache_location,
        x_norm_w=x_norm_w,
        w_q=w_q,
        w_scale_q=w_scale_q,
        w_scale2_q=w_scale2_q,
        w_zeropoint_q=w_zeropoint_q,
        q_norm_w=q_norm_w,
        w_k=w_k,
        w_scale_k=w_scale_k,
        w_scale2_k=w_scale2_k,
        w_zeropoint_k=w_zeropoint_k,
        k_norm_w=k_norm_w,
        w_v=w_v,
        w_scale_v=w_scale_v,
        w_scale2_v=w_scale2_v,
        w_zeropoint_v=w_zeropoint_v,
        w_o=w_o,
        w_scale_o=w_scale_o,
        w_scale2_o=w_scale2_o,
        w_zeropoint_o=w_zeropoint_o,
        cos=cos,
        sin=sin,
        cos_sin_cache=cos_sin_cache,
        output=output,
        k_cache_out=k_cache_out,
        v_cache_out=v_cache_out,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        has_mrope=has_mrope,
        partial_rotary_factor=partial_rotary_factor,
        attn_output_gate=attn_output_gate,
        apply_qk_norm=apply_qk_norm,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
        PAGE_SIZE=PAGE_SIZE,
        kv_offset=kv_offset,
        banks=banks,
    )
    return (output, k_cache_out, v_cache_out)


ATTENTION_WEIGHT_NAMES = (
    "w_norm_attn",
    "w_q",
    "w_scale_q",
    "w_scale2_q",
    "w_zeropoint_q",
    "w_k",
    "w_scale_k",
    "w_scale2_k",
    "w_zeropoint_k",
    "w_v",
    "w_scale_v",
    "w_scale2_v",
    "w_zeropoint_v",
    "w_norm_q",
    "w_norm_k",
    "cos",
    "sin",
    "w_o",
    "w_scale_o",
    "w_scale2_o",
    "w_zeropoint_o",
)


def flash_attention(
    x,
    weights,
    position_ids,
    output,
    cache,
    indptr,
    indices,
    last_page_len,
    *,
    kv_page_out=None,
    kv_write_page_cursor=None,
    k_cache_out=None,
    v_cache_out=None,
    core_num=CORE_NUM,
    attn_output_gate=False,
    partial_rotary_factor=1.0,
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    has_mrope=False,
    residual=None,
    post_residual_addition=None,
    cache_location=None,
    valid_tokens=None,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
):
    """Launch one request; all weights and outputs are caller-owned.

    ``x`` has shape [1, tokens, hidden]: one token, 128, or a multiple of 256. The kernel forms
    z = x + residual + post_residual_addition, omitting None inputs, then
    computes Attention(RMSNorm(z)) + z. Already merged inputs use residual=None.
    Projection scales have shape [output_channels, groups], including unit scales.
    Q norm includes attention scaling. RoPE uses either contiguous cos/sin
    tables or cos_sin_cache=[positions,rotary_dim] with cos=sin=None;
    int32 positions contain only this call's valid query tokens, with shape
    [tokens] or [3, tokens] for M-RoPE. Prefill pads positions inside the kernel.
    Cache/page metadata obey the gather floor of 32 rows. Prefill
    writes a full KV page. With cache_location=[page, offset], cores scatter
    K/V directly into the retained cache input. Otherwise callers supply output
    page/slot views. Unwritten history remains intact.
    No allocation, conversion, padding, copy, or output slicing occurs here.
    """
    if x.shape[0] != 1 or x.shape[1] <= 0 or (x.shape[1] not in (1, 128) and x.shape[1] % 256):
        raise ValueError("attention requires one token, 128 tokens, or complete 256-token blocks")
    if output.shape != x.shape:
        raise ValueError("attention output must match the complete input block")
    if (
        position_ids.dtype != torch.int32
        or position_ids.ndim != (2 if has_mrope else 1)
        or (has_mrope and position_ids.shape[0] != 3)
        or not 0 < position_ids.shape[-1] <= x.shape[1]
    ):
        raise ValueError("attention positions must be int32 query positions with shape [tokens] or [3, tokens]")
    if x.shape[1] > 256 and (cache_location is None or position_ids.shape[-1] != x.shape[1]):
        raise ValueError("multi-page prefill requires a cache location and one position per input token")
    if not isinstance(core_num, int) or core_num < 1:
        raise ValueError("core_num must be positive")
    apply_qk_norm = bool(weights.get("apply_qk_norm", apply_qk_norm))
    b_q = weights.get("b_q", b_q)
    b_k = weights.get("b_k", b_k)
    b_v = weights.get("b_v", b_v)
    cos_sin_cache = weights.get("cos_sin_cache")
    input_names = ATTENTION_WEIGHT_NAMES
    if cos_sin_cache is not None:
        input_names = (
            *ATTENTION_WEIGHT_NAMES[:15],
            "cos_sin_cache",
            *ATTENTION_WEIGHT_NAMES[17:],
        )
    for name in input_names:
        value = weights[name]
        if not isinstance(value, torch.Tensor) or value.device != x.device:
            raise TypeError(f"{name} must be a runtime tensor on {x.device}")
    for name, value in (("b_q", b_q), ("b_k", b_k), ("b_v", b_v)):
        if value is not None and (not isinstance(value, torch.Tensor) or value.device != x.device):
            raise TypeError(f"{name} must be a runtime tensor on {x.device}")
    arguments = dict(
        # Inputs and runtime metadata.
        position_ids=position_ids,
        residual=residual,
        post_residual_addition=post_residual_addition,
        paged_kv_cache=cache,
        indptr=indptr,
        indices=indices,
        cache_location=cache_location,
        # Weights, with each projection's scales beside its weight.
        x_norm_w=weights["w_norm_attn"],
        w_q=weights["w_q"],
        w_scale_q=weights["w_scale_q"],
        w_scale2_q=weights["w_scale2_q"],
        w_zeropoint_q=weights["w_zeropoint_q"],
        q_norm_w=weights["w_norm_q"],
        w_k=weights["w_k"],
        w_scale_k=weights["w_scale_k"],
        w_scale2_k=weights["w_scale2_k"],
        w_zeropoint_k=weights["w_zeropoint_k"],
        k_norm_w=weights["w_norm_k"],
        w_v=weights["w_v"],
        w_scale_v=weights["w_scale_v"],
        w_scale2_v=weights["w_scale2_v"],
        w_zeropoint_v=weights["w_zeropoint_v"],
        w_o=weights["w_o"],
        w_scale_o=weights["w_scale_o"],
        w_scale2_o=weights["w_scale2_o"],
        w_zeropoint_o=weights["w_zeropoint_o"],
        cos=weights["cos"],
        sin=weights["sin"],
        cos_sin_cache=cos_sin_cache,
        # Outputs and configuration.
        output=output,
        attn_output_gate=attn_output_gate,
        partial_rotary_factor=partial_rotary_factor,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        has_mrope=has_mrope,
        apply_qk_norm=apply_qk_norm,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
    )
    if x.shape[1] > 1:
        if cache_location is None and (kv_page_out is None or kv_write_page_cursor is None):
            raise ValueError("prefill requires a KV page output and write cursor")
        kernel = flash_attn_with_kvcache
        arguments.update(
            kv_page_out=kv_page_out,
            kv_write_page_cursor=kv_write_page_cursor,
            valid_tokens=valid_tokens,
        )
    else:
        if cache_location is None and (k_cache_out is None or v_cache_out is None):
            raise ValueError("decode requires K/V output slots")
        kernel = decode_paged_kv_shared_kv_kernel if cache.shape[2] == 2 else decode_paged_kv_kernel
        arguments.update(
            last_page_len=last_page_len,
            k_cache_out=k_cache_out,
            v_cache_out=v_cache_out,
            PAGE_SIZE=BASELINE_PAGE_SIZE,
            kv_offset=0,
        )
    kernel[core_num, core_num](x, **arguments)
    return output


@ax.builder(run_mode=RUN_MODE)
def batched_flash_attention(
    # Inputs and runtime metadata.
    x,
    *,
    qo_indptr,
    position_ids,
    residual=None,
    post_residual_addition=None,
    cache,
    indptr,
    indices,
    kv_last_page_len,
    kv_write_page_cursor=None,
    # Weights.
    w_norm_attn,
    w_q,
    w_scale_q,
    w_scale2_q,
    w_zeropoint_q,
    w_norm_q,
    w_k,
    w_scale_k,
    w_scale2_k,
    w_zeropoint_k,
    w_norm_k,
    w_v,
    w_scale_v,
    w_scale2_v,
    w_zeropoint_v,
    w_o,
    w_scale_o,
    w_scale2_o,
    w_zeropoint_o,
    cos,
    sin,
    cos_sin_cache=None,
    # Outputs and workspace.
    output,
    kv_page_out=None,
    k_cache_out=None,
    v_cache_out=None,
    # Configuration.
    mrope_section=(16, 24, 24),
    mrope_interleaved=False,
    partial_rotary_factor=1.0,
    attn_output_gate=False,
    apply_qk_norm=True,
    b_q=None,
    b_k=None,
    b_v=None,
):
    """Consume group zero of the native batch; traverse prefill pages on device."""
    weights = {name: value for name, value in locals().items() if name in ATTENTION_WEIGHT_NAMES}
    prefill = x.shape[1] != 1
    rows = 256 if prefill else 1
    zero = ax.dsl.zeros((1,), ax.int32)
    query = ax.dsl.load(qo_indptr[:2])
    # sub: query boundaries [1] INT32 -> query count [1] INT32.
    count = query[1:2] - query[:1]

    def page_body(start, destination):
        positions, pointers, pages, tails, location, valid, _ = load_batch_attention(
            position_ids,
            indptr,
            indices,
            kv_last_page_len,
            qo_indptr,
            rows=rows,
            query_offset=start,
        )
        page = divide_by_page_size(start)
        banks = {
            tensor.name: (tensor, (page, rows, 0))
            for tensor in (x, destination, residual, post_residual_addition)
            if tensor is not None
        }
        tile = x[:, :rows, :]
        options = dict(
            attn_output_gate=attn_output_gate,
            partial_rotary_factor=partial_rotary_factor,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            has_mrope=position_ids.ndim == 2,
            apply_qk_norm=apply_qk_norm,
            b_q=b_q,
            b_k=b_k,
            b_v=b_v,
            residual=None if residual is None else residual[:, :rows, :],
            post_residual_addition=None if post_residual_addition is None else post_residual_addition[:, :rows, :],
            cos_sin_cache=cos_sin_cache,
            banks=banks,
        )
        attention_weights = dict(
            x_norm_w=weights["w_norm_attn"],
            w_q=weights["w_q"],
            w_scale_q=weights["w_scale_q"],
            w_scale2_q=weights["w_scale2_q"],
            w_zeropoint_q=weights["w_zeropoint_q"],
            q_norm_w=weights["w_norm_q"],
            w_k=weights["w_k"],
            w_scale_k=weights["w_scale_k"],
            w_scale2_k=weights["w_scale2_k"],
            w_zeropoint_k=weights["w_zeropoint_k"],
            k_norm_w=weights["w_norm_k"],
            w_v=weights["w_v"],
            w_scale_v=weights["w_scale_v"],
            w_scale2_v=weights["w_scale2_v"],
            w_zeropoint_v=weights["w_zeropoint_v"],
            w_o=weights["w_o"],
            w_scale_o=weights["w_scale_o"],
            w_scale2_o=weights["w_scale2_o"],
            w_zeropoint_o=weights["w_zeropoint_o"],
            cos=weights["cos"],
            sin=weights["sin"],
        )
        if prefill:
            prefill_attention(
                tile,
                position_ids=positions,
                valid_tokens=valid,
                paged_kv_cache=cache,
                indptr=pointers,
                indices=pages,
                cache_location=location if kv_page_out is None else None,
                kv_write_page_cursor=kv_write_page_cursor,
                output=destination[:, :rows, :],
                kv_page_out=kv_page_out,
                **options,
                **attention_weights,
            )
        else:
            decode = decode_attention_shared_kv if cache.shape[2] < CORE_NUM else decode_attention
            decode(
                tile,
                position_ids=positions,
                paged_kv_cache=cache,
                indptr=pointers,
                indices=pages,
                last_page_len=tails,
                cache_location=location if k_cache_out is None else None,
                output=destination,
                k_cache_out=k_cache_out,
                v_cache_out=v_cache_out,
                PAGE_SIZE=256,
                **options,
                **attention_weights,
            )
        return (destination,)

    if prefill:
        ax.dsl.range(
            ax.dsl.zeros((1,), ax.int32),
            zero,
            count,
            ax.dsl.full((1,), ax.int32, 256),
            page_body,
            output,
            unroll_factor=1,
        )
    else:
        page_body(zero, output)
    return output, kv_page_out, k_cache_out, v_cache_out
