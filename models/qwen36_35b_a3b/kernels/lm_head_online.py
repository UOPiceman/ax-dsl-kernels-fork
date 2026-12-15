"""Fused RMSNorm and tensor-parallel vocabulary projection."""

import math
import os

import axnn.dsl as ax
from axnn.dsl import parallel as axd
from ax_kernels.config import RUN_MODE

M_SPLIT_FACTOR = 8
LM_HEAD_SPLIT_FACTOR = 256
LM_HEAD_TILE = (M_SPLIT_FACTOR, LM_HEAD_SPLIT_FACTOR, M_SPLIT_FACTOR)
UNROLL_N = 2


def rmsnorm_gemm(
    # Inputs and runtime metadata.
    a,
    *,
    # Weights.
    norm_weight,
    b_t,
    b_scale=None,
    b_scale2=None,
    bias,
    # Outputs and workspace.
    output,
    normalized_ddr,
    # Configuration.
    eps,
    tile_size,
    argmax_ids=None,
    argmax_top_logits=None,
    topk_vals=None,
    topk_ids=None,
    store_output=True,
    m_scalar=None,
):
    """RMSNorm and LM head projection in one tensor-parallel launch."""
    assert ax.num_programs(0) == 4, "this kernel requires four cores"
    core_id = ax.program_id(0)
    core_num = ax.num_programs(0)
    tile_m, tile_n, shared_m = tile_size
    if a.shape[-1] % core_num != 0:
        raise ValueError(f"hidden size {a.shape[-1]} must be divisible by core_num={core_num}")
    shared_mem_type = ax.MemoryType.SHARED_OCM
    hidden_per_core = a.shape[-1] // core_num
    hidden_slice = slice(core_id * hidden_per_core, (core_id + 1) * hidden_per_core)
    hidden_size = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=a.shape[-1])
    eps_value = ax.dsl.full(shape=(1,), dtype=ax.fp32, fill_value=eps)
    norm_weight_tile = ax.dsl.load(norm_weight[hidden_slice])
    total_n_tiles = math.ceil(b_t.shape[0] / tile_n)
    projection_dtype = ax.bf16 if b_scale is not None else b_t.dtype
    scale2 = ax.dsl.load(b_scale2) if b_scale2 is not None else None
    normalized_shared = (
        ax.dsl.create_tensor(
            (shared_m, a.shape[-1]),
            projection_dtype,
            shared_mem_type,
            name="rmsnorm_gemm_normalized_shared",
        )
        if a.shape[0] <= shared_m
        else None
    )

    # Stage 1: normalize every M tile.
    for chunk_offset in range(0, a.shape[0], shared_m):
        chunk_end = min(a.shape[0], chunk_offset + shared_m)
        for offset_m in range(chunk_offset, chunk_end, tile_m):
            m_end = min(chunk_end, offset_m + tile_m)
            row_slice = slice(offset_m, m_end)
            shared_row_slice = slice(offset_m - chunk_offset, m_end - chunk_offset)
            a_tile = ax.dsl.load(a[row_slice, hidden_slice])
            square = ax.dsl.mul(a_tile, a_tile, output_dtype=ax.fp32)
            partial_sums = ax.dsl.create_tensor(
                (core_num, m_end - offset_m),
                ax.fp32,
                shared_mem_type,
                name=f"rmsnorm_gemm_partial_sums_{offset_m}",
            )
            ax.dsl.sum(
                square,
                dim=-1,
                keepdim=True,
                output_dtype=ax.fp32,
                r=partial_sums[core_id : core_id + 1, :].reshape(m_end - offset_m, 1),
            )
            axd.pub(partial_sums)
            axd.sub(partial_sums)
            square_sum_shared = ax.dsl.sum(partial_sums, dim=0, keepdim=True, output_dtype=ax.fp32)
            square_sum_shared = square_sum_shared.reshape(m_end - offset_m, 1)
            variance = ax.dsl.div(square_sum_shared, hidden_size, output_dtype=ax.fp32)
            rms = ax.dsl.sqrt(ax.dsl.add(variance, eps_value, output_dtype=ax.fp32))
            normalized = ax.dsl.mul(
                ax.dsl.div(a_tile, rms, output_dtype=ax.fp32),
                norm_weight_tile,
                output_dtype=projection_dtype,
                r=(
                    None
                    if a.shape[0] > shared_m
                    else normalized_shared[shared_row_slice, hidden_slice]
                ),
            )
            if a.shape[0] > shared_m:
                ax.dsl.store(r=normalized_ddr[row_slice, hidden_slice], x=normalized)
            elif normalized_ddr is not None:
                ax.dsl.store(
                    r=normalized_ddr[row_slice, hidden_slice],
                    x=normalized_shared[shared_row_slice, hidden_slice],
                )

    # Stage 2: reuse each group of weight tiles across all M chunks.
    normalized_input = normalized_shared if a.shape[0] <= shared_m else normalized_ddr
    axd.pub(normalized_input)
    axd.sub(normalized_input)
    unroll_n = UNROLL_N
    total_groups = total_n_tiles // unroll_n

    do_online_topk = (topk_vals is not None) and (topk_ids is not None)
    do_online_argmax = (argmax_ids is not None) and (not do_online_topk)
    if do_online_topk:
        assert a.shape[0] <= shared_m and tile_m == a.shape[0], "online topk expects single M tile"
        tk_k = topk_vals.shape[1]
        core_groups_tk = len(range(core_id, total_groups, core_num))
        core_tails_tk = sum(1 for ti in range(total_groups * unroll_n, total_n_tiles) if ti % core_num == core_id)
        tk_total_tiles = core_groups_tk * unroll_n + core_tails_tk
        assert tk_total_tiles >= 1
        tk_chunk_cap = 16
        tk_chunk_sizes = [min(tk_chunk_cap, tk_total_tiles - i) for i in range(0, tk_total_tiles, tk_chunk_cap)]
        tk_num_chunks = len(tk_chunk_sizes)
        tk_chunk_vals = ax.dsl.create_tensor((a.shape[0], tk_num_chunks * tk_k), ax.fp32)
        tk_chunk_idxs = ax.dsl.create_tensor((a.shape[0], tk_num_chunks * tk_k), ax.int32)
        tk_ci = 0
        tk_slot = 0
        tk_cur_vals = ax.dsl.create_tensor((a.shape[0], tk_chunk_sizes[0] * tk_k), ax.fp32)
        tk_cur_idxs = ax.dsl.create_tensor((a.shape[0], tk_chunk_sizes[0] * tk_k), ax.int32)
    if do_online_argmax:
        assert a.shape[0] <= shared_m and tile_m == a.shape[0], "online argmax expects single M tile"
        core_groups = len(range(core_id, total_groups, core_num))
        core_tails = sum(1 for ti in range(total_groups * unroll_n, total_n_tiles) if ti % core_num == core_id)
        core_tile_count = core_groups * unroll_n + core_tails
        core_vals = ax.dsl.create_tensor((a.shape[0], max(1, core_tile_count)), ax.fp32)
        core_idxs = ax.dsl.create_tensor((a.shape[0], max(1, core_tile_count)), ax.int32)
        core_pos = 0

    for group_idx in range(core_id, total_groups, core_num):
        group_base = group_idx * unroll_n * tile_n
        n_slices = []
        n_offsets = []
        b_tiles = []
        scale_tiles = []
        bias_tiles = [] if bias is not None else None
        for u in range(unroll_n):
            offset_n = group_base + u * tile_n
            n_end = min(b_t.shape[0], offset_n + tile_n)
            n_slice = slice(offset_n, n_end)
            n_slices.append(n_slice)
            n_offsets.append(offset_n)
            b_tiles.append(ax.dsl.load(b_t[n_slice, :]))
            scale_tiles.append(ax.dsl.load(b_scale[n_slice, :]) if b_scale is not None else None)
            if bias is not None:
                bias_tiles.append(ax.dsl.load(bias[n_slice]).reshape(1, n_end - offset_n))
        for chunk_offset in range(0, a.shape[0], shared_m):
            chunk_end = min(a.shape[0], chunk_offset + shared_m)
            for offset_m in range(chunk_offset, chunk_end, tile_m):
                m_end = min(chunk_end, offset_m + tile_m)
                row_slice = slice(offset_m, m_end)
                shared_row_slice = slice(offset_m - chunk_offset, m_end - chunk_offset)
                if a.shape[0] > shared_m:
                    normalized_tile = ax.dsl.load(normalized_ddr[row_slice, :])
                else:
                    normalized_tile = normalized_shared[shared_row_slice, :]
                for u in range(unroll_n):
                    out = ax.dsl.matmul(
                        normalized_tile,
                        b_tiles[u],
                        w_scale=scale_tiles[u],
                        w_scale2=scale2,
                        transposed=True,
                        output_dtype=ax.fp32,
                    )
                    if bias is not None:
                        out = ax.dsl.add(out, bias_tiles[u], output_dtype=ax.fp32)
                    if store_output and output is not None:
                        ax.dsl.store(r=output[row_slice, n_slices[u]], x=out)
                    if do_online_topk:
                        tv, ti = ax.dsl.topk(out, k=tk_k, dim=1)
                        s_sl = slice(tk_slot * tk_k, (tk_slot + 1) * tk_k)
                        ax.dsl.move(tv, r=tk_cur_vals[:, s_sl])
                        if n_offsets[u] != 0:
                            ax.dsl.add(
                                ti,
                                ax.dsl.full((1,), ax.int32, fill_value=n_offsets[u]),
                                r=tk_cur_idxs[:, s_sl],
                            )
                        else:
                            ax.dsl.move(ti, r=tk_cur_idxs[:, s_sl])
                        tk_slot += 1
                        if tk_slot == tk_chunk_sizes[tk_ci]:
                            ch_sl = slice(tk_ci * tk_k, (tk_ci + 1) * tk_k)
                            if tk_chunk_sizes[tk_ci] > 1:
                                mv, mi = ax.dsl.topk(tk_cur_vals, k=tk_k, dim=1)
                                ax.dsl.move(mv, r=tk_chunk_vals[:, ch_sl])
                                ax.dsl.gather(tk_cur_idxs, mi, dim=1, r=tk_chunk_idxs[:, ch_sl])
                            else:
                                ax.dsl.move(tk_cur_vals, r=tk_chunk_vals[:, ch_sl])
                                ax.dsl.move(tk_cur_idxs, r=tk_chunk_idxs[:, ch_sl])
                            tk_ci += 1
                            tk_slot = 0
                            if tk_ci < tk_num_chunks:
                                tk_cur_vals = ax.dsl.create_tensor((a.shape[0], tk_chunk_sizes[tk_ci] * tk_k), ax.fp32)
                                tk_cur_idxs = ax.dsl.create_tensor((a.shape[0], tk_chunk_sizes[tk_ci] * tk_k), ax.int32)
                    elif do_online_argmax:
                        t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
                        ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, core_pos : core_pos + 1])
                        if n_offsets[u] != 0:
                            ax.dsl.add(
                                t_idx,
                                ax.dsl.full((1,), ax.int32, fill_value=n_offsets[u]),
                                r=core_idxs[:, core_pos : core_pos + 1],
                            )
                        else:
                            ax.dsl.move(t_idx, r=core_idxs[:, core_pos : core_pos + 1])
                        core_pos += 1

    # Assign any unpaired final N tile to its original round-robin core.
    for tile_idx in range(total_groups * unroll_n, total_n_tiles):
        if tile_idx % core_num != core_id:
            continue
        offset_n = tile_idx * tile_n
        n_end = min(b_t.shape[0], offset_n + tile_n)
        n_slice = slice(offset_n, n_end)
        b_tile = ax.dsl.load(b_t[n_slice, :])
        scale_tile = ax.dsl.load(b_scale[n_slice, :]) if b_scale is not None else None
        if bias is not None:
            bias_tile = ax.dsl.load(bias[n_slice]).reshape(1, n_end - offset_n)
        for chunk_offset in range(0, a.shape[0], shared_m):
            chunk_end = min(a.shape[0], chunk_offset + shared_m)
            for offset_m in range(chunk_offset, chunk_end, tile_m):
                m_end = min(chunk_end, offset_m + tile_m)
                row_slice = slice(offset_m, m_end)
                shared_row_slice = slice(offset_m - chunk_offset, m_end - chunk_offset)
                if a.shape[0] > shared_m:
                    normalized_tile = ax.dsl.load(normalized_ddr[row_slice, :])
                else:
                    normalized_tile = normalized_shared[shared_row_slice, :]
                out = ax.dsl.matmul(
                    normalized_tile,
                    b_tile,
                    w_scale=scale_tile,
                    w_scale2=scale2,
                    transposed=True,
                    output_dtype=ax.fp32,
                )
                if bias is not None:
                    out = ax.dsl.add(out, bias_tile, output_dtype=ax.fp32)
                if store_output and output is not None:
                    ax.dsl.store(r=output[row_slice, n_slice], x=out)
                if do_online_topk:
                    tv, ti = ax.dsl.topk(out, k=tk_k, dim=1)
                    s_sl = slice(tk_slot * tk_k, (tk_slot + 1) * tk_k)
                    ax.dsl.move(tv, r=tk_cur_vals[:, s_sl])
                    if offset_n != 0:
                        ax.dsl.add(
                            ti,
                            ax.dsl.full((1,), ax.int32, fill_value=offset_n),
                            r=tk_cur_idxs[:, s_sl],
                        )
                    else:
                        ax.dsl.move(ti, r=tk_cur_idxs[:, s_sl])
                    tk_slot += 1
                    if tk_slot == tk_chunk_sizes[tk_ci]:
                        ch_sl = slice(tk_ci * tk_k, (tk_ci + 1) * tk_k)
                        if tk_chunk_sizes[tk_ci] > 1:
                            mv, mi = ax.dsl.topk(tk_cur_vals, k=tk_k, dim=1)
                            ax.dsl.move(mv, r=tk_chunk_vals[:, ch_sl])
                            ax.dsl.gather(tk_cur_idxs, mi, dim=1, r=tk_chunk_idxs[:, ch_sl])
                        else:
                            ax.dsl.move(tk_cur_vals, r=tk_chunk_vals[:, ch_sl])
                            ax.dsl.move(tk_cur_idxs, r=tk_chunk_idxs[:, ch_sl])
                        tk_ci += 1
                        tk_slot = 0
                        if tk_ci < tk_num_chunks:
                            tk_cur_vals = ax.dsl.create_tensor((a.shape[0], tk_chunk_sizes[tk_ci] * tk_k), ax.fp32)
                            tk_cur_idxs = ax.dsl.create_tensor((a.shape[0], tk_chunk_sizes[tk_ci] * tk_k), ax.int32)
                elif do_online_argmax:
                    t_idx = ax.dsl.argmax(out, dim=1, keepdim=1)
                    ax.dsl.gather(out, t_idx, dim=1, r=core_vals[:, core_pos : core_pos + 1])
                    if offset_n != 0:
                        ax.dsl.add(
                            t_idx,
                            ax.dsl.full((1,), ax.int32, fill_value=offset_n),
                            r=core_idxs[:, core_pos : core_pos + 1],
                        )
                    else:
                        ax.dsl.move(t_idx, r=core_idxs[:, core_pos : core_pos + 1])
                    core_pos += 1

    if do_online_topk:
        rows = a.shape[0]
        vocab = b_t.shape[0]
        assert tk_ci == tk_num_chunks and tk_slot == 0
        shared_tk_vals = ax.dsl.create_tensor(
            (rows, core_num * tk_k), ax.fp32, ax.MemoryType.SHARED_OCM, name="online_topk_vals"
        )
        shared_tk_idxs = ax.dsl.create_tensor(
            (rows, core_num * tk_k), ax.int32, ax.MemoryType.SHARED_OCM, name="online_topk_idxs"
        )
        c_sl = slice(core_id * tk_k, (core_id + 1) * tk_k)
        if tk_num_chunks > 1:
            lv, li = ax.dsl.topk(tk_chunk_vals, k=tk_k, dim=1)
            ax.dsl.move(lv, r=shared_tk_vals[:, c_sl])
            ax.dsl.gather(tk_chunk_idxs, li, dim=1, r=shared_tk_idxs[:, c_sl])
        else:
            ax.dsl.move(tk_chunk_vals, r=shared_tk_vals[:, c_sl])
            ax.dsl.move(tk_chunk_idxs, r=shared_tk_idxs[:, c_sl])
        axd.pub(shared_tk_vals)
        axd.pub(shared_tk_idxs)
        axd.sub(shared_tk_vals)
        axd.sub(shared_tk_idxs)
        if core_id == 0:
            fv, fi = ax.dsl.topk(shared_tk_vals, k=tk_k, dim=1)
            fids = ax.dsl.gather(shared_tk_idxs, fi, dim=1)
            fids = ax.dsl.clip(fids, min=0, max=vocab - 1)
            ax.dsl.store(r=topk_vals, x=fv)
            ax.dsl.store(r=topk_ids, x=fids)
            if argmax_ids is not None:
                ax.dsl.store(r=argmax_ids, x=fids[:, 0:1].reshape(rows))
            if argmax_top_logits is not None:
                ax.dsl.store(r=argmax_top_logits, x=fv[:, 0:1].reshape(rows))
        axd.pub(topk_vals)
        axd.sub(topk_vals)
        axd.pub(topk_ids)
        axd.sub(topk_ids)
        if argmax_ids is not None:
            axd.pub(argmax_ids)
            axd.sub(argmax_ids)
        if argmax_top_logits is not None:
            axd.pub(argmax_top_logits)
            axd.sub(argmax_top_logits)

    if do_online_argmax:
        rows = a.shape[0]
        vocab = b_t.shape[0]
        shared_vals = ax.dsl.create_tensor(
            (rows, core_num), ax.fp32, ax.MemoryType.SHARED_OCM, name="online_argmax_vals"
        )
        shared_idxs = ax.dsl.create_tensor(
            (rows, core_num), ax.int32, ax.MemoryType.SHARED_OCM, name="online_argmax_idxs"
        )
        local_win = ax.dsl.argmax(core_vals, dim=1, keepdim=1)
        ax.dsl.gather(core_vals, local_win, dim=1, r=shared_vals[:, core_id : core_id + 1])
        ax.dsl.gather(core_idxs, local_win, dim=1, r=shared_idxs[:, core_id : core_id + 1])
        axd.pub(shared_vals)
        axd.pub(shared_idxs)
        axd.sub(shared_vals)
        axd.sub(shared_idxs)
        if core_id == 0:
            winner = ax.dsl.argmax(shared_vals, dim=1, keepdim=1)
            top_val = ax.dsl.gather(shared_vals, winner, dim=1).reshape(rows)
            result = ax.dsl.gather(shared_idxs, winner, dim=1).reshape(rows)
            if m_scalar is not None:
                m_val = ax.dsl.load(m_scalar)
                result = ax.dsl.add(result, ax.dsl.sub(m_val, m_val))
            result = ax.dsl.clip(result, min=0, max=vocab - 1)
            ax.dsl.store(r=argmax_ids, x=result)
            if argmax_top_logits is not None:
                ax.dsl.store(r=argmax_top_logits, x=top_val)
        axd.pub(argmax_ids)
        axd.sub(argmax_ids)
        if argmax_top_logits is not None:
            axd.pub(argmax_top_logits)
            axd.sub(argmax_top_logits)

    return output


@ax.builder(
    run_mode=RUN_MODE,
    dump_dsl_perf=os.environ.get("DUMP_DSL_PERF", "0") == "1",
)
def rmsnorm_gemm_kernel(
    a,
    *,
    norm_weight,
    b_t,
    b_scale=None,
    b_scale2=None,
    bias,
    output,
    normalized_ddr,
    eps,
    tile_size,
):
    rmsnorm_gemm(
        a,
        norm_weight=norm_weight,
        b_t=b_t,
        b_scale=b_scale,
        b_scale2=b_scale2,
        bias=bias,
        output=output,
        normalized_ddr=normalized_ddr,
        eps=eps,
        tile_size=tile_size,
    )
    return output
