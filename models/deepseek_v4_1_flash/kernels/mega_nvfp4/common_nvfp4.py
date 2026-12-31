"""Base algorithm modules inlined into the attention and MoE device programs."""

from math import prod

import numpy as np

import axnn.dsl as ax
from ax_kernels.utils.linear import linear as _utils_linear
from axnn.opset.datatype import DType

NVFP4_GROUP_SIZE = 16
MX_GROUP_SIZE = 32
NVFP4_GLOBAL_SCALE2 = 1.0 / 64.0  # Fixed global scale2 = 0.015625 matching dsv41_weights.cpp.
NVFP4_SCALE2_NP = np.array([NVFP4_GLOBAL_SCALE2], dtype=np.float32)
# Sentinel: omit weight_scale2 to auto-apply 1/64 for NVFP4 model weights; pass weight_scale2=None for 1.0x dynamic NVFP4 KV.
_AUTO_SCALE2 = "__AUTO_SCALE2__"

ROPE_FORWARD_SIGNS = np.array([-1, 1], dtype=np.float32)
ROPE_INVERSE_SIGNS = np.array([1, -1], dtype=np.float32)
CHIP_NUM = 4
EXPERTS_PER_TOKEN = 6
# NeuLink DMA encodes line bytes minus one in 24 bits (16 MiB max per single transfer).
DMA_LINE_BYTES = 1 << 24



def _needs_selective_nmc_guard(cmd) -> bool:
    """Return True if a float ComputeCmd targets SHARED_OCM or requires oc_pad_mode != 0.

    Isolates the exact two Verify-unique hardware hazard classes identified in 4-way
    conv_core register audits (mhc_part BF16 oc_pad_mode=1 in SHARED_OCM and SHARED_OCM
    ic_acc_with_nmc NVFP4 writes), while keeping LOCAL_OCM NVFP4->BF16 parallel NMC active.
    """
    of_dtype = getattr(cmd, "of_dtype", None)
    if of_dtype is None or not of_dtype.is_float:
        return False
    out_tensors = getattr(cmd, "_out_tensors", None) or ()
    if not out_tensors:
        return False
    out_t = out_tensors[0]
    mem_type = getattr(out_t, "memory_type", None)
    if mem_type is not None and int(mem_type) == int(ax.MemoryType.SHARED_OCM):
        return True
    oc = getattr(cmd, "oc", None)
    if oc is None and getattr(cmd, "oshape", None):
        oc = cmd.oshape[-1]
    if oc is not None:
        pixel_bits = int(oc) * int(of_dtype.num_bits)
        # AX8860 AXI output beat width is 256 bits; non-multiple widths enable oc_pad_mode=1.
        if (pixel_bits >= 256 and (pixel_bits % 256) != 0) or (
            pixel_bits < 256 and out_t.is_sliced_at(-1)
        ):
            return True
    return False


def install_selective_nmc_guard() -> None:
    """Disable parallel FP NMC only on SHARED_OCM or oc_pad_mode != 0 ComputeCmds.

    Zero modifications to read-only upstream axnn: preserves LOCAL_OCM parallel NMC
    (matching silicon-verified Prefill MoE) while blocking Verify-unique hardware races.
    """
    from axnn.backend.ax8860.cmd_conv import ComputeCmd

    cur_mode = getattr(ComputeCmd.set_parallel_nmc, "_dsv41_nmc_guard_mode", None)
    if cur_mode == "selective":
        return
    orig_set_parallel_nmc = getattr(
        ComputeCmd.set_parallel_nmc, "_dsv41_orig_set_parallel_nmc", ComputeCmd.set_parallel_nmc
    )

    def _selective_set_parallel_nmc(self, parallel_nmc: bool):
        if parallel_nmc and _needs_selective_nmc_guard(self):
            return orig_set_parallel_nmc(self, False)
        return orig_set_parallel_nmc(self, parallel_nmc)

    _selective_set_parallel_nmc._dsv41_nmc_guard_mode = "selective"
    _selective_set_parallel_nmc._dsv41_orig_set_parallel_nmc = orig_set_parallel_nmc
    ComputeCmd.set_parallel_nmc = _selective_set_parallel_nmc


def install_deterministic_nmc_guard() -> None:
    """Disable non-deterministic floating-point parallel NMC in user space.

    Zero modifications to read-only upstream axnn: wraps ``ComputeCmd.set_parallel_nmc``
    so floating-point outputs never enable parallel NMC atomic accumulation.
    """
    from axnn.backend.ax8860.cmd_conv import ComputeCmd

    if getattr(ComputeCmd.set_parallel_nmc, "_dsv41_nmc_guard_mode", None) == "full":
        return
    orig_set_parallel_nmc = getattr(
        ComputeCmd.set_parallel_nmc, "_dsv41_orig_set_parallel_nmc", ComputeCmd.set_parallel_nmc
    )

    def _safe_set_parallel_nmc(self, parallel_nmc: bool):
        is_float_out = self.of_dtype is not None and self.of_dtype.is_float
        return orig_set_parallel_nmc(self, False if is_float_out else parallel_nmc)

    _safe_set_parallel_nmc._dsv41_det_nmc_guard = True
    _safe_set_parallel_nmc._dsv41_nmc_guard_mode = "full"
    _safe_set_parallel_nmc._dsv41_orig_set_parallel_nmc = orig_set_parallel_nmc
    ComputeCmd.set_parallel_nmc = _safe_set_parallel_nmc


def scale_group_of(scale) -> int:
    """Return quantization group size (16 for NVFP4 FP8_E4M3 scales, 32 for MX E8M0)."""
    if scale is not None and DType(scale.dtype).typename == "FP8_E4M3":
        return NVFP4_GROUP_SIZE
    return MX_GROUP_SIZE


def scale2_of(scale):
    """Return fixed NVFP4 global scale2 (1/64) for FP8_E4M3 weight scales, else None."""
    if scale is not None and DType(scale.dtype).typename == "FP8_E4M3":
        return NVFP4_SCALE2_NP
    return None


def load_sink_bf16(sink, *, r=None):
    """Load attention sink logits into OCM as BF16 (auto-casting FP32 host weights)."""
    if sink.dtype == ax.bf16:
        return ax.dsl.load(sink, r=r)
    sink_fp32 = ax.dsl.load(sink)
    sink_bf16 = ax.dsl.cast(sink_fp32, dtype=ax.bf16)
    if r is not None:
        ax.dsl.move(sink_bf16, r=r)
        return r
    return sink_bf16


def load_mhc_scale_shard(hc_scale, ic: slice):
    """Load an mHC scale slice for quantized hc, or return None for native BF16 hc."""
    if hc_scale is None:
        return None
    grp = scale_group_of(hc_scale)
    return ax.dsl.load(hc_scale[:, ic.start // grp : ic.stop // grp])


def preload_mhc_finish_weights(hc, hc_scale):
    """Preload mHC weights during final WoB tile without exceeding LOCAL_OCM for BF16 hc.

    For BF16 hc ([24, 4*D] = 960 KiB), preload only stream 0 (240 KiB) during the WoB tail
    and stream slices 1..3 on demand inside ``project_mhc_finish_streams``.
    """
    if hc_scale is None:
        hc_w_step = hc.shape[1] // 4
        return ax.dsl.load(hc[:, :hc_w_step]), None
    return ax.dsl.load(hc), ax.dsl.load(hc_scale)


def project_mhc_finish_streams(flat_streams, hc, hc_ocm, hc_scale_ocm, hidden: int):
    """Project 4 residual streams into FP32[T, 24] mHC logits for BF16 or quantized hc."""
    hc_w_step = hc.shape[1] // 4
    if hc_scale_ocm is None:
        parts = []
        for s_idx in range(4):
            w_part = hc_ocm if s_idx == 0 else ax.dsl.load(hc[:, s_idx * hc_w_step : (s_idx + 1) * hc_w_step])
            parts.append(
                linear(
                    flat_streams[:, s_idx * hidden : (s_idx + 1) * hidden],
                    w_part,
                    None,
                    k_tile=1024,
                    output_dtype=ax.fp32,
                )
            )
        return parts
    hc_s_step = hc_scale_ocm.shape[1] // 4
    return [
        linear(
            flat_streams[:, s_idx * hidden : (s_idx + 1) * hidden],
            hc_ocm[:, s_idx * hc_w_step : (s_idx + 1) * hc_w_step],
            hc_scale_ocm[:, s_idx * hc_s_step : (s_idx + 1) * hc_s_step],
            output_dtype=ax.fp32,
        )
        for s_idx in range(4)
    ]


def project_index_queries_prefill(q_normalized, wi, si, iq_tile, core: int):
    """Project normalized query latents through 2D [Iw, Q] or 3D [B, Iw, Q/B] index-query weights."""
    index_width = wi.shape[-2] // 4
    iq_cols = slice(core * index_width, (core + 1) * index_width)
    is_tiled_k = len(wi.shape) == 3 and wi.shape[0] > 1
    if not is_tiled_k:
        wi_2d = wi.reshape(*wi.shape[-2:])
        si_2d = si.reshape(*si.shape[-2:])
        si_shard = ax.dsl.load(si_2d[iq_cols])
        for left in range(iq_cols.start, iq_cols.stop, 256):
            oc = slice(left, min(left + 256, iq_cols.stop))
            local_oc = slice(left - iq_cols.start, oc.stop - iq_cols.start)
            iq_local = linear(
                q_normalized,
                wi_2d[oc],
                si_shard[local_oc],
                k_tile=640,
                output_dtype=ax.bf16,
            )
            ax.dsl.move(iq_local, r=iq_tile[:, oc])
        return

    q_dim = q_normalized.shape[-1]
    num_blocks = wi.shape[0]
    k_step = q_dim // num_blocks
    w_k_logical = wi.shape[-1]
    s_k_elems = si.shape[-1]
    for left in range(iq_cols.start, iq_cols.stop, 256):
        oc = slice(left, min(left + 256, iq_cols.stop))
        oc_len = oc.stop - oc.start
        iq_local = ax.dsl.create_tensor((q_normalized.shape[0], oc_len), ax.bf16)
        for blk in range(num_blocks):
            b_sl = slice(blk, blk + 1)
            k_sl = slice(blk * k_step, (blk + 1) * k_step)
            wi_blk = ax.dsl.load(wi[b_sl, oc, :].reshape(oc_len, w_k_logical))
            si_blk = ax.dsl.load(si[b_sl, oc, :].reshape(oc_len, s_k_elems))
            linear(
                q_normalized[:, k_sl],
                wi_blk,
                si_blk,
                output_dtype=ax.bf16,
                output_add_assign=(blk != 0),
                r=iq_local,
            )
        ax.dsl.move(iq_local, r=iq_tile[:, oc])


def balanced_k_ranges(total, max_parts=4, align=512, min_step=32):
    """Split a reduction axis into up to max_parts balanced, aligned (start, stop) ranges.

    At each step, divide the remaining width by the remaining part count and round up to
    `align` (with a `min_step` floor for small test shapes), then clamp to the remaining
    width. Counting down `parts_left` balances uneven totals (for example, 5120 splits into
    1536, 1536, 1024, 1024 instead of 1536, 1536, 1536, 512) and stops early once exhausted.
    """
    ranges = []
    start = 0
    rem = total
    for parts_left in range(max_parts, 0, -1):
        if rem <= 0:
            break
        # Average remaining width across remaining parts, then align up to CONV k_tile size.
        avg = (rem + parts_left - 1) // parts_left
        aligned = (avg + align - 1) // align * align
        step = min(rem, max(min_step, aligned))
        ranges.append((start, start + step))
        start += step
        rem -= step
    return ranges


def publish(*tensors, wait_for=None):
    """Publish writes, then wait for the same tensors by default.

    Pass wait_for to subscribe to earlier publications. An empty tuple only publishes.
    """
    for tensor in tensors:
        ax.parallel.pub(tensor)
    for tensor in tensors if wait_for is None else wait_for:
        ax.parallel.sub(tensor)


def ring_all_gather(buf_spans, streams, signals, rank, core, *, sig_val=1):
    """In-kernel bidirectional 4-chip ring AllGather for one or more symmetric 2D buffers.

    Every remote row (prev_pe, next_pe, opp_pe) is written locally via ``shmem_get`` so
    the scheduler observes explicit NeuLink -> Compute write dependencies for all 3 peer rows.
    A 32-byte ready put + signal handshake before Round 1 enforces Compute -> Comm ordering
    across all four chips before any neighbor pulls via ``shmem_get``.
    """
    r0_cw, r0_ccw, r1_cw, r1_ccw = signals
    bufs = tuple(buf for buf, _ in buf_spans)
    publish(*bufs)
    if core == 0:
        s_cw, s_ccw = streams
        next_pe = (rank + 1) % CHIP_NUM
        prev_pe = (rank - 1) % CHIP_NUM
        opp_pe = (rank + 2) % CHIP_NUM

        # Pre-materialize all 4 ranks' 32B-aligned slice aliases on every chip so PYRUN remote lookups match.
        all_ready, all_full, all_cw, all_ccw = [], [], [], []
        for buf, spans in buf_spans:
            elem_bytes = buf.dtype.num_bits // 8
            step = max(1, 32 // elem_bytes)
            max_elems = DMA_LINE_BYTES // elem_bytes
            limit = buf.shape[1]
            aligned_spans = []
            for s, e in spans:
                a = (s // step) * step
                b = min(limit, ((e + step - 1) // step) * step)
                if b <= a:
                    b = min(limit, a + step)
                aligned_spans.append((a, b))

            r0_start = aligned_spans[0][0]
            ready_by_row, full_by_row, cw_by_row, ccw_by_row = [], [], [], []
            for r in range(CHIP_NUM):
                ready_by_row.append(buf[r : r + 1, r0_start : r0_start + step])
                r_full, r_cw, r_ccw = [], [], []
                for start, stop in aligned_spans:
                    for pos in range(start, stop, max_elems):
                        r_full.append(buf[r : r + 1, pos : min(pos + max_elems, stop)])
                    units = (stop - start) // step
                    mid = stop if units <= 1 else start + (units // 2) * step
                    for pos in range(start, mid, max_elems):
                        r_cw.append(buf[r : r + 1, pos : min(pos + max_elems, mid)])
                    for pos in range(mid, stop, max_elems):
                        r_ccw.append(buf[r : r + 1, pos : min(pos + max_elems, stop)])
                full_by_row.append(r_full)
                cw_by_row.append(r_cw)
                ccw_by_row.append(r_ccw)
            all_ready.append(ready_by_row)
            all_full.append(full_by_row)
            all_cw.append(cw_by_row)
            all_ccw.append(ccw_by_row)

        with s_cw:
            # 32B ready handshake: enforces local Compute -> NeuLink order before prev_pe/next_pe get.
            for ready_by_row in all_ready:
                ax.parallel.shmem_put(dst=ready_by_row[rank], src=ready_by_row[rank], pe=next_pe)
            ax.parallel.shmem_signal_update(r0_cw, sig_val, ax.SigOp.SET, pe=next_pe)
            ax.parallel.signal_wait(r0_cw, sig_val)
            # Round 1: pull prev_pe's full row locally.
            for full_by_row in all_full:
                for blk in full_by_row[prev_pe]:
                    ax.parallel.shmem_get(dst=blk, src=blk, pe=prev_pe)
            ax.parallel.shmem_signal_update(r1_cw, sig_val, ax.SigOp.SET, pe=next_pe)
            ax.parallel.signal_wait(r1_cw, sig_val)
            # Round 2: pull CW half of opp_pe's row from prev_pe.
            for cw_by_row in all_cw:
                for opp_blk in cw_by_row[opp_pe]:
                    ax.parallel.shmem_get(dst=opp_blk, src=opp_blk, pe=prev_pe)

        with s_ccw:
            for ready_by_row in all_ready:
                ax.parallel.shmem_put(dst=ready_by_row[rank], src=ready_by_row[rank], pe=prev_pe)
            ax.parallel.shmem_signal_update(r0_ccw, sig_val, ax.SigOp.SET, pe=prev_pe)
            ax.parallel.signal_wait(r0_ccw, sig_val)
            # Round 1: pull next_pe's full row locally.
            for full_by_row in all_full:
                for blk in full_by_row[next_pe]:
                    ax.parallel.shmem_get(dst=blk, src=blk, pe=next_pe)
            ax.parallel.shmem_signal_update(r1_ccw, sig_val, ax.SigOp.SET, pe=prev_pe)
            ax.parallel.signal_wait(r1_ccw, sig_val)
            # Round 2: pull CCW half of opp_pe's row from next_pe.
            for ccw_by_row in all_ccw:
                for opp_blk in ccw_by_row[opp_pe]:
                    ax.parallel.shmem_get(dst=opp_blk, src=opp_blk, pe=next_pe)
    publish(*bufs)


def ring_reduce_scatter(partial, sync_buf, streams, signals, rank, core, *, sig_val=1):
    """In-kernel bidirectional 4-chip ring ReduceScatter in-place on BF16[4*M, D].

    Leaves the fully summed slice for chip ``rank`` in ``partial[rank*M:(rank+1)*M, :]``.
    A 32-byte put + signal handshake before round 0 enforces Compute -> Comm ordering
    across all four chips before any neighbor issues ``shmem_get_accumulate``.
    """
    ready_cw, ready_ccw, cw_r1, cw_r2, ccw_r1, ccw_r2 = signals
    publish(partial)
    if core == 0:
        s_cw, s_ccw = streams
        rows_total, hidden = partial.shape
        rows_per_chip = rows_total // CHIP_NUM
        partial_3d = partial.reshape(CHIP_NUM, rows_per_chip, hidden)
        sync_dsts = [sync_buf[r : r + 1, 0:16] for r in range(CHIP_NUM)]
        sync_srcs = [partial_3d[r : r + 1, 0:1, 0:16].reshape(1, 16) for r in range(CHIP_NUM)]

        if rows_per_chip >= 2 and rows_per_chip % 2 == 0:
            half = rows_per_chip // 2
            cw_blks = [partial_3d[r : r + 1, 0:half, :] for r in range(CHIP_NUM)]
            ccw_blks = [partial_3d[r : r + 1, half:rows_per_chip, :] for r in range(CHIP_NUM)]
        else:
            half = (hidden // 2) // 16 * 16
            cw_blks = [partial_3d[r : r + 1, :, 0:half] for r in range(CHIP_NUM)]
            ccw_blks = [partial_3d[r : r + 1, :, half:hidden] for r in range(CHIP_NUM)]

        slice_specs = (
            (s_cw, 1, cw_blks, ready_cw, (cw_r1, cw_r2, None)),
            (s_ccw, -1, ccw_blks, ready_ccw, (ccw_r1, ccw_r2, None)),
        )

        for stream, direction, blks, ready_sig, round_sigs in slice_specs:
            prev_pe = (rank - direction) % CHIP_NUM
            next_pe = (rank + direction) % CHIP_NUM
            with stream:
                ax.parallel.shmem_put(dst=sync_dsts[rank], src=sync_srcs[rank], pe=next_pe)
                ax.parallel.shmem_signal_update(ready_sig, sig_val, ax.SigOp.SET, pe=next_pe)
                ax.parallel.signal_wait(ready_sig, sig_val)
                for round_idx, sig in enumerate(round_sigs):
                    dest = (rank + direction * (CHIP_NUM - 2 - round_idx)) % CHIP_NUM
                    blk = blks[dest]
                    ax.parallel.shmem_get_accumulate(dst=blk, src=blk, pe=prev_pe)
                    if sig is not None:
                        ax.parallel.shmem_signal_update(sig, sig_val, ax.SigOp.SET, pe=next_pe)
                        ax.parallel.signal_wait(sig, sig_val)
    publish(partial)


def packet_field(row_buf, layout, name, dtype=None):
    """Slice a typed field view out of a rank-owned 2D exchange packet row."""
    elem_bytes = row_buf.dtype.num_bits // 8
    offset, shape, elem_size = layout[name]
    end = offset + elem_size * prod(shape)
    view = row_buf[:, offset // elem_bytes : end // elem_bytes]
    return (view.view(dtype) if dtype is not None else view).reshape(*shape)


def verify_mega_tail(
    *,
    ffn_prepare_fn,
    moe_experts_fn,
    prepared_in,
    residual_out,
    a_next_pre,
    a_post,
    a_comb,
    m_hc,
    m_hc_scale,
    m_base,
    m_gain,
    m_norm,
    router,
    bias,
    valid,
    m_next_pre,
    m_post,
    m_comb,
    shared_gate_up,
    shared_gate_up_scale,
    shared_down,
    shared_down_scale,
    expert_gate_up,
    expert_gate_up_scale,
    expert_down,
    expert_down_scale,
    attn_partial,
    moe_x,
    moe_i32,
    moe_partial,
    sync_buf,
    streams,
    signals,
    rank,
    core,
    m,
    hidden,
    sig_base=1,
    finish_out=None,
    publish_prepared: bool = False,
):
    """Shared Verify mega-kernel tail: RS1 -> FFNPrep -> AG2 -> MoE -> RS2 [+ finish_residual]."""
    v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1, v2_cw_2, v2_ccw_2 = signals
    ring_reduce_scatter(
        attn_partial,
        sync_buf,
        streams,
        (v2_cw_0, v2_ccw_0, v2_cw_1, v2_cw_2, v2_ccw_1, v2_ccw_2),
        rank,
        core,
        sig_val=sig_base + 1,
    )

    x_elems = m * hidden
    id_start = x_elems // 2
    id_elems = m * EXPERTS_PER_TOKEN
    prob_start = id_start + id_elems
    prob_stop = prob_start + id_elems
    my_moe_x = moe_x[rank : rank + 1, 0:x_elems].reshape(m, hidden)
    my_moe_ids = moe_i32[rank : rank + 1, id_start:prob_start].reshape(m, EXPERTS_PER_TOKEN)
    my_moe_probs = moe_i32[rank : rank + 1, prob_start:prob_stop].view(ax.fp32).reshape(m, EXPERTS_PER_TOKEN)

    # Ensure cross-core DDR stores from prepare (prepared_in/a_next_pre/a_post/a_comb) cannot be bypassed by ffn_prepare loads.
    if publish_prepared:
        publish(prepared_in, a_next_pre, a_post, a_comb)
    else:
        publish(a_next_pre, a_post, a_comb)
    ffn_prepare_fn(
        residual=prepared_in,
        residual_out=residual_out,
        attn_out=attn_partial[rank * m : (rank + 1) * m],
        attn_pre=a_next_pre,
        attn_post=a_post,
        attn_comb=a_comb,
        hc=m_hc,
        hc_scale=m_hc_scale,
        base=m_base,
        gain=m_gain,
        norm=m_norm,
        router=router,
        bias=bias,
        valid=valid,
        x_out=my_moe_x,
        ids_out=my_moe_ids,
        probs_out=my_moe_probs,
        next_pre=m_next_pre,
        post=m_post,
        comb=m_comb,
        rank=rank,
    )

    ring_all_gather(
        (
            (moe_x, [(0, x_elems)]),
            (moe_i32, [(id_start, prob_stop)]),
        ),
        streams,
        (v2_cw_0, v2_ccw_0, v2_cw_1, v2_ccw_1),
        rank,
        core,
        sig_val=sig_base + 2,
    )

    moe_experts_fn(
        x_packet=moe_x,
        id_packet=moe_i32,
        prob_packet=moe_i32.view(ax.fp32),
        shared_gate_up=shared_gate_up,
        shared_gate_up_scale=shared_gate_up_scale,
        shared_down=shared_down,
        shared_down_scale=shared_down_scale,
        expert_gate_up=expert_gate_up,
        expert_gate_up_scale=expert_gate_up_scale,
        expert_down=expert_down,
        expert_down_scale=expert_down_scale,
        partial=moe_partial,
        rank=rank,
    )

    ring_reduce_scatter(
        moe_partial,
        sync_buf,
        streams,
        (v2_cw_0, v2_ccw_0, v2_cw_1, v2_cw_2, v2_ccw_1, v2_ccw_2),
        rank,
        core,
        sig_val=sig_base + 3,
    )

    if finish_out is not None:
        finish_residual.func(
            branch=moe_partial[rank * m : (rank + 1) * m],
            residual=residual_out,
            post=m_post,
            comb=m_comb,
            result=finish_out,
        )


def clipped_silu(x, limit, *, r=None):
    """Compute FP32 silu(min(x, limit)) via private SSA to trigger unary_lut_float fusion."""
    # FP32[...] capped gate activations (SSA intermediate for clipped_silu LUT fusion).
    capped = ax.dsl.minimum(x, limit, output_dtype=ax.fp32)
    # FP32[...] clipped SiLU activations fused into a single U24 LUT pass.
    return ax.dsl.silu(capped, output_dtype=ax.fp32, r=r)


def sqrt_softplus(x, *, r=None):
    """Compute sqrt(softplus(x)) via private SSA to trigger unary_lut_float fusion."""
    # FP32[...] softplus logits (SSA intermediate for sqrt_softplus LUT fusion).
    soft = ax.dsl.softplus(x)
    # FP32[...] unbiased router weights fused with softplus into a single U24 LUT pass.
    return ax.dsl.sqrt(soft, r=r)


def sigmoid_add(x, bias, *, r=None):
    """Compute sigmoid(x) + bias via private SSA to trigger unary_lut_float fusion."""
    # FP32[...] sigmoid probabilities (SSA intermediate for sigmoid_add LUT fusion).
    prob = ax.dsl.sigmoid(x)
    # FP32[...] biased sigmoid probabilities fused into a single U24 LUT pass.
    return ax.dsl.add(prob, bias, r=r)


def sigmoid_mul(x, scale, *, r=None):
    """Compute sigmoid(x) * scale via private SSA to trigger unary_lut_float fusion."""
    # FP32[...] sigmoid probabilities (SSA intermediate for sigmoid_mul LUT fusion).
    prob = ax.dsl.sigmoid(x)
    # FP32[...] scaled sigmoid probabilities fused into a single U24 LUT pass.
    return ax.dsl.mul(prob, scale, r=r)


def normalize_sum(x, epsilon, *, dim=-1, r=None):
    """Compute x / (sum(x, dim, keepdim=True) + epsilon), fusing into reduce_add_div_float."""
    # FP32[...] reduced sums along dim.
    total = ax.dsl.sum(x, dim=dim, keepdim=True)
    # FP32[...] stabilized normalization denominators.
    denom = ax.dsl.add(total, epsilon)
    # FP32[...] normalized values fused into reduce_add_div_float.
    return ax.dsl.div(x, denom, r=r)


def subtract_row_max(x, *, max_width=None):
    """Subtract the trailing-axis row maximum in place, fusing into DAU reduce_max_sub."""
    src = x if max_width is None else x[..., :max_width]
    # x.dtype[...,1] per-row maximum across active lanes.
    row_max = ax.dsl.max(src, dim=-1, keepdim=True)
    # x.dtype[...] max-shifted logits updated in place (fuses into reduce_max_sub).
    return ax.dsl.sub(x, row_max, r=x)


def exp_and_sum(logits, *, weight_width=None, sum_r=None):
    """Compute (BF16 exp(logits)[..., :weight_width], FP32 sum(exp(logits), dim=-1)) in one fused exp_sum pass.

    Note: Both exp ops MUST share the full un-sliced `logits` input (including the trailing
    attention sink column); otherwise axnn's AxExp_AxExp_AxReduceSum_to_exp_sum pass fuses
    using first_op.inputs[0] and silently drops the sink column from `denom`.
    """
    # BF16[...] full unnormalized attention weights (including sink column for exp_sum fusion).
    weights_full = ax.dsl.exp(logits, output_dtype=ax.bf16)
    # FP32[...] FP32 exponentials (SSA intermediate for exp_sum Tee fusion).
    exp_fp32 = ax.dsl.exp(logits, output_dtype=ax.fp32)
    # FP32[...] softmax denominators along the last axis (keepdim=False enables exp_sum).
    denom = ax.dsl.sum(exp_fp32, dim=-1, output_dtype=ax.fp32, r=sum_r)
    weights = weights_full if weight_width is None else weights_full[..., :weight_width]
    return weights, denom


def compress_pair(v0, g0, v1, g1, *, output_dtype=ax.bf16, r=None):
    """Merge a token pair via 2-way softmax=sigmoid identity and fused FMA interpolation."""
    # FP32[...] pairwise compressor gate logit difference.
    gate_diff = ax.dsl.sub(g0, g1, output_dtype=ax.fp32)
    # FP32[...] first-token interpolation weight via 2-way softmax=sigmoid identity.
    w0 = ax.dsl.sigmoid(gate_diff)
    # FP32[...] pairwise compressor value difference.
    val_diff = ax.dsl.sub(v0, v1, output_dtype=ax.fp32)
    # FP32[...] interpolated compressor delta (fuses with v1 add into fma_float).
    interp = ax.dsl.mul(val_diff, w0, output_dtype=ax.fp32)
    # output_dtype[...] compressed token pair.
    return ax.dsl.add(interp, v1, output_dtype=output_dtype, r=r)


def rmsnorm(x, weight, inv_width, epsilon, *, r=None):
    """Normalize BF16[T,D] using caller-provided FP32 reciprocal width and epsilon."""
    if weight.memory_type == ax.MemoryType.DDR:
        # BF16[D] RMSNorm channel weights loaded into OCM.
        weight = ax.dsl.load(weight)
    # BF16[T,D] elementwise squares.
    squares = ax.dsl.mul(x, x)
    # FP32[T,1] channel sum of squares.
    square_sum = ax.dsl.sum(squares, dim=-1, keepdim=True, output_dtype=ax.fp32)
    # FP32[T,1] mean square (fuses with epsilon add into one fma_float job).
    mean = ax.dsl.mul(square_sum, inv_width)
    # FP32[T,1] stabilized mean square.
    stabilized = ax.dsl.add(mean, epsilon)
    # FP32[T,1] RMS denominator.
    denominator = ax.dsl.sqrt(stabilized)
    # FP32[T,D] normalized activations.
    normalized = ax.dsl.div(x, denominator, output_dtype=ax.fp32)
    # BF16[T,D] scaled normalized activations.
    return ax.dsl.mul(normalized, weight, output_dtype=ax.bf16, r=r)


def rope(x, cosine, signed_sine, *, inverse=False, swap_indices=None, scale=None, r=None):
    """Apply adjacent-pair rotary phases to the trailing 2P channels without gather or transpose."""
    rows, width = x.shape[0], x.shape[-1]
    pairs = cosine.shape[-2]
    rotary_width = 2 * pairs
    if r is None:
        r = ax.dsl.create_tensor(x.shape, x.dtype)
    prefix = width - rotary_width
    out_prefix = r.shape[-1] - rotary_width
    if scale is not None:
        # FP32[T,1,P,1] pre-scaled rotary cosines folding scale into RoPE.
        cosine = ax.dsl.mul(cosine, scale, output_dtype=ax.fp32)
        # FP32[T,1,P,2] pre-scaled rotary sines folding scale into RoPE.
        signed_sine = ax.dsl.mul(signed_sine, scale, output_dtype=ax.fp32)
        if out_prefix > 0:
            # x.dtype[T,...,D-2P] scaled non-rotary prefix channels written directly to destination.
            ax.dsl.mul(x[..., :out_prefix], scale, output_dtype=x.dtype, r=r[..., :out_prefix])
    elif out_prefix > 0 and r is not x:
        # x.dtype[T,...,D-2P] non-rotary prefix channels copied when writing out-of-place.
        ax.dsl.move(x[..., :out_prefix], r=r[..., :out_prefix])
    tail = x[..., prefix:]
    xy = tail.reshape(rows, -1, pairs, 2)
    if swap_indices is not None and not inverse and xy.shape[0] * xy.shape[1] >= 1024:
        # x.dtype[T,H,P,2] adjacent rotary pairs swapped contiguously in 2P-wide rows.
        swapped = ax.dsl.index_select(tail.reshape(-1, rotary_width), swap_indices, dim=1).reshape(*xy.shape)
        # FP32[T,H,P,2] quadrature sine cross terms without 32-bit strided lane writes.
        sin_product = ax.dsl.mul(swapped, signed_sine, output_dtype=ax.fp32)
    else:
        even_sine, odd_sine = signed_sine[..., :1], signed_sine[..., 1:2]
        if inverse:
            even_sine, odd_sine = odd_sine, even_sine
        sin_product = ax.dsl.create_tensor(xy.shape, ax.fp32)
        # FP32[T,H,P,1] even-lane quadrature cross terms.
        ax.dsl.mul(xy[..., 1:2], even_sine, output_dtype=ax.fp32, r=sin_product[..., :1])
        # FP32[T,H,P,1] odd-lane quadrature cross terms.
        ax.dsl.mul(xy[..., :1], odd_sine, output_dtype=ax.fp32, r=sin_product[..., 1:2])
    # FP32[T,H,P,2] in-phase cosine terms.
    cos_product = ax.dsl.mul(xy, cosine, output_dtype=ax.fp32)
    # x.dtype[T,H,P,2] rotated channels written to destination.
    ax.dsl.add(cos_product, sin_product, output_dtype=x.dtype, r=r[..., out_prefix:].reshape(*xy.shape))
    return r


def linear(
    x,
    weight,
    scale=None,
    *,
    weight_scale2=_AUTO_SCALE2,
    oc_tile=None,
    k_tile=None,
    m_tile=None,
    output_dtype=ax.bf16,
    output_add_assign=False,
    r=None,
    auto_tile=None,
):
    """Project x[...,M,K] @ weight[OC,K].T with automatic Native NVFP4 global scale2 (1/64)."""
    resolved_scale2 = scale2_of(scale) if weight_scale2 is _AUTO_SCALE2 else weight_scale2
    return _utils_linear(
        x,
        weight,
        scale,
        weight_scale2=resolved_scale2,
        output_dtype=output_dtype,
        r=r,
        oc_tile_size=oc_tile,
        ic_tile_size=k_tile,
        m_tile_size=m_tile,
        prezero_ic_accumulator=False,
        output_add_assign=output_add_assign,
        merge_tail_tiles=False,
        auto_tile=auto_tile,
    )


def mix_streams(x, branch, post, comb, *, mixed_dtype=ax.fp32, r=None):
    """Apply post-mHC with FP32 accumulation and a caller-selected reduction output dtype."""
    rows, streams, width = x.shape
    # FP32[T,S,S,D] pairwise stream products.
    products = ax.dsl.mul(x.reshape(rows, streams, 1, width), comb, output_dtype=ax.fp32)
    # mixed_dtype[T,S,D] reduced residual streams.
    mixed = ax.dsl.sum(products, dim=1, output_dtype=mixed_dtype)
    # FP32[T,S,D] post-scaled branch output.
    scaled = ax.dsl.mul(branch.reshape(rows, 1, width), post, output_dtype=ax.fp32)
    # BF16[T,S,D] updated residual streams.
    return ax.dsl.add(mixed, scaled, output_dtype=ax.bf16, r=r)


def fold_streams(streams, coefficients, *, r=None):
    """Collapse four residual streams using pre-mHC coefficients."""
    # FP32[T,4,D] pre-weighted residual streams.
    weighted = ax.dsl.mul(streams, coefficients, output_dtype=ax.fp32)
    # BF16[T,D] folded single-stream activation.
    return ax.dsl.sum(weighted, dim=1, output_dtype=ax.bf16, r=r)


def balance_streams(controls, gain, base, *, epsilon, r=None):
    """Map the last 16 mHC logits to a doubly-stochastic 4x4 mixing matrix via 20 Sinkhorn steps."""
    # FP32[T,16] gain-scaled mixing logits.
    scaled = ax.dsl.mul(controls[:, 8:], gain[2:3])
    # FP32[T,4,4] biased mixing matrix logits.
    logits = ax.dsl.add(scaled, base[8:]).reshape(-1, 4, 4)
    # FP32[T,4,4] initial row-normalized probabilities.
    comb = ax.dsl.softmax(logits, dim=-1)
    # FP32[T,4,4] probabilities with epsilon floor.
    comb = ax.dsl.add(comb, epsilon)
    for iteration in range(20):
        if iteration:
            comb = normalize_sum(comb, epsilon, dim=-1)
        comb = normalize_sum(comb, epsilon, dim=-2, r=r if iteration == 19 else None)
    return comb


def mhc_from_logits(logits, square_sum, base, gain, mean_scale, rms_epsilon, mhc_epsilon, two):
    """Normalize four-stream mHC logits and compute FP32 (pre, post, comb) controls."""
    # FP32[T,1] mean square across 4D channels.
    mean = ax.dsl.mul(square_sum, mean_scale)
    # FP32[T,1] stabilized mean square.
    stabilized = ax.dsl.add(mean, rms_epsilon)
    # FP32[T,1] RMS denominator.
    denominator = ax.dsl.sqrt(stabilized)
    # FP32[T,24] RMS-normalized mHC control logits.
    controls = ax.dsl.div(logits, denominator, output_dtype=ax.fp32)

    if base.memory_type == ax.MemoryType.DDR:
        # FP32[24] mHC control biases loaded into OCM.
        base = ax.dsl.load(base)
    if gain.memory_type == ax.MemoryType.DDR:
        # FP32[3] mHC control gains loaded into OCM.
        gain = ax.dsl.load(gain)

    # FP32[T,4] gain-scaled pre-mHC logits.
    pre_scaled = ax.dsl.mul(controls[:, :4], gain[:1])
    # FP32[T,4] biased pre-mHC logits.
    pre_biased = ax.dsl.add(pre_scaled, base[:4])
    pre = sigmoid_add(pre_biased, mhc_epsilon)

    # FP32[T,4] gain-scaled post-mHC logits.
    post_scaled = ax.dsl.mul(controls[:, 4:8], gain[1:2])
    # FP32[T,4] biased post-mHC logits.
    post_biased = ax.dsl.add(post_scaled, base[4:8])
    post = sigmoid_mul(post_biased, two)

    comb = balance_streams(controls, gain, base, epsilon=mhc_epsilon)
    return pre, post, comb


def mhc_controls(
    streams,
    hc,
    hc_scale,
    base,
    gain,
    mean_scale,
    rms_epsilon,
    mhc_epsilon,
    two,
    *,
    logits_dtype=ax.fp32,
):
    """Project four residual streams and compute FP32 (pre, post, comb) mHC controls."""
    rows, _, hidden = streams.shape
    flat = streams.reshape(rows, 4 * hidden)
    w_step = hc.shape[1] // 4
    k_tile = 640 if logits_dtype == ax.bf16 else (1024 if hc_scale is None else None)
    parts = []
    if hc_scale is None:
        # Native BF16 hc ([24, 4*D] = 960 KiB): load 1 stream (240 KiB) at a time when in DDR.
        for stream in range(4):
            w_slice = hc[:, stream * w_step : (stream + 1) * w_step]
            w_part = ax.dsl.load(w_slice) if hc.memory_type == ax.MemoryType.DDR else w_slice
            parts.append(
                linear(
                    flat[:, stream * hidden : (stream + 1) * hidden],
                    w_part,
                    None,
                    k_tile=k_tile,
                    output_dtype=logits_dtype,
                )
            )
    else:
        s_step = hc_scale.shape[1] // 4
        # Quantized [24, 4*D] mHC projection weights & scales loaded once into OCM when in DDR.
        hc_ocm = ax.dsl.load(hc) if hc.memory_type == ax.MemoryType.DDR else hc
        hc_scale_ocm = ax.dsl.load(hc_scale) if hc_scale.memory_type == ax.MemoryType.DDR else hc_scale
        for stream in range(4):
            w_part = hc_ocm[:, stream * w_step : (stream + 1) * w_step]
            s_part = hc_scale_ocm[:, stream * s_step : (stream + 1) * s_step]
            parts.append(
                linear(
                    flat[:, stream * hidden : (stream + 1) * hidden],
                    w_part,
                    s_part,
                    k_tile=k_tile,
                    output_dtype=logits_dtype,
                )
            )
    # logits_dtype[T,24] pairwise mHC projection sum for streams 0 and 1.
    pair_01 = ax.dsl.add(parts[0], parts[1], output_dtype=logits_dtype)
    # logits_dtype[T,24] pairwise mHC projection sum for streams 2 and 3.
    pair_23 = ax.dsl.add(parts[2], parts[3], output_dtype=logits_dtype)
    # logits_dtype[T,24] summed four-stream mHC control logits.
    logits = ax.dsl.add(pair_01, pair_23, output_dtype=logits_dtype)
    # FP32[T,4D] squared stream activations.
    squares = ax.dsl.mul(flat, flat, output_dtype=ax.fp32)
    # FP32[T,1] sum of squares across all four streams.
    square_sum = ax.dsl.sum(squares, dim=-1, keepdim=True)
    return mhc_from_logits(logits, square_sum, base, gain, mean_scale, rms_epsilon, mhc_epsilon, two)


def mhc_from_partials(
    mhc_part,
    square_part,
    base,
    gain,
    mean_scale,
    rms_epsilon,
    mhc_epsilon,
    two,
):
    """Reduce four mHC partials and compute FP32 (pre, post, comb) controls."""
    part_dtype = mhc_part.dtype
    rows = mhc_part.shape[1]
    p0 = mhc_part[:1].reshape(rows, 24)
    p1 = mhc_part[1:2].reshape(rows, 24)
    p2 = mhc_part[2:3].reshape(rows, 24)
    p3 = mhc_part[3:4].reshape(rows, 24)
    s0 = square_part[:1].reshape(rows, 1)
    s1 = square_part[1:2].reshape(rows, 1)
    s2 = square_part[2:3].reshape(rows, 1)
    s3 = square_part[3:4].reshape(rows, 1)
    # part_dtype[T,24] pairwise mHC projection sum for partials 0 and 1.
    pair_01 = ax.dsl.add(p0, p1, output_dtype=part_dtype)
    # part_dtype[T,24] pairwise mHC projection sum for partials 2 and 3.
    pair_23 = ax.dsl.add(p2, p3, output_dtype=part_dtype)
    # part_dtype[T,24] summed four-way mHC control logits.
    logits = ax.dsl.add(pair_01, pair_23, output_dtype=part_dtype)
    # FP32[T,1] pairwise sum of squares for partials 0 and 1.
    sq_01 = ax.dsl.add(s0, s1, output_dtype=ax.fp32)
    # FP32[T,1] pairwise sum of squares for partials 2 and 3.
    sq_23 = ax.dsl.add(s2, s3, output_dtype=ax.fp32)
    # FP32[T,1] sum of squares across all four partials.
    square_sum = ax.dsl.add(sq_01, sq_23, output_dtype=ax.fp32)
    return mhc_from_logits(logits, square_sum, base, gain, mean_scale, rms_epsilon, mhc_epsilon, two)


@ax.builder(run_mode=ax.RunMode.CRUN)
def finish_residual(branch, residual, post, comb, result):
    """Apply mHC once to a complete branch result for these tokens."""
    rows, streams, hidden = residual.shape
    cores = ax.num_programs(0)
    width = (hidden + cores - 1) // cores
    start = ax.program_id(0) * width
    columns = slice(start, min(start + width, hidden))
    if rows <= 2:
        # BF16[T,4,C] residual shard and BF16[T,C] branch shard loaded into OCM.
        x, y = ax.dsl.load(residual[:, :, columns]), ax.dsl.load(branch[:, columns])
        # FP32[T,4,4] mixing matrix and FP32[T,4] post-mHC gains loaded into OCM.
        weights, scales = ax.dsl.load(comb), ax.dsl.load(post)
        for j in range(streams):
            w = weights[:, :, j : j + 1]
            # FP32[T,4,C] weighted stream contributions to output stream j.
            mixed = ax.dsl.mul(x, w, output_dtype=ax.fp32)
            # FP32[T,C] reduced residual stream j.
            mixed = ax.dsl.sum(mixed, dim=1)
            # FP32[T,C] scaled branch contribution to output stream j.
            scaled = ax.dsl.mul(y, scales[:, j : j + 1], output_dtype=ax.fp32)
            # BF16[T,C] updated output stream j.
            out = ax.dsl.add(mixed, scaled, output_dtype=ax.bf16)
            # BF16[T,1,C] updated residual stream j stored to DDR.
            ax.dsl.store(out.reshape(rows, 1, columns.stop - columns.start), r=result[:, j : j + 1, columns])
        return result
    for first in range(0, rows, 32):
        sl = slice(first, min(first + 32, rows))
        n = sl.stop - first
        # BF16[N,4,C] residual tile loaded into OCM.
        res_tile = ax.dsl.load(residual[sl, :, columns])
        # BF16[N,C] branch tile loaded into OCM.
        branch_tile = ax.dsl.load(branch[sl, columns])
        # FP32[N,4,1] post-mHC gains loaded into OCM.
        post_tile = ax.dsl.load(post[sl]).reshape(n, streams, 1)
        # FP32[N,4,4,1] Sinkhorn mixing matrix loaded into OCM.
        comb_tile = ax.dsl.load(comb[sl]).reshape(n, streams, streams, 1)
        mixed = mix_streams(res_tile, branch_tile, post_tile, comb_tile)
        # BF16[N,4,C] updated residual tile stored to DDR.
        ax.dsl.store(mixed, r=result[sl, :, columns])
    return result


class _FreshStartAddrDescriptor:
    """KV tensor descriptor that reloads its 8-byte U32[2] base address per `.load()`.

    Workaround for upstream `axnn` `job_cse` RtvInput aliasing: when a shared `TensorDescriptor`
    with `start_addr != None` is loaded >=2 times in one block, `job_cse` deduplicates
    `_encode_start_addr` without rewriting SDMA Gather `RtvInput(SDMA_SG_START_ADDR_REG)`,
    leaving the 2nd+ <=32KB gather reading uninitialized OCM (`0xA5A5`) and hanging AXI.
    Reloading the 8-byte `start_addr` from DDR per `.load()` gives each gather a distinct
    OCM tensor name (SDMA `ddr_io` loads are skipped by `job_cse.py:219`).
    """

    def __init__(self, base, shape, strides, block_shape, start_addr, dim=0):
        self._base = base
        self._shape = shape
        self._strides = strides
        self._block_shape = block_shape
        self._start_addr = start_addr
        self._dim = dim

    def load(self, offsets, *, r=None):
        desc = ax.dsl.make_tensor_descriptor(
            self._base,
            shape=self._shape,
            strides=self._strides,
            block_shape=self._block_shape,
            start_addr=self._start_addr,
            dim=self._dim,
        )
        return desc.load(offsets, r=r)


def make_kv_descriptor(base, shape, strides, block_shape, *, start_addr=None, dim=0):
    """Create a KV TensorDescriptor immune to `job_cse` RtvInput aliasing across multi-load sites."""
    if start_addr is None:
        return ax.dsl.make_tensor_descriptor(
            base,
            shape=shape,
            strides=strides,
            block_shape=block_shape,
            start_addr=None,
            dim=dim,
        )
    return _FreshStartAddrDescriptor(base, shape, strides, block_shape, start_addr, dim=dim)
