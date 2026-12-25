#!/usr/bin/env python3
"""Compile 2-Stream Split-Half NeuLink AllGather (512->2048) & ReduceScatter (2048->512) MoE.

Replaces:
  1. 4x host memcpy_d2d(zero_512) + 41.94 MB AllReduce (`mid_x_ag`: 160.7 ms/20L)
     -> 0 memcpy_d2d + 7.86 MB/port 2-Stream Split-Half shmem_put AllGather (~10 ms/20L)
  2. 41.94 MB AllReduce inside `moe_macro_2048_sp4_ep4` (~76 ms/20L)
     -> 7.86 MB/port 2-Stream Split-Half shmem_get_accumulate ReduceScatter (~16 ms/20L)

Strictly isolated under models/deepseek_v4_1_flash/ (0 modifications to upstream ax-kernels).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import axnn.dsl as ax
from ax_kernels.utils import token_slice
from ax_kernels.deepseek_v4_1_flash_c4.common import publish

from models.deepseek_v4_1_flash.kernels import linear_opt
from models.deepseek_v4_1_flash.kernels.moe_macro_xexp_opt import route_and_init_accumulator_no_mhc
from models.deepseek_v4_1_flash.kernels.moe_macro_opt import routed_macro_prefill_compacted
from models.deepseek_v4_1_flash.kernels.moe_macro import route_and_init_accumulator_macro, routed_macro_prefill_nmc
from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import PAIRS_01_23, PAIRS_03_12
from models.deepseek_v4_1_flash.kernels.supergraph_opt import install_supergraph_neulink_hook
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools import compile_p2_layer_fused_aot as cp2
from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_moe_weights


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _emit_chunked_put(tensor, peer: int, chunk_rows: int = 128):
    n_rows = tensor.shape[0]
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        sub = tensor[r0:r1, :]
        ax.parallel.shmem_put(dst=sub, src=sub, pe=peer)


def _emit_chunked_get_acc(tensor, peer: int, chunk_rows: int = 128):
    n_rows = tensor.shape[0]
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        sub = tensor[r0:r1, :]
        ax.parallel.shmem_get_accumulate(dst=sub, src=sub, pe=peer)


def neulink_allgather_2048_split_bf16(
    partial,
    even_s1_b, even_s1_a, even_s2_b, even_s2_a,
    odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
    *,
    rank: int,
    parity: str = "even",
    chunk_rows: int = 128,
):
    """2-Stream Split-Half Ring AllGather on `partial[2048, 5120]`: rank `r` owns `q[r]`, gathers all 4 quarters."""
    rows = partial.shape[0]
    assert rows % 8 == 0
    q = rows // 4
    h = q // 2
    publish(partial)
    # Pre-register all 8 half-quarter views in chip-invariant order.
    q_lo = [partial[i * q : i * q + h, :] for i in range(4)]
    q_hi = [partial[i * q + h : (i + 1) * q, :] for i in range(4)]
    if ax.program_id(0) != 0:
        return partial

    if parity == "even":
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
    else:
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a

    st_b, st_a = ax.parallel.stream(), ax.parallel.stream()

    # Stream A (lo halves): Round 1 = PAIRS_01_23 (2.62 MB), Round 2 = PAIRS_03_12 (5.24 MB)
    with st_a:
        anchor_a = q_lo[rank][0:1, :16]
        ax.parallel.shmem_put(dst=anchor_a, src=anchor_a, pe=rank)
        p1 = PAIRS_01_23[rank]
        ax.parallel.shmem_signal_update(curr_s1_a, 1, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_a, 1)
        ax.parallel.shmem_signal_update(prev_s1_a, 0, ax.SigOp.SET, rank)
        _emit_chunked_put(q_lo[rank], p1, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s1_a, 2, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_a, 2)

        p2 = PAIRS_03_12[rank]
        ax.parallel.shmem_signal_update(curr_s2_a, 1, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_a, 1)
        ax.parallel.shmem_signal_update(prev_s2_a, 0, ax.SigOp.SET, rank)
        for qi in ((0, 1) if rank in (0, 1) else (2, 3)):
            _emit_chunked_put(q_lo[qi], p2, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s2_a, 2, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_a, 2)

    # Stream B (hi halves): Round 1 = PAIRS_03_12 (2.62 MB), Round 2 = PAIRS_01_23 (5.24 MB)
    with st_b:
        anchor_b = q_hi[rank][0:1, :16]
        ax.parallel.shmem_put(dst=anchor_b, src=anchor_b, pe=rank)
        p1 = PAIRS_03_12[rank]
        ax.parallel.shmem_signal_update(curr_s1_b, 1, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_b, 1)
        ax.parallel.shmem_signal_update(prev_s1_b, 0, ax.SigOp.SET, rank)
        _emit_chunked_put(q_hi[rank], p1, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s1_b, 2, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_b, 2)

        p2 = PAIRS_01_23[rank]
        ax.parallel.shmem_signal_update(curr_s2_b, 1, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_b, 1)
        ax.parallel.shmem_signal_update(prev_s2_b, 0, ax.SigOp.SET, rank)
        for qi in ((0, 3) if rank in (0, 3) else (1, 2)):
            _emit_chunked_put(q_hi[qi], p2, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s2_b, 2, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_b, 2)

    return partial


def neulink_reducescatter_2048_split_bf16(
    partial,
    even_s1_b, even_s1_a, even_s2_b, even_s2_a,
    odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
    *,
    rank: int,
    parity: str = "odd",
    chunk_rows: int = 128,
):
    """2-Stream Split-Half ReduceScatter on `partial[2048, 5120]`: leaves full 4-rank sum in `q[rank]`."""
    rows = partial.shape[0]
    assert rows % 8 == 0
    q = rows // 4
    h = q // 2
    publish(partial)
    q_lo = [partial[i * q : i * q + h, :] for i in range(4)]
    q_hi = [partial[i * q + h : (i + 1) * q, :] for i in range(4)]
    if ax.program_id(0) != 0:
        return partial

    if parity == "even":
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
    else:
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a

    st_b, st_a = ax.parallel.stream(), ax.parallel.stream()

    # Stream A (lo halves): Round 1 = PAIRS_01_23 (get_acc 2 quarters), Round 2 = PAIRS_03_12 (get_acc own quarter)
    with st_a:
        anchor_a = q_lo[rank][0:1, :16]
        ax.parallel.shmem_put(dst=anchor_a, src=anchor_a, pe=rank)
        p1 = PAIRS_01_23[rank]
        ax.parallel.shmem_signal_update(curr_s1_a, 1, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_a, 1)
        ax.parallel.shmem_signal_update(prev_s1_a, 0, ax.SigOp.SET, rank)
        for qi in ((0, 3) if rank in (0, 3) else (1, 2)):
            _emit_chunked_get_acc(q_lo[qi], p1, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s1_a, 2, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_a, 2)

        p2 = PAIRS_03_12[rank]
        ax.parallel.shmem_signal_update(curr_s2_a, 1, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_a, 1)
        ax.parallel.shmem_signal_update(prev_s2_a, 0, ax.SigOp.SET, rank)
        _emit_chunked_get_acc(q_lo[rank], p2, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s2_a, 2, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_a, 2)

    # Stream B (hi halves): Round 1 = PAIRS_03_12 (get_acc 2 quarters), Round 2 = PAIRS_01_23 (get_acc own quarter)
    with st_b:
        anchor_b = q_hi[rank][0:1, :16]
        ax.parallel.shmem_put(dst=anchor_b, src=anchor_b, pe=rank)
        p1 = PAIRS_03_12[rank]
        ax.parallel.shmem_signal_update(curr_s1_b, 1, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_b, 1)
        ax.parallel.shmem_signal_update(prev_s1_b, 0, ax.SigOp.SET, rank)
        for qi in ((0, 1) if rank in (0, 1) else (2, 3)):
            _emit_chunked_get_acc(q_hi[qi], p1, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s1_b, 2, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_b, 2)

        p2 = PAIRS_01_23[rank]
        ax.parallel.shmem_signal_update(curr_s2_b, 1, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_b, 1)
        ax.parallel.shmem_signal_update(prev_s2_b, 0, ax.SigOp.SET, rank)
        _emit_chunked_get_acc(q_hi[rank], p2, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s2_b, 2, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_b, 2)

    return partial


def neulink_allgather_hi_2048_split_bf16(
    partial,
    even_s1_b, even_s1_a, even_s2_b, even_s2_a,
    odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
    *,
    rank: int,
    parity: str = "even",
    chunk_rows: int = 128,
):
    """P13b 2-Stream Split-Half Ring AllGather for sub1 ONLY (`rows 256..512` of each rank quarter)."""
    rows = partial.shape[0]
    assert rows % 16 == 0
    q = rows // 4
    h = q // 2
    hh = h // 2
    publish(partial)
    q_hi_a = [partial[i * q + h : i * q + h + hh, :] for i in range(4)]
    q_hi_b = [partial[i * q + h + hh : (i + 1) * q, :] for i in range(4)]
    if ax.program_id(0) != 0:
        return partial

    if parity == "even":
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
    else:
        curr_s1_b, curr_s1_a, curr_s2_b, curr_s2_a = odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a
        prev_s1_b, prev_s1_a, prev_s2_b, prev_s2_a = even_s1_b, even_s1_a, even_s2_b, even_s2_a

    st_b, st_a = ax.parallel.stream(), ax.parallel.stream()

    with st_a:
        anchor_a = q_hi_a[rank][0:1, :16]
        ax.parallel.shmem_put(dst=anchor_a, src=anchor_a, pe=rank)
        p1 = PAIRS_01_23[rank]
        ax.parallel.shmem_signal_update(curr_s1_a, 1, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_a, 1)
        ax.parallel.shmem_signal_update(prev_s1_a, 0, ax.SigOp.SET, rank)
        _emit_chunked_put(q_hi_a[rank], p1, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s1_a, 2, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_a, 2)

        p2 = PAIRS_03_12[rank]
        ax.parallel.shmem_signal_update(curr_s2_a, 1, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_a, 1)
        ax.parallel.shmem_signal_update(prev_s2_a, 0, ax.SigOp.SET, rank)
        for qi in ((0, 1) if rank in (0, 1) else (2, 3)):
            _emit_chunked_put(q_hi_a[qi], p2, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s2_a, 2, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_a, 2)

    with st_b:
        anchor_b = q_hi_b[rank][0:1, :16]
        ax.parallel.shmem_put(dst=anchor_b, src=anchor_b, pe=rank)
        p1 = PAIRS_03_12[rank]
        ax.parallel.shmem_signal_update(curr_s1_b, 1, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_b, 1)
        ax.parallel.shmem_signal_update(prev_s1_b, 0, ax.SigOp.SET, rank)
        _emit_chunked_put(q_hi_b[rank], p1, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s1_b, 2, ax.SigOp.SET, p1)
        ax.parallel.signal_wait(curr_s1_b, 2)

        p2 = PAIRS_01_23[rank]
        ax.parallel.shmem_signal_update(curr_s2_b, 1, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_b, 1)
        ax.parallel.shmem_signal_update(prev_s2_b, 0, ax.SigOp.SET, rank)
        for qi in ((0, 3) if rank in (0, 3) else (1, 2)):
            _emit_chunked_put(q_hi_b[qi], p2, chunk_rows)
        ax.parallel.shmem_signal_update(curr_s2_b, 2, ax.SigOp.SET, p2)
        ax.parallel.signal_wait(curr_s2_b, 2)

    return partial


def compile_allgather_hi_one(out_dir_str: str, rank: int, chunk_rows: int = 128) -> tuple[str, dict]:
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = 2048
    fname = f"neulink_ag_hi_even_c{chunk_rows}_t{rows}_r{rank}.axmodel"
    dst = out_dir / fname
    pt_dst = out_dir / f"{fname}.patch_table.txt"
    key = f"k=neulink_ag_hi_even_r{rank}|T={rows}"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"dsv41_aghi_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        dump = Path(td) / "dump"

        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)
        def neulink_ag_hi_2048_even(
            partial,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
        ):
            neulink_allgather_hi_2048_split_bf16(
                partial,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="even", chunk_rows=chunk_rows,
            )
            return partial

        neulink_ag_hi_2048_even[4, 4]
        call_kw = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = neulink_ag_hi_2048_even._compile_neulink_brun((), call_kw)
        cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)
    sec = round(time.perf_counter() - t0, 1)
    return key, {
        "filename": fname,
        "patch_table": pt_dst.name,
        "patch_sites": sites,
        "neulink_fused": True,
        "neulink_parity": "even",
        "neulink_sym_slot": "attn",
        "bytes": dst.stat().st_size,
        "sha256": _sha256(dst),
        "sec": sec,
    }


def compile_allgather_one(out_dir_str: str, rank: int, chunk_rows: int = 128) -> tuple[str, dict]:
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"neulink_ag_even_t2048_r{rank}.axmodel"
    dst = out_dir / fname
    pt_dst = out_dir / f"{fname}.patch_table.txt"
    key = f"k=neulink_add_even_r{rank}|T=2048"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"dsv41_ag_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        dump = Path(td) / "dump"

        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)
        def sp4_allgather_2048(
            partial,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
        ):
            neulink_allgather_2048_split_bf16(
                partial,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="even", chunk_rows=chunk_rows,
            )
            return partial

        sp4_allgather_2048[4, 4]
        call_kw = {
            "partial": torch.empty((2048, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = sp4_allgather_2048._compile_neulink_brun((), call_kw)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)
    sec = round(time.perf_counter() - t0, 1)
    return key, {
        "filename": fname,
        "patch_table": pt_dst.name,
        "patch_sites": sites,
        "neulink_fused": True,
        "neulink_parity": "even",
        "neulink_sym_slot": "attn",
        "bytes": dst.stat().st_size,
        "sha256": _sha256(dst),
        "sec": sec,
    }


def compile_moe_rs_one(
    out_dir_str: str, rank: int, lanes: int, chunk_rows: int = 128, use_w10: bool = False
) -> tuple[str, dict]:
    upstream_moe = importlib.import_module("ax_kernels.deepseek_v4_1_flash_c4.moe")
    upstream_moe.linear = linear_opt.linear
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = 2048
    pfx = "w10_" if use_w10 else ""
    fname = f"{pfx}moe_macro_2048_sp4_ep4_l{lanes}_rs_nvfp4_nl_r{rank}.axmodel"
    dst = out_dir / fname
    pt_dst = out_dir / f"{fname}.patch_table.txt"
    key = f"k=moe_prefill_sp4_r{rank}|prec=nvfp4|T=2048|h=0"
    ep_rank = rank

    t0 = time.perf_counter()
    mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision="nvfp4", moe_tp=1)

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"dsv41_rs_l{lanes}_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        dump = Path(td) / "dump"

        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)
        def moe_macro_2048_sp4_ep4_rs(
            tmp_x, valid,
            router_shared_gate_up, router_shared_scale, bias,
            shared_down, shared_down_scale,
            expert_gate_up, expert_gate_up_scale,
            expert_down, expert_down_scale,
            partial, router_bf16,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
        ):
            r_n, hidden = tmp_x.shape
            core = ax.program_id(0)
            columns = token_slice(core, 4, hidden)
            if use_w10:
                ids, probs, acc = route_and_init_accumulator_macro(
                    tmp_x, valid, router_shared_gate_up, router_shared_scale, bias,
                    (shared_down[columns], shared_down_scale[columns]), columns, router_bf16=router_bf16,
                )
                total = routed_macro_prefill_nmc(
                    tmp_x, ids, probs, (expert_gate_up, expert_gate_up_scale),
                    (expert_down, expert_down_scale), acc, ep_rank, lanes=lanes,
                )
            else:
                ids, probs, acc = route_and_init_accumulator_no_mhc(
                    tmp_x, valid, router_shared_gate_up, router_shared_scale, bias,
                    (shared_down[columns], shared_down_scale[columns]), columns, router_bf16=router_bf16,
                )
                total = routed_macro_prefill_compacted(
                    tmp_x, ids, probs, (expert_gate_up, expert_gate_up_scale),
                    (expert_down, expert_down_scale), acc, ep_rank, lanes=lanes,
                )
            ax.dsl.store(total[:r_n], r=partial[:, columns])
            neulink_reducescatter_2048_split_bf16(
                partial,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="odd", chunk_rows=chunk_rows,
            )
            return partial

        moe_macro_2048_sp4_ep4_rs[4, 4]
        call_kw = {
            **{k: v for k, v in mw.items() if k in (
                "router_shared_gate_up", "router_shared_scale", "bias",
                "shared_down", "shared_down_scale",
                "expert_gate_up", "expert_gate_up_scale",
                "expert_down", "expert_down_scale", "router_bf16",
            )},
            "tmp_x": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "valid": torch.ones((rows,), dtype=torch.uint8),
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = moe_macro_2048_sp4_ep4_rs._compile_neulink_brun((), call_kw)
        cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)
    sec = round(time.perf_counter() - t0, 1)
    return key, {
        "filename": fname,
        "patch_table": pt_dst.name,
        "patch_sites": sites,
        "neulink_fused": True,
        "neulink_parity": "odd",
        "neulink_sym_slot": "moe",
        "bytes": dst.stat().st_size,
        "sha256": _sha256(dst),
        "sec": sec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lanes", type=int, default=64, choices=(32, 64, 96, 128))
    ap.add_argument("--only", choices=("all", "ag", "ag_hi", "moe"), default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-rows", type=int, default=128)
    ap.add_argument("--w10", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        if args.only in ("all", "ag"):
            for r in range(4):
                futs[ex.submit(compile_allgather_one, args.out_dir, r, args.chunk_rows)] = ("ag", r)
        if args.only in ("all", "ag_hi"):
            for r in range(4):
                futs[ex.submit(compile_allgather_hi_one, args.out_dir, r, args.chunk_rows)] = ("ag_hi", r)
        if args.only in ("all", "moe"):
            for r in range(4):
                futs[ex.submit(compile_moe_rs_one, args.out_dir, r, args.lanes, args.chunk_rows, args.w10)] = ("moe", r)
        for fut in as_completed(futs):
            kind, r = futs[fut]
            k, ent = fut.result()
            entries[k] = ent
            print(f"[PASS {kind} r={r}] {ent['filename']} ({ent['bytes']/1e6:.2f}MB, sites={ent['patch_sites']}, {ent['sec']}s)", flush=True)

    out_json = Path(args.out_dir) / f"sp4_fast_comm_l{args.lanes}_{args.only}.json"
    out_json.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
