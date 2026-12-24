#!/usr/bin/env python3
"""Compile Wave-9/10 2-Stream Hardware-Pipelined NeuLink C2C Communication Kernels.

Compiles standalone NeuLink C2C kernels (4 ranks x 5 ops):
  1. neulink_ag_even_c256_t2048_r{0..3}: 2-stream split-half AllGather on [2048, 5120] BF16.
  2. sp4_c2c_shift_56_2s_r{0..3}: 2-stream self-resetting C2C shift for 56-row (256 SWA) carry.
  3. sp4_c2c_shift_32_2s_r{0..3}: 2-stream dual-port C2C shift for 32-row (128 SWA aligned) carry.
  4. sp4_c2c_ag_320k_2s_r{0..3}: 2-stream dual-port C2C AllGather for 128-row KV buffer.
  5. sp4_c2c_r3_to_r0_280_2s_r{0..3} / sp4_c2c_r3_to_all_280_2s_r{0..3}: 20L SWA publish/bcast.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.common import publish
from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import PAIRS_01_23, PAIRS_03_12
from models.deepseek_v4_1_flash.kernels.supergraph_opt import install_supergraph_neulink_hook
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools import compile_p2_layer_fused_aot as cp2


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _emit_chunked_put(tensor, peer: int, chunk_rows: int = 256):
    n = tensor.shape[0]
    for r0 in range(0, n, chunk_rows):
        sub = tensor[r0 : min(r0 + chunk_rows, n), :]
        ax.parallel.shmem_put(dst=sub, src=sub, pe=peer)


def _handshake_put_and_reset(peer: int, rank: int, sig_e, sig_o, put_fn=None):
    """Self-resetting 2-phase barrier: even 0->1->2 (reset odd=0) + odd 0->1->2 (reset even=0)."""
    ax.parallel.shmem_signal_update(sig_e, 1, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_e, 1)
    ax.parallel.shmem_signal_update(sig_o, 0, ax.SigOp.SET, rank)
    if put_fn is not None:
        put_fn(peer)
    ax.parallel.shmem_signal_update(sig_e, 2, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_e, 2)

    ax.parallel.shmem_signal_update(sig_o, 1, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_o, 1)
    ax.parallel.shmem_signal_update(sig_e, 0, ax.SigOp.SET, rank)
    ax.parallel.shmem_signal_update(sig_o, 2, ax.SigOp.SET, peer)
    ax.parallel.signal_wait(sig_o, 2)


def _emit_ag_stream(q_half, chip_id: int, p_first: int, p_second: int, r2_group, s1_e, s1_o, s2_e, s2_o):
    anchor = q_half[chip_id][0:1, :16]
    ax.parallel.shmem_put(dst=anchor, src=anchor, pe=chip_id)
    ax.parallel.shmem_signal_update(s1_e, 1, ax.SigOp.SET, p_first)
    ax.parallel.signal_wait(s1_e, 1)
    ax.parallel.shmem_signal_update(s1_o, 0, ax.SigOp.SET, chip_id)
    _emit_chunked_put(q_half[chip_id], p_first, 256)
    ax.parallel.shmem_signal_update(s1_e, 2, ax.SigOp.SET, p_first)
    ax.parallel.signal_wait(s1_e, 2)

    ax.parallel.shmem_signal_update(s2_e, 1, ax.SigOp.SET, p_second)
    ax.parallel.signal_wait(s2_e, 1)
    ax.parallel.shmem_signal_update(s2_o, 0, ax.SigOp.SET, chip_id)
    for qi in r2_group:
        _emit_chunked_put(q_half[qi], p_second, 256)
    ax.parallel.shmem_signal_update(s2_e, 2, ax.SigOp.SET, p_second)
    ax.parallel.signal_wait(s2_e, 2)


def compile_ag_c256_one(out_dir_str: str, rank: int) -> tuple[str, dict]:
    """2-Stream Split-Half AllGather on [2048, 5120] BF16 (chunk_rows=256)."""
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"neulink_ag_even_c256_t2048_r{rank}.axmodel"
    dst, pt_dst = out_dir / fname, out_dir / f"{fname}.patch_table.txt"
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"w9_p6_ag_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=Path(td) / "dump", check=ax.Check.NO_CHECK)
        def sp4_allgather_2048_c256(
            partial, even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a, chip_id: int = 0,
        ):
            publish(partial)
            if ax.program_id(0) != 0:
                return partial
            q_lo = [partial[i * 512 : i * 512 + 256, :] for i in range(4)]
            q_hi = [partial[i * 512 + 256 : (i + 1) * 512, :] for i in range(4)]
            st_b, st_a = ax.parallel.stream(), ax.parallel.stream()
            p1, p2 = PAIRS_01_23[chip_id], PAIRS_03_12[chip_id]
            with st_a:
                grp_a = (0, 1) if chip_id in (0, 1) else (2, 3)
                _emit_ag_stream(q_lo, chip_id, p1, p2, grp_a, even_s1_a, odd_s1_a, even_s2_a, odd_s2_a)
            with st_b:
                grp_b = (0, 3) if chip_id in (0, 3) else (1, 2)
                _emit_ag_stream(q_hi, chip_id, p2, p1, grp_b, even_s1_b, odd_s1_b, even_s2_b, odd_s2_b)
            return partial

        sp4_allgather_2048_c256[4, 4]
        call_kw = {
            "partial": torch.empty((2048, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = sp4_allgather_2048_c256._compile_neulink_brun((), call_kw)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)

    return f"k=neulink_add_even_r{rank}|T=2048", {
        "filename": fname, "patch_table": pt_dst.name, "patch_sites": sites,
        "neulink_fused": True, "neulink_parity": "even", "neulink_sym_slot": "attn",
        "bytes": dst.stat().st_size, "sha256": _sha256(dst), "sec": round(time.perf_counter() - t0, 1),
    }


def _c2c_kind_spec(kind: str, rank: int) -> tuple[int, str, str]:
    specs = {
        "shift":   (56,  f"sp4_c2c_shift_56_2s_r{rank}.axmodel",     f"k=sp4_c2c_shift_r{rank}|prec=nvfp4|T=56"),
        "shift32": (32,  f"sp4_c2c_shift_32_2s_r{rank}.axmodel",     f"k=sp4_c2c_shift_r{rank}|prec=nvfp4|T=32"),
        "ag320":   (128, f"sp4_c2c_ag_320k_2s_r{rank}.axmodel",      f"k=sp4_c2c_ag_320k_r{rank}|prec=nvfp4|T=128"),
        "r3all":   (280, f"sp4_c2c_r3_to_all_280_2s_r{rank}.axmodel", f"k=sp4_c2c_r3_to_all_r{rank}|prec=nvfp4|T=280"),
        "r3r0":    (280, f"sp4_c2c_r3_to_r0_280_2s_r{rank}.axmodel",  f"k=sp4_c2c_r3_to_r0_r{rank}|prec=nvfp4|T=280"),
    }
    return specs[kind]


def _emit_c2c_half(kind: str, half_buf, chip_id: int, is_hi: bool, s1_e, s1_o, s2_e, s2_o):
    p01, p03 = PAIRS_01_23[chip_id], PAIRS_03_12[chip_id]
    anc = half_buf[chip_id][0:1, :16] if kind not in ("r3r0", "r3all") else half_buf[0:1, :16]
    ax.parallel.shmem_put(dst=anc, src=anc, pe=chip_id)
    if kind == "ag320":
        p_a, p_b = (p03, p01) if is_hi else (p01, p03)
        grp = ((0, 3) if chip_id in (0, 3) else (1, 2)) if is_hi else ((0, 1) if chip_id in (0, 1) else (2, 3))
        _handshake_put_and_reset(p_a, chip_id, s1_e, s1_o, lambda p: _emit_chunked_put(half_buf[chip_id], p, 16))
        _handshake_put_and_reset(
            p_b, chip_id, s2_e, s2_o,
            lambda p: [_emit_chunked_put(half_buf[qi], p, 16) for qi in grp],
        )
        return
    if kind in ("shift", "shift32"):
        ch = 4 if kind == "shift32" else 7
        put_01 = (lambda p: _emit_chunked_put(half_buf[chip_id], p, ch)) if chip_id in (0, 2) else None
        put_03 = (lambda p: _emit_chunked_put(half_buf[1], p, ch)) if chip_id == 1 else None
        if kind == "shift32" and is_hi:
            _handshake_put_and_reset(p03, chip_id, s1_e, s1_o, put_03)
            _handshake_put_and_reset(p01, chip_id, s2_e, s2_o, put_01)
            return
        _handshake_put_and_reset(p01, chip_id, s1_e, s1_o, put_01)
        _handshake_put_and_reset(p03, chip_id, s2_e, s2_o, put_03)
        return
    r1_put = (lambda p: _emit_chunked_put(half_buf, p, 70)) if (kind == "r3all" and chip_id == 3) else None
    r2_send = (chip_id in (2, 3)) if kind == "r3all" else (chip_id == 3)
    r2_put = (lambda p: _emit_chunked_put(half_buf, p, 70)) if r2_send else None
    _handshake_put_and_reset(p01, chip_id, s1_e, s1_o, r1_put)
    _handshake_put_and_reset(p03, chip_id, s2_e, s2_o, r2_put)


def compile_c2c_2stream_one(out_dir_str: str, kind: str, rank: int) -> tuple[str, dict]:
    """2-Stream Self-Resetting Pure C2C KV collective (shift / shift32 / ag320 / r3r0 / r3all)."""
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, fname, key = _c2c_kind_spec(kind, rank)
    dst, pt_dst = out_dir / fname, out_dir / f"{fname}.patch_table.txt"
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"c2c2s_{kind}_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        @ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=Path(td) / "dump", check=ax.Check.NO_CHECK)
        def c2c_2stream_kernel(
            partial, even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a, chip_id: int = 0,
        ):
            publish(partial)
            if ax.program_id(0) != 0:
                return partial
            if kind in ("ag320", "shift", "shift32"):
                q, h = {"ag320": (32, 16), "shift": (14, 7), "shift32": (8, 4)}[kind]
                lo_buf = [partial[i * q : i * q + h, :] for i in range(4)]
                hi_buf = [partial[i * q + h : (i + 1) * q, :] for i in range(4)]
            else:
                lo_buf, hi_buf = partial[0:140, :], partial[140:280, :]
            st_b, st_a = ax.parallel.stream(), ax.parallel.stream()
            with st_a:
                _emit_c2c_half(kind, lo_buf, chip_id, False, even_s1_a, odd_s1_a, even_s2_a, odd_s2_a)
            with st_b:
                _emit_c2c_half(kind, hi_buf, chip_id, True, even_s1_b, odd_s1_b, even_s2_b, odd_s2_b)
            return partial

        c2c_2stream_kernel[4, 4]
        call_kw = {
            "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "chip_id": rank,
            **cfa.make_signal_descriptors(),
        }
        asm_orig, backend = c2c_2stream_kernel._compile_neulink_brun((), call_kw)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)

    return key, {
        "filename": fname, "patch_table": pt_dst.name, "patch_sites": sites,
        "neulink_fused": True, "neulink_parity": "even", "neulink_sym_slot": "attn",
        "bytes": dst.stat().st_size, "sha256": _sha256(dst), "sec": round(time.perf_counter() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Compile Wave-9/10 2-stream C2C AllGather & KV kernels.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(compile_ag_c256_one, args.out_dir, r) for r in range(4)]
        for kind in ("shift", "shift32", "ag320", "r3r0", "r3all"):
            futs += [ex.submit(compile_c2c_2stream_one, args.out_dir, kind, r) for r in range(4)]
        for fut in as_completed(futs):
            k, info = fut.result()
            entries[k] = info
            print(f"[PASS] {k} -> {info['filename']} ({info['bytes']} B, {info['sec']}s)", flush=True)
    (Path(args.out_dir) / "entries.json").write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
