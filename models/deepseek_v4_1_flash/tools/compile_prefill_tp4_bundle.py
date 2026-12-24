#!/usr/bin/env python3
"""Compile TP4 Prefill Attention (T=64/128/256) + EP4 Prefill MoE (T=64/128/256/2048) for any precision & context_len.

Uses `_compile_neulink_brun` + `wrap` (zero libax_dsl.so dependency) and shares exact TP4 weights
with P4 Super-Blocks (0 B extra weight CMM!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
npu_dir = os.environ.get("NPU_CODEBASE_DIR")
if npu_dir:
    for sub in ("ax-kernels", "axnn"):
        p_sub = str(Path(npu_dir) / sub)
        if p_sub not in sys.path:
            sys.path.insert(0, p_sub)

import torch
import axnn.dsl as ax
from axnn.backend import BACKEND
from axnn.backend.base import GenOption
from axnn.yamain.neu_wrapper import wrap
from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer

from models.deepseek_v4_1_flash.kernels.attention_batched_opt import attention_batched_opt
from models.deepseek_v4_1_flash.kernels.attention_prefill_opt import attention_prefill_swa256_opt
from models.deepseek_v4_1_flash.kernels.attention_prefill_v2_opt import (
    attention_prefill_v2_opt,
)
from models.deepseek_v4_1_flash.kernels.moe_prefill_opt import moe_prefill_opt
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools.compile_p4_supergraph_aot import (
    _kv_cap_per_seq,
    _make_attn_tp4_weights,
)
from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_moe_weights

ATTN_MODES = [
    (0, "swa_L00", False),
    (2, "full_L02", False),
    (2, "full_L02", True),
    (3, "reuse_L03", False),
    (20, "publish_L20", False),
    (21, "reuse_L21", False),
    (32, "reindex_L32", False),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compile_one(task: dict) -> dict:
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / task["filename"]
    if dst.exists() and dst.stat().st_size > 1000:
        nbytes = dst.stat().st_size
        return {
            "logical_key": task["logical_key"],
            "filename": task["filename"],
            "entry": {"filename": task["filename"], "bytes": nbytes, "sha256": _sha256(dst)},
            "elapsed_s": 0.0,
            "bytes": nbytes,
        }

    t0 = time.perf_counter()
    kind = task["kind"]
    rows = task["rows"]
    prec = task["precision"]

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix="pf_tp4_") as td:
        dump = Path(td) / "dump"
        if kind == "moe_prefill_opt":
            fn = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)(
                moe_prefill_opt.func
            )
            mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision=prec, moe_tp=task.get("moe_tp", 1))
            kw = {
                **mw,
                "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
                "post": torch.empty((rows, 4), dtype=torch.float32),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
                "tmp_x": torch.empty((rows, 5120), dtype=torch.bfloat16),
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "valid": torch.ones((rows,), dtype=torch.uint8),
                "next_pre": torch.empty((rows, 4), dtype=torch.float32),
                "rank": task["rank"],
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
                "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                "lanes": 16 if rows <= 128 else 32,
                "opt_k_prefetch": False,
                "opt_merge_down_spans": True,
            }
        elif kind in ("attention_batched_opt", "attention_prefill_opt"):
            layer = task["layer"]
            with_carry = task["carry"]
            ctx = task["context_len"]
            max_slots = task["max_slots"]
            desc = describe_layer(layer)
            mode = desc.mode
            ratio = desc.ratio
            cap_per_seq = _kv_cap_per_seq(ctx, ratio)
            swa_cap = max_slots * 256 + 1
            main_cap = max_slots * cap_per_seq + 1
            # Exact match to precompile_prefill_aot.py & dsv41_meta_slab_layout: always pass full rows!
            n_pairs = rows
            target_fn = (
                attention_batched_opt.func
                if kind == "attention_batched_opt"
                else (attention_prefill_swa256_opt.func if mode == "swa" else attention_prefill_v2_opt.func)
            )
            fn = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)(
                target_fn
            )
            aw = _make_attn_tp4_weights(layer, prec, "cpu")
            kw = {
                **aw,
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "positions": torch.arange(rows, dtype=torch.int32),
                "cos": torch.ones((rows, 32), dtype=torch.float32),
                "sin": torch.zeros((rows, 32), dtype=torch.float32),
                "swa_base": torch.zeros((rows,), dtype=torch.int32),
                "swa_write_dest": torch.arange(rows, dtype=torch.int32),
                "main_base": torch.zeros((rows,), dtype=torch.int32),
                "pair_a_idx": torch.zeros((n_pairs,), dtype=torch.int32),
                "pair_b_idx": torch.zeros((n_pairs,), dtype=torch.int32),
                "main_write_dest": torch.zeros((n_pairs,), dtype=torch.int32),
                "ccos": torch.ones((n_pairs, 32), dtype=torch.float32),
                "csin": torch.zeros((n_pairs, 32), dtype=torch.float32),
                "swa": torch.zeros((swa_cap, 512), dtype=torch.float8_e4m3fn),
                "swa_scale": torch.full((swa_cap, 16), 120, dtype=torch.uint8),
                "main": torch.zeros((main_cap, 256), dtype=torch.uint8) if mode != "swa" else None,
                "main_scale": torch.full((main_cap, 32), 120, dtype=torch.uint8).view(torch.float8_e4m3fn) if mode != "swa" else None,
                "index": torch.zeros((main_cap, 64), dtype=torch.uint8) if mode != "swa" else None,
                "index_scale": torch.full((main_cap, 4), 120, dtype=torch.uint8) if mode != "swa" else None,
                "selected": torch.zeros((rows, 512), dtype=torch.int32) if mode != "swa" else None,
                "blocks": torch.zeros((rows, 2048), dtype=torch.int32) if mode in ("publish", "reindex") else None,
                "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
                "post": torch.empty((rows, 4), dtype=torch.float32),
                "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
                "next_pre": torch.empty((rows, 4), dtype=torch.float32),
                "mode": mode,
                "ratio": ratio,
                "cap_per_seq": cap_per_seq,
                "valid_lengths": torch.ones((rows,), dtype=torch.int32) if mode != "swa" else None,
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
                "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
                "carry_pool": torch.zeros((max_slots, 2, 512), dtype=torch.float32) if (with_carry and mode == "full") else None,
                "verify_carry": torch.empty((rows, 2, 512), dtype=torch.float32) if mode == "full" else None,
                "opt_prefetch_proj": True,
                "opt_proj_slab": 256,
            }
            if kind == "attention_prefill_opt":
                kw["tmp_q"] = torch.empty((rows, 8192), dtype=torch.bfloat16) if mode != "swa" else None
                kw["opt_preselected"] = False
        else:
            raise ValueError(kind)

        fn[4, 4]
        asm_orig, backend = fn._compile_neulink_brun((), kw)
        for name, spec in asm_orig.io_specs.items():
            if name.endswith("_offset"):
                asm_orig.buffers[name] = bytes(spec.size)
        wrap(backend.serialize(asm_orig, GenOption()), BACKEND.AX8860, dst)

    el = round(time.perf_counter() - t0, 1)
    nbytes = dst.stat().st_size
    return {
        "logical_key": task["logical_key"],
        "filename": task["filename"],
        "entry": {"filename": task["filename"], "bytes": nbytes, "sha256": _sha256(dst)},
        "elapsed_s": el,
        "bytes": nbytes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--precision", choices=("native", "hybrid4", "mxfp4", "nvfp4"), required=True)
    ap.add_argument("--context-len", type=int, default=4096)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--part", choices=("attn", "moe", "all"), default="all")
    ap.add_argument("--moe-tp", type=int, choices=[1, 2, 4], default=1)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    prec = args.precision
    ctx = args.context_len
    ms = args.max_slots

    if args.part in ("moe", "all"):
        for rows in (64, 128, 256, 2048):
            for r in range(4):
                tasks.append({
                    "kind": "moe_prefill_opt",
                    "rows": rows,
                    "rank": r,
                    "precision": prec,
                    "moe_tp": args.moe_tp,
                    "out_dir": str(out_dir),
                    "filename": f"moe_prefill_opt_{prec}_t{rows}_r{r}.axmodel",
                    "logical_key": f"k=moe_prefill_opt_r{r}|prec={prec}|T={rows}|h=0",
                })

    if args.part in ("attn", "all"):
        for rows, kind in ((64, "attention_batched_opt"), (128, "attention_prefill_opt"), (256, "attention_prefill_opt")):
            for layer, mname, carry in ATTN_MODES:
                kname = (kind + "_carry") if carry else kind
                fn_tag = f"{kname}_tp4_{prec}_t{rows}_{mname}_ctx{ctx}_s{ms}.axmodel"
                # Note: TP4 prefill attention is identical across ranks 0..3 -> register shared_roles OR rank 0..3?
                # Wait: dsv41_plan.cpp checks k=attention_prefill_opt (shared_roles, auto-detects TP4 from wqb shape!)
                tasks.append({
                    "kind": kind,
                    "rows": rows,
                    "layer": layer,
                    "carry": carry,
                    "precision": prec,
                    "context_len": ctx,
                    "max_slots": ms,
                    "out_dir": str(out_dir),
                    "filename": fn_tag,
                    "logical_key": f"k={kname}|prec={prec}|T={rows}|mode={mname}|ctx={ctx}|slab=256",
                })

    t0 = time.perf_counter()
    entries = {}
    ok = 0
    failed = []
    workers = min(args.workers, len(tasks))
    print(f"[pf-tp4] Compiling {len(tasks)} models (part={args.part}, prec={prec}, ctx={ctx}, slots={ms}, workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(compile_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                entries[res["logical_key"]] = res["entry"]
                ok += 1
                print(f"[{ok}/{len(tasks)}] PASS {res['filename']} ({res['elapsed_s']}s, {res['bytes']/1e6:.2f}MB, wall={time.perf_counter()-t0:.0f}s)", flush=True)
            except Exception as e:
                failed.append((t["filename"], repr(e)))
                print(f"[FAIL] {t['filename']}: {e!r}", flush=True)

    ent_path = out_dir / f"prefill_tp4_{args.part}_{prec}_ctx{ctx}_s{ms}.json"
    ent_path.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(f"[pf-tp4] DONE: {ok}/{len(tasks)} PASS, {len(failed)} FAIL in {time.perf_counter()-t0:.1f}s -> {ent_path}", flush=True)
    if failed:
        for fn, err in failed:
            print(f"  FAILED: {fn}: {err}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
