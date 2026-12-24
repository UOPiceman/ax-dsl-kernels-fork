#!/usr/bin/env python3
"""Wave-9 P4c: Compile all 6 Native-FP4 SP4 Replicated 64-Head Attention + Fused FFN Prep kernels.

Combines:
  - Hardware-native FP4 (`float4_e2m1fn_x2` + `float8_e8m0fnu`) `main` + `index` KV (full FP32 scores/softmax)
  - 4x tmp_q DDR reuse in `_project_woa_from_ddr_synced` (-1.92 GB DDR / 20L, bit-exact)
  - Fused FFN `begin_branch` inside `sp4_attn_rep` with `partial_ocm` in SHARED_OCM
    (eliminates `sp4_mhc_ffn_prep_t512` launch + 1.05 GB DDR roundtrips / 20L, bit-exact!).
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import axnn.dsl as ax
from axnn.backend import BACKEND
from axnn.backend.base import GenOption
from axnn.yamain.neu_wrapper import wrap
from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
from ax_kernels.deepseek_v4_1_flash_c4.cache import packed_cache_views

from models.deepseek_v4_1_flash.kernels.attention_prefill_opt import attention_prefill_swa256_opt
from models.deepseek_v4_1_flash.kernels.attention_prefill_v2_opt import attention_prefill_v2_opt
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools.compile_p4_supergraph_aot import _kv_cap_per_seq
from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_attn_weights

SP4_ATTN_MODES = [
    (0,  "swa_L00",     False, "sp4_attn_rep"),
    (2,  "full_L02",    True,  "sp4_attn_rep_carry"),
    (3,  "reuse_L03",   False, "sp4_attn_rep"),
    (20, "publish_L20", False, "sp4_attn_rep"),
    (21, "reuse_L21",   False, "sp4_attn_rep"),
    (32, "reindex_L32", False, "sp4_attn_rep"),
]

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def compile_one(out_dir_str: str, layer: int, mode_tag: str, with_carry: bool, k_prefix: str, ctx: int, max_slots: int) -> tuple[str, dict]:
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = 256
    desc = describe_layer(layer)
    mode, ratio = desc.mode, desc.ratio
    cap_per_seq = _kv_cap_per_seq(ctx, ratio) if mode != "swa" else 0
    swa_cap = max_slots * 256 + 1
    main_cap = (max_slots * cap_per_seq + 1) if mode != "swa" else 0

    fname = f"{k_prefix}_{mode_tag}_nvfp4_p4c_ffn_t{rows}_ctx{ctx}_s{max_slots}.axmodel"
    dst = out_dir / fname
    lkey = f"k={k_prefix}|prec=nvfp4|T={rows}|mode={mode_tag}|ctx={ctx}|slots={max_slots}"

    t0 = time.perf_counter()
    aw = _make_attn_weights(layer, "cpu", prefill_2d=False, precision="nvfp4")

    if mode != "swa":
        main_fp4, main_s_e4 = packed_cache_views(torch.zeros((main_cap, 256), dtype=torch.uint8), torch.full((main_cap, 32), 120, dtype=torch.uint8), 16, native=True)
        idx_fp4, idx_s_e8 = packed_cache_views(torch.zeros((main_cap, 64), dtype=torch.uint8), torch.full((main_cap, 4), 120, dtype=torch.uint8), 32, native=True)
    else:
        main_fp4 = main_s_e4 = idx_fp4 = idx_s_e8 = None

    target_fn = attention_prefill_swa256_opt.func if mode == "swa" else attention_prefill_v2_opt.func

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"w9_p4c_{mode_tag}_") as td:
        dump = Path(td) / "dump"
        fn = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, dump_path=dump, check=ax.Check.NO_CHECK)(target_fn)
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
            "pair_a_idx": torch.zeros((rows,), dtype=torch.int32),
            "pair_b_idx": torch.zeros((rows,), dtype=torch.int32),
            "main_write_dest": torch.zeros((rows,), dtype=torch.int32),
            "ccos": torch.ones((rows, 32), dtype=torch.float32),
            "csin": torch.zeros((rows, 32), dtype=torch.float32),
            "swa": torch.zeros((swa_cap, 512), dtype=torch.float8_e4m3fn),
            "swa_scale": torch.full((swa_cap, 16), 120, dtype=torch.uint8),
            "main": main_fp4,
            "main_scale": main_s_e4,
            "index": idx_fp4,
            "index_scale": idx_s_e8,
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
            "tmp_q": torch.empty((rows, 32768), dtype=torch.bfloat16) if mode != "swa" else None,
            "opt_prefetch_proj": True,
            "opt_proj_slab": 256,
            "opt_preselected": False,
            # Fused FFN mHC prep inputs/outputs (eliminates sp4_mhc_ffn_prep_t512!)
            "m_hc": torch.zeros((24, 20480), dtype=torch.bfloat16),
            "m_base": torch.zeros(24, dtype=torch.float32),
            "m_gain": torch.full((3,), 0.1, dtype=torch.float32),
            "m_norm": torch.ones(5120, dtype=torch.bfloat16),
            "mid_x_out": torch.empty((rows, 5120), dtype=torch.bfloat16),
            "ffn_residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
            "ffn_next_pre": torch.empty((rows, 4), dtype=torch.float32),
            "ffn_post": torch.empty((rows, 4), dtype=torch.float32),
            "ffn_comb": torch.empty((rows, 4, 4), dtype=torch.float32),
        }
        if mode != "swa":
            kw["opt_ocm_decode_main"] = False
            kw["opt_skip_main_append"] = True
            kw["opt_bf16_ctx"] = False
        fn[4, 4]
        asm_orig, backend = fn._compile_neulink_brun((), kw)
        for name, spec in asm_orig.io_specs.items():
            if name.endswith("_offset"):
                asm_orig.buffers[name] = bytes(spec.size)
        wrap(backend.serialize(asm_orig, GenOption()), BACKEND.AX8860, dst)

    dt = round(time.perf_counter() - t0, 1)
    return lkey, {"filename": fname, "bytes": dst.stat().st_size, "sha256": _sha256(dst), "sec": dt}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.perf_counter()
    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(compile_one, args.out_dir, l, tag, carry, kp, args.ctx, args.max_slots): tag for (l, tag, carry, kp) in SP4_ATTN_MODES}
        for fut in as_completed(futs):
            tag = futs[fut]
            k, ent = fut.result()
            entries[k] = ent
            print(f"[PASS {tag}] {ent['filename']} ({ent['bytes']/1e6:.2f}MB, {ent['sec']}s)", flush=True)
    out_j = Path(args.out_dir) / "w9_p4c_fused_ffn_attn.json"
    out_j.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(f"ALL 6 P4c FUSED-FFN ATTN DONE in {time.perf_counter()-t0:.1f}s -> {out_j}", flush=True)

if __name__ == "__main__":
    main()
