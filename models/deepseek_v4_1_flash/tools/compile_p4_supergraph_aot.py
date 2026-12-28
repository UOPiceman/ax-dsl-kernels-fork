#!/usr/bin/env python3
"""P4 Super-Graph AOT Compiler for DeepSeek-V4.1-Flash (4xAX8860).

Compiles:
  - Stage 1: `mtp_3l_super_t{5,20,40}_r0..3` (12 models: 4 -> 1 launch)
  - Stage 2: 7 backbone Super-Block templates (40 -> 12 launches):
      sb_swa2, sb_full_r2, sb_carry_full_r2, sb_reuse3_r2,
      sb_pub_r3, sb_reidx_r3, sb_reidx_r3_tap
    parameterized by `rows` and `max_slots` (8 or 32).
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

_REPO_ROOT = Path(__file__).resolve().parents[3]
_NPU_ROOT = Path(os.environ.get("NPU_CODEBASE_DIR", str(_REPO_ROOT.parent / "npu-codebase")))
for _p in (str(_NPU_ROOT / "axnn"), str(_NPU_ROOT / "ax-kernels"), str(_REPO_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import axnn.dsl as ax

from models.deepseek_v4_1_flash.kernels.supergraph_opt import (
    install_supergraph_neulink_hook,
    make_backbone_superblock,
    make_mtp_3l_super,
)
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools import compile_p2_layer_fused_aot as cp2


SB_TEMPLATES = {
    "sb_swa2":          {"layer0": 0,  "modes": ("swa", "swa"),                     "carry": False, "tap": False},
    "sb_full_r2":       {"layer0": 2,  "modes": ("full", "reuse", "reuse"),         "carry": False, "tap": False},
    "sb_carry_full_r2": {"layer0": 2,  "modes": ("full", "reuse", "reuse"),         "carry": True,  "tap": False},
    "sb_reuse3_r2":     {"layer0": 3,  "modes": ("reuse", "reuse", "reuse"),        "carry": False, "tap": False},
    "sb_pub_r3":        {"layer0": 20, "modes": ("publish", "reuse", "reuse", "reuse"), "carry": False, "tap": False},
    "sb_reidx_r3":      {"layer0": 24, "modes": ("reindex", "reuse", "reuse", "reuse"), "carry": False, "tap": False},
    "sb_reidx_r3_tap":  {"layer0": 36, "modes": ("reindex", "reuse", "reuse", "reuse"), "carry": False, "tap": True},
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stack_k(t: torch.Tensor, k: int) -> torch.Tensor:
    return torch.stack([t] + [t.clone() for _ in range(k - 1)], dim=0).contiguous()


def _cat_k(t: torch.Tensor, k: int) -> torch.Tensor:
    return torch.cat([t] + [t.clone() for _ in range(k - 1)], dim=0).contiguous()


def _make_mtp_super_kwargs(rows: int, rank: int, batched: bool) -> dict:
    kw1 = cp2._make_mtp_kwargs(rows, rank)
    if batched:
        n_seqs = rows // 5
        kw1["window_kv"] = torch.zeros((n_seqs, 128, 512), dtype=torch.bfloat16)
        kw1["window_valid"] = torch.ones((n_seqs, 128), dtype=torch.uint8)
    hw, hs = cfa._make_mxfp8((32320, 5120))
    return {
        "residual": kw1["residual"], "incoming_pre": kw1["incoming_pre"],
        "prev_branch": kw1["prev_branch"], "prev_post": kw1["prev_post"], "prev_comb": kw1["prev_comb"],
        "mid_residual": kw1["mid_residual"], "mid_pre": kw1["mid_pre"],
        "mid_post": kw1["mid_post"], "mid_comb": kw1["mid_comb"], "partial_attn": kw1["partial_attn"],
        "residual_out": kw1["residual_out"], "next_pre": kw1["next_pre"],
        "post": kw1["post"], "comb": kw1["comb"], "partial_moe": kw1["partial_moe"],
        "cos": kw1["cos"], "sin": kw1["sin"], "valid": kw1["valid"],
        "window_kv_b": _stack_k(kw1["window_kv"], 3), "window_valid_b": _stack_k(kw1["window_valid"], 3),
        "a_hc_b": _stack_k(kw1["a_hc"], 3), "a_base_b": _stack_k(kw1["a_base"], 3),
        "a_gain_b": _stack_k(kw1["a_gain"], 3), "a_norm_b": _stack_k(kw1["a_norm"], 3),
        "wqa_b": _stack_k(kw1["wqa"], 3), "sqa_b": _stack_k(kw1["sqa"], 3), "nq_b": _stack_k(kw1["nq"], 3),
        "wqb_b": _stack_k(kw1["wqb"], 3), "sqb_b": _stack_k(kw1["sqb"], 3),
        "wkv_b": _stack_k(kw1["wkv"], 3), "skv_b": _stack_k(kw1["skv"], 3), "nkv_b": _stack_k(kw1["nkv"], 3),
        "woa_b": _stack_k(kw1["woa"], 3), "soa_b": _stack_k(kw1["soa"], 3),
        "wob_b": _stack_k(kw1["wob"], 3), "sob_b": _stack_k(kw1["sob"], 3), "sink_b": _stack_k(kw1["sink"], 3),
        "m_hc_b": _stack_k(kw1["m_hc"], 3), "m_base_b": _stack_k(kw1["m_base"], 3),
        "m_gain_b": _stack_k(kw1["m_gain"], 3), "m_norm_b": _stack_k(kw1["m_norm"], 3),
        "router_shared_gate_up_b": _stack_k(kw1["router_shared_gate_up"], 3),
        "router_shared_scale_b": _stack_k(kw1["router_shared_scale"], 3),
        "bias_b": _stack_k(kw1["bias"], 3),
        "shared_down_b": _stack_k(kw1["shared_down"], 3), "shared_down_scale_b": _stack_k(kw1["shared_down_scale"], 3),
        "expert_gate_up_b": _cat_k(kw1["expert_gate_up"], 3),
        "expert_gate_up_scale_b": _cat_k(kw1["expert_gate_up_scale"], 3),
        "expert_down_b": _cat_k(kw1["expert_down"], 3),
        "expert_down_scale_b": _cat_k(kw1["expert_down_scale"], 3),
        "router_bf16_b": _stack_k(kw1["router_bf16"], 3),
        "head_norm": torch.ones((5120,), dtype=torch.bfloat16),
        "head_weight": hw, "head_scale": hs,
        "out_logits": torch.zeros((rows, 32320), dtype=torch.bfloat16),
        "rank": rank,
        **cfa.make_signal_descriptors(),
        "chip_id": rank,
    }


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _kv_cap_per_seq(context_len: int, ratio: int, max_bucket: int = 256) -> int:
    if ratio <= 0:
        return 256
    # Match dsv41_kv_pool_capacity (dsv41_plan.cpp): exact pow2 for >=64K prevents
    # 256K main_rows=8*524288+1 -> 4,194,305*512 > INT32_MAX signed index overflow.
    exact_pow2 = True
    if exact_pow2 and context_len >= 65536 and (context_len & (context_len - 1)) == 0:
        return max(8, context_len // ratio)
    return _next_pow2((context_len + max_bucket) // ratio)


def _make_attn_tp4_weights(layer: int, precision: str, dev: str = "cpu") -> dict:
    """Exact TP=4 Attention weights matching dsv41_engine.cpp for native / hybrid4 / mxfp4."""
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
    from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import (
        _make_attn_weights, _make_mxfp4, _make_mxfp8, _make_nvfp4,
    )

    desc = describe_layer(layer)
    w = _make_attn_weights(layer, dev, prefill_2d=False, precision=precision)
    if precision == "native":
        w["sink"] = torch.zeros(16, dtype=torch.float32, device=dev)
        w["woa"], w["soa"] = _make_mxfp8((2048, 4096), dev)
        if desc.mode == "swa":
            w["wqb"], w["sqb"] = _make_mxfp8((8192, 1280), dev)
            w["wob"], w["sob"] = _make_mxfp8((5120, 2048), dev)
        else:
            w["wqb"], w["sqb"] = _make_mxfp8((4, 8192, 320), dev)
            w["wob"], w["sob"] = _make_mxfp8((4, 5120, 512), dev)
    else:
        # Both hybrid4 and mxfp4 use MXFP4 for wqb/woa/wob with dense_non_swa_tile=1024:
        #   wqb TP4 [8192, 1280] -> SWA [8192, 640]; non-SWA k_tile(1280,1024)=640 -> [2, 8192, 320]
        #   woa TP4 [2048, 4096] -> [2048, 2048]
        #   wob TP4 [5120, 2048] -> SWA [5120, 1024]; non-SWA k_tile(2048,1024)=1024 -> [2, 5120, 512]
        mk4 = _make_nvfp4 if precision == "nvfp4" else _make_mxfp4
        sink_dt = torch.bfloat16 if precision == "mxfp4" else torch.float32
        w["sink"] = torch.zeros(16, dtype=sink_dt, device=dev)
        w["woa"], w["soa"] = mk4((2048, 2048), dev)
        if desc.mode == "swa":
            w["wqb"], w["sqb"] = mk4((8192, 640), dev)
            w["wob"], w["sob"] = mk4((5120, 1024), dev)
        else:
            w["wqb"], w["sqb"] = mk4((2, 8192, 320), dev)
            w["wob"], w["sob"] = mk4((2, 5120, 512), dev)
    return w


def _make_sb_kwargs(
    tmpl_name: str, rows: int, rank: int, max_slots: int,
    precision: str = "native", context_len: int = 4096, moe_tp: int = 1,
    use_kv_descriptors: bool = False,
) -> dict:
    from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_moe_weights

    spec = SB_TEMPLATES[tmpl_name]
    k = len(spec["modes"])
    layer0 = spec["layer0"]
    carry = spec["carry"]
    tap = spec["tap"]

    # Build base 1-layer kwargs via cfa and override weights/KV capacities for precision & context_len
    ak = cfa.make_attn_call_kwargs(rows, layer=layer0, carry=carry, rank=rank, with_signals=True)
    mk = cfa.make_moe_call_kwargs(rows, rank=rank, with_signals=True)
    if precision != "native":
        aw = _make_attn_tp4_weights(layer0, precision, "cpu")
        ak.update(aw)
    if precision != "native" or moe_tp != 1:
        mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision=precision, moe_tp=moe_tp)
        mk.update(mw)
        if precision == "mxfp4":
            mk["router_bf16"] = None

    ratio = ak["ratio"]
    cap_per_seq = _kv_cap_per_seq(context_len, ratio) if context_len != 4096 else ak["cap_per_seq"]
    swa_cap = max_slots * 256 + 1
    main_cap = max_slots * cap_per_seq + 1
    mode0 = ak["mode"]

    swa_1 = torch.zeros((swa_cap, 512), dtype=torch.float8_e4m3fn)
    swa_s_1 = torch.full((swa_cap, 16), 120, dtype=torch.uint8)
    main_t = torch.zeros((main_cap, 256), dtype=torch.uint8) if mode0 != "swa" else None
    main_s = torch.full((main_cap, 32), 120, dtype=torch.uint8).view(torch.float8_e4m3fn) if mode0 != "swa" else None
    idx_t = torch.zeros((main_cap, 64), dtype=torch.uint8) if mode0 != "swa" else None
    idx_s = torch.full((main_cap, 4), 120, dtype=torch.uint8) if mode0 != "swa" else None

    a_hc_scale_b = _stack_k(ak["hc_scale"], k) if ak.get("hc_scale") is not None else None
    m_hc_scale_b = _stack_k(mk["hc_scale"], k) if mk.get("hc_scale") is not None else None
    router_bf16_b = _stack_k(mk["router_bf16"], k) if mk.get("router_bf16") is not None else None

    kw = {
        "residual": ak["residual"], "incoming_pre": ak["incoming_pre"],
        "prev_branch": ak["prev_branch"], "prev_post": ak["prev_post"], "prev_comb": ak["prev_comb"],
        "mid_residual": torch.empty_like(ak["residual"]),
        "mid_pre": torch.empty_like(ak["incoming_pre"]),
        "mid_post": torch.empty_like(ak["prev_post"]),
        "mid_comb": torch.empty_like(ak["prev_comb"]),
        "partial_attn": ak["partial"],
        "residual_out": mk["residual_out"], "next_pre": mk["next_pre"],
        "post": mk["post"], "comb": mk["comb"], "partial_moe": mk["partial"],
        "positions": ak["positions"], "cos": ak["cos"], "sin": ak["sin"],
        "swa_base": ak["swa_base"], "swa_write_dest": ak["swa_write_dest"],
        "main_base": ak["main_base"], "pair_a_idx": ak["pair_a_idx"],
        "pair_b_idx": ak["pair_b_idx"], "main_write_dest": ak["main_write_dest"],
        "ccos": ak["ccos"], "csin": ak["csin"],
        "a_hc_b": _stack_k(ak["hc"], k), "a_hc_scale_b": a_hc_scale_b,
        "a_base_b": _stack_k(ak["base"], k),
        "a_gain_b": _stack_k(ak["gain"], k), "a_norm_b": _stack_k(ak["norm"], k),
        "wqa_b": _stack_k(ak["wqa"], k), "sqa_b": _stack_k(ak["sqa"], k), "nq_b": _stack_k(ak["nq"], k),
        "wqb_b": _stack_k(ak["wqb"], k), "sqb_b": _stack_k(ak["sqb"], k),
        "wkv_b": _stack_k(ak["wkv"], k), "skv_b": _stack_k(ak["skv"], k), "nkv_b": _stack_k(ak["nkv"], k),
        "woa_b": _stack_k(ak["woa"], k), "soa_b": _stack_k(ak["soa"], k),
        "wob_b": _stack_k(ak["wob"], k), "sob_b": _stack_k(ak["sob"], k),
        "sink_b": _stack_k(ak["sink"], k),
        "wc": ak.get("wc"), "sc": ak.get("sc"), "wg": ak.get("wg"), "sg": ak.get("sg"),
        "nc": ak.get("nc"), "wk": ak.get("wk"), "sk": ak.get("sk"), "nk": ak.get("nk"),
        "wi": ak.get("wi"), "si": ak.get("si"), "wh": ak.get("wh"), "sh": ak.get("sh"),
        "swa_b": _stack_k(swa_1, k), "swa_scale_b": _stack_k(swa_s_1, k),
        "main": main_t, "main_scale": main_s, "index": idx_t, "index_scale": idx_s,
        "selected": ak["selected"], "blocks": ak["blocks"],
        "ratio": ratio, "cap_per_seq": cap_per_seq, "valid_lengths": ak["valid_lengths"],
        "valid": mk["valid"],
        "m_hc_b": _stack_k(mk["hc"], k), "m_hc_scale_b": m_hc_scale_b,
        "m_base_b": _stack_k(mk["base"], k),
        "m_gain_b": _stack_k(mk["gain"], k), "m_norm_b": _stack_k(mk["norm"], k),
        "router_shared_gate_up_b": _stack_k(mk["router_shared_gate_up"], k),
        "router_shared_scale_b": _stack_k(mk["router_shared_scale"], k),
        "bias_b": _stack_k(mk["bias"], k),
        "shared_down_b": _stack_k(mk["shared_down"], k),
        "shared_down_scale_b": _stack_k(mk["shared_down_scale"], k),
        "expert_gate_up_b0": _cat_k(mk["expert_gate_up"], 2 if k == 4 else k),
        "expert_gate_up_b1": _cat_k(mk["expert_gate_up"], 2) if k == 4 else None,
        "expert_gate_up_scale_b": _cat_k(mk["expert_gate_up_scale"], k),
        "expert_down_b": _cat_k(mk["expert_down"], k),
        "expert_down_scale_b": _cat_k(mk["expert_down_scale"], k),
        "rank": rank, "router_bf16_b": router_bf16_b,
        **cfa.make_signal_descriptors(),
        "chip_id": rank,
    }
    if carry:
        kw["carry_pool"] = torch.zeros((max_slots, 2, 512), dtype=torch.float32)
        kw["verify_carry"] = torch.empty((rows, 2, 512), dtype=torch.float32)
    if tap:
        kw["tap0"] = torch.empty_like(ak["residual"])
        kw["tap1"] = torch.empty_like(ak["residual"])
        kw["tap2"] = torch.empty_like(ak["residual"])
    if use_kv_descriptors:
        kw["swa_b"] = None
        kw["swa_scale_b"] = None
        for i in range(k):
            kw[f"swa_{i}"] = torch.zeros((1, 512), dtype=torch.float8_e4m3fn)
            kw[f"swa_scale_{i}"] = torch.full((1, 16), 120, dtype=torch.uint8)
            kw[f"swa_start_{i}"] = torch.zeros((2,), dtype=torch.uint32)
            kw[f"swa_scale_start_{i}"] = torch.zeros((2,), dtype=torch.uint32)
        if mode0 != "swa":
            kw["main"] = torch.zeros((1, 256), dtype=torch.uint8)
            kw["main_scale"] = torch.full((1, 32), 120, dtype=torch.uint8).view(torch.float8_e4m3fn)
            kw["main_start_addr"] = torch.zeros((2,), dtype=torch.uint32)
            kw["main_scale_start_addr"] = torch.zeros((2,), dtype=torch.uint32)
            if kw.get("index") is not None:
                kw["index"] = torch.zeros((1, 64), dtype=torch.uint8)
                kw["index_scale"] = torch.full((1, 4), 120, dtype=torch.uint8)
                kw["index_start_addr"] = torch.zeros((2,), dtype=torch.uint32)
                kw["index_scale_start_addr"] = torch.zeros((2,), dtype=torch.uint32)
    return kw


def compile_one(task: dict) -> dict:
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()

    t0 = time.perf_counter()
    kind = task["kind"]
    rows = task["rows"]
    rank = task["rank"]
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl_path = out_dir / task["filename"]
    pt_path = out_dir / f"{task['filename']}.patch_table.txt"
    if tmpl_path.exists() and tmpl_path.stat().st_size > 1000 and pt_path.exists() and pt_path.stat().st_size > 100:
        nbytes = tmpl_path.stat().st_size
        sites = sum(1 for l in pt_path.read_text().splitlines() if l.strip() and not l.startswith("#"))
        entry = {
            "filename": task["filename"], "patch_table": pt_path.name,
            "bytes": nbytes, "sha256": _sha256(tmpl_path),
            "neulink_fused": True, "neulink_parity": "both", "neulink_sym_slot": "both",
            "patch_sites": sites,
        }
        return {"logical_key": task["logical_key"], "filename": task["filename"], "entry": entry, "elapsed_s": 0.0, "bytes": nbytes, "sites": sites, "peak_gprs": None}

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix="p4_sg_") as td:
        ax.init(chip_num=4, rank_id=rank)
        if kind == "mtp_3l_super":
            batched = (rows > 5)
            kernel = make_mtp_3l_super(ax.RunMode.BRUN, Path(td) / "dump", batched=batched)
            kw = _make_mtp_super_kwargs(rows, rank, batched=batched)
        elif kind == "superblock":
            tmpl_name = task["template"]
            spec = SB_TEMPLATES[tmpl_name]
            kernel = make_backbone_superblock(
                ax.RunMode.BRUN, Path(td) / "dump",
                spec["modes"], with_carry=spec["carry"], with_tap=spec["tap"],
            )
            kw = _make_sb_kwargs(tmpl_name, rows, rank, max_slots=task.get("max_slots", 8), precision=task.get("precision", "native"), context_len=task.get("context_len", 4096), moe_tp=task.get("moe_tp", 1), use_kv_descriptors=bool(task.get("use_kv_descriptors", False)))
        else:
            raise ValueError(f"Unknown kind: {kind}")

        kernel[4, 4]
        asm_orig, backend = kernel._compile_neulink_brun((), kw)
        metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), tmpl_path, pt_path)

    el = round(time.perf_counter() - t0, 1)
    nbytes = tmpl_path.stat().st_size
    entry = {
        "filename": task["filename"],
        "patch_table": pt_path.name,
        "bytes": nbytes,
        "sha256": _sha256(tmpl_path),
        "neulink_fused": True,
        "neulink_parity": "both",
        "neulink_sym_slot": "both",
        "patch_sites": sites,
        "peak_gprs": metrics.get("peak_gprs_used"),
    }
    return {
        "logical_key": task["logical_key"],
        "filename": task["filename"],
        "entry": entry,
        "elapsed_s": el,
        "bytes": nbytes,
        "sites": sites,
        "peak_gprs": metrics.get("peak_gprs_used"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", choices=["gate0", "smoke1", "stage1", "stage2_t4", "stage2_w10", "stage2_t1_t6", "stage2_all", "all"], required=True)
    ap.add_argument("--precision", choices=["native", "hybrid4", "mxfp4", "nvfp4"], default="native")
    ap.add_argument("--context-len", type=int, default=4096)
    ap.add_argument("--max-slots", type=int, default=8)
    ap.add_argument("--moe-tp", type=int, choices=[1, 2, 4], default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--use-kv-descriptors", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []

    def add_mtp(rows_list):
        for rows in rows_list:
            for r in range(4):
                tasks.append({
                    "kind": "mtp_3l_super", "rows": rows, "rank": r,
                    "filename": f"mtp_3l_super_t{rows}_r{r}.axmodel",
                    "logical_key": f"k=mtp_3l_super_r{r}|prec=native|T={rows}",
                    "out_dir": str(out_dir),
                })

    def add_sb(templates, rows_list, ranks=(0, 1, 2, 3)):
        for rows in rows_list:
            for tname in templates:
                if tname == "sb_carry_full_r2" and rows == 1:
                    continue
                for r in ranks:
                    tasks.append({
                        "kind": "superblock", "template": tname, "rows": rows, "rank": r,
                        "max_slots": args.max_slots, "precision": args.precision, "context_len": args.context_len, "moe_tp": args.moe_tp, "use_kv_descriptors": args.use_kv_descriptors,
                        "filename": f"{tname}_{args.precision}_t{rows}_r{r}.axmodel" if args.precision != "native" else f"{tname}_t{rows}_r{r}.axmodel",
                        "logical_key": f"k={tname}_r{r}|prec={args.precision}|T={rows}|ctx={args.context_len}|slots={args.max_slots}",
                        "out_dir": str(out_dir),
                    })

    if args.stage == "smoke1":
        add_sb(["sb_full_r2"], [1], ranks=(0,))
    elif args.stage == "gate0":
        # All 12 Stage 1 MTP Super-Graph + 4 Stage 2 Gate-0 probes (k=2,3,4 + tap)
        add_mtp([5, 20, 40])
        add_sb(["sb_swa2", "sb_full_r2", "sb_pub_r3"], [1], ranks=(0,))
        add_sb(["sb_reidx_r3_tap"], [6], ranks=(0,))
    elif args.stage == "stage1":
        add_mtp([5, 20, 40])
    elif args.stage == "stage2_t4":
        add_sb(list(SB_TEMPLATES.keys()), [4])
    elif args.stage == "stage2_w10":
        add_sb(list(SB_TEMPLATES.keys()), [1, 4, 8])
    elif args.stage == "stage2_t1_t6":
        add_sb(list(SB_TEMPLATES.keys()), [1, 6])
    elif args.stage == "stage2_all":
        add_sb(list(SB_TEMPLATES.keys()), [1, 6, 8, 32])
    elif args.stage == "all":
        add_mtp([5, 20, 40])
        add_sb(list(SB_TEMPLATES.keys()), [1, 6, 8, 32])

    t0 = time.perf_counter()
    entries = {}
    ok = 0
    failed = []
    workers = min(args.workers, len(tasks))
    print(f"[p4-aot] Compiling {len(tasks)} Super-Graph models (stage={args.stage}, prec={args.precision}, ctx={args.context_len}, max_slots={args.max_slots}, workers={workers})...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(compile_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                res = fut.result()
                entries[res["logical_key"]] = res["entry"]
                ok += 1
                print(
                    f"[{ok}/{len(tasks)}] PASS {res['filename']} "
                    f"({res['elapsed_s']}s, {res['bytes']/1e6:.2f}MB, sites={res['sites']}, gprs={res['peak_gprs']}, wall={time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
            except Exception as e:
                failed.append((t["filename"], repr(e)))
                print(f"[FAIL] {t['filename']}: {e!r}", flush=True)

    ent_path = out_dir / f"p4_entries_{args.stage}.json"
    ent_path.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    print(f"[p4-aot] DONE: {ok}/{len(tasks)} PASS, {len(failed)} FAIL in {time.perf_counter()-t0:.1f}s -> {ent_path}", flush=True)
    if failed:
        for fn, err in failed:
            print(f"  FAILED: {fn}: {err}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
