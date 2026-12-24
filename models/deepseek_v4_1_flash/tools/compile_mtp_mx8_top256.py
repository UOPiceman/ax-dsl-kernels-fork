#!/usr/bin/env python3
"""Wave-9 D2b: Compile B=4 (T=20) & B=8 (T=40) 3L MTP Super-Graph (NVFP4 Attn/MoE + MXFP8 Head + Top-256)."""
import argparse, hashlib, json, os, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import torch
import axnn.dsl as ax
from models.deepseek_v4_1_flash.kernels.supergraph_opt import (
    install_supergraph_neulink_hook, make_mtp_3l_super,
)
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa
from models.deepseek_v4_1_flash.tools import compile_p2_layer_fused_aot as cp2
from models.deepseek_v4_1_flash.tools.compile_p4_supergraph_aot import _make_attn_tp4_weights
from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import _make_moe_weights

OUT_DIR = Path(os.environ.get("W9_MTP_OUT", "./output/mtp_mx8_top256"))
V_SHARD = 32320

def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def _stack_k(t: torch.Tensor, k: int) -> torch.Tensor:
    u = t.view(torch.uint8)
    return torch.stack([u.clone() for _ in range(k)], dim=0).contiguous().view(t.dtype)

def _cat_k(t: torch.Tensor, k: int) -> torch.Tensor:
    u = t.view(torch.uint8)
    return torch.cat([u.clone() for _ in range(k)], dim=0).contiguous().view(t.dtype)

def compile_one(rows: int, rank: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    batched = rows > 5
    B = rows // 5
    fname = f"mtp_3l_super_mx8_top256_t{rows}_r{rank}.axmodel"
    dst = OUT_DIR / fname
    pt_dst = OUT_DIR / f"{fname}.patch_table.txt"
    key = f"k=mtp_3l_super_r{rank}|prec=native|T={rows}"
    t0 = time.perf_counter()
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_supergraph_neulink_hook()
    aw = _make_attn_tp4_weights(0, "nvfp4", "cpu")
    mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision="nvfp4", moe_tp=4)
    hw, hs = cfa._make_mxfp8((V_SHARD, 5120))
    hidden = 5120
    kw = {
        "residual": torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_branch": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "mid_residual": torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        "mid_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "mid_post": torch.zeros((rows, 4), dtype=torch.float32),
        "mid_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "partial_attn": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "residual_out": torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        "next_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "post": torch.zeros((rows, 4), dtype=torch.float32),
        "comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "partial_moe": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "cos": torch.ones((rows, 32), dtype=torch.float32),
        "sin": torch.zeros((rows, 32), dtype=torch.float32),
        "valid": torch.ones((rows,), dtype=torch.uint8),
        "window_kv_b": torch.zeros((3, B, 128, 512), dtype=torch.bfloat16) if batched else torch.zeros((3, 128, 512), dtype=torch.bfloat16),
        "window_valid_b": torch.ones((3, B, 128), dtype=torch.uint8) if batched else torch.ones((3, 128), dtype=torch.uint8),
        "a_hc_b": _stack_k(aw["hc"], 3), "a_hc_scale_b": None,
        "a_base_b": _stack_k(aw["base"], 3), "a_gain_b": _stack_k(aw["gain"], 3), "a_norm_b": _stack_k(aw["norm"], 3),
        "wqa_b": _stack_k(aw["wqa"], 3), "sqa_b": _stack_k(aw["sqa"], 3), "nq_b": _stack_k(aw["nq"], 3),
        "wqb_b": _stack_k(aw["wqb"], 3), "sqb_b": _stack_k(aw["sqb"], 3),
        "wkv_b": _stack_k(aw["wkv"], 3), "skv_b": _stack_k(aw["skv"], 3), "nkv_b": _stack_k(aw["nkv"], 3),
        "woa_b": _stack_k(aw["woa"], 3), "soa_b": _stack_k(aw["soa"], 3),
        "wob_b": _stack_k(aw["wob"], 3), "sob_b": _stack_k(aw["sob"], 3),
        "sink_b": _stack_k(aw["sink"], 3),
        "m_hc_b": _stack_k(mw["hc"], 3), "m_base_b": _stack_k(mw["base"], 3),
        "m_gain_b": _stack_k(mw["gain"], 3), "m_norm_b": _stack_k(mw["norm"], 3),
        "router_shared_gate_up_b": _stack_k(mw["router_shared_gate_up"], 3),
        "router_shared_scale_b": _stack_k(mw["router_shared_scale"], 3),
        "bias_b": _stack_k(mw["bias"][:128].contiguous(), 3),
        "shared_down_b": _stack_k(mw["shared_down"], 3),
        "shared_down_scale_b": _stack_k(mw["shared_down_scale"], 3),
        "expert_gate_up_b": _cat_k(mw["expert_gate_up"][:128].contiguous(), 3),
        "expert_gate_up_scale_b": _cat_k(mw["expert_gate_up_scale"][:128].contiguous(), 3),
        "expert_down_b": _cat_k(mw["expert_down"][:128].contiguous(), 3),
        "expert_down_scale_b": _cat_k(mw["expert_down_scale"][:128].contiguous(), 3),
        "router_bf16_b": _stack_k(torch.zeros((128, hidden), dtype=torch.bfloat16), 3),
        "head_norm": torch.ones((hidden,), dtype=torch.bfloat16),
        "head_weight": hw, "head_scale": hs,
        "rank": rank, "chip_id": rank, "vocab_offset": rank * V_SHARD,
        "out_top256_val": torch.empty((rows, 256), dtype=torch.bfloat16),
        "out_top256_idx": torch.empty((rows, 256), dtype=torch.int32),
        **cfa.make_signal_descriptors(),
    }
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"), prefix=f"w9_mtp_mx8_{rows}_r{rank}_") as td:
        ax.init(chip_num=4, chip_id=rank)
        fn = make_mtp_3l_super(ax.RunMode.BRUN, Path(td) / "dump", batched=batched, head_top256=True)
        fn[4, 4]
        asm_orig, backend = fn._compile_neulink_brun((), kw)
        metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
        sites = cp2._extract_patch_table(asm_orig, backend, rank, Path(td), dst, pt_dst)
    dt = round(time.perf_counter() - t0, 1)
    return key, {
        "filename": fname, "patch_table": pt_dst.name, "bytes": dst.stat().st_size,
        "sha256": _sha256(dst), "sec": dt, "neulink_fused": True,
        "neulink_parity": "both", "neulink_sym_slot": "both",
        "patch_sites": sites, "peak_gprs": metrics.get("peak_gprs_used"),
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--rows", type=int, nargs="+", default=[5, 20, 40])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT_DIR = Path(args.out_dir)
    entries = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(compile_one, T, r) for T in args.rows for r in range(4)]
        for f in as_completed(futs):
            k, v = f.result()
            entries[k] = v
            fn, mb, sec, sites, gprs = v["filename"], v["bytes"]/1e6, v["sec"], v["patch_sites"], v.get("peak_gprs")
            print(f"[PASS D2b MTP-MX8-TOP256] {k} -> {fn} ({mb:.2f}MB, {sec}s, sites={sites}, gprs={gprs})", flush=True)
    out_j = OUT_DIR / "w9_d2b_mtp_mx8_top256.json"
    out_j.write_text(json.dumps({"entries": entries}, indent=2) + "\n")
    print("ALL_D2B_MTP_DONE", flush=True)
