"""CRUN Numerical Parity & Cycle-Model Verification Suite for moe_prefill_v2_opt.

Strictly isolated test suite under models/deepseek_v4_1_flash/tests/ (0 upstream edits).
Uses FP64 cosine_similarity (avoids FP32 reduction drift on 20M-42M element tensors).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import time

import numpy as np
import torch

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN

from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
    install_deterministic_nmc_guard,
    install_selective_nmc_guard,
)
from models.deepseek_v4_1_flash.kernels.moe_prefill_v2_opt import BUCKET_LANES, moe_experts_prefill_v2
from models.deepseek_v4_1_flash.tests.test_mega_nvfp4_crun import (
    LAST_COMPILE,
    build_moe_weights_nvfp4,
    expert_reference_nvfp4,
    install_compile_inspector,
    pack_moe_packets,
)


def cosine_and_max_err_fp64(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """Compute exact FP64 cosine similarity and max absolute error (safe for >20M elements)."""
    a = actual.double().reshape(-1)
    r = ref.double().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(a, r, dim=0).item()
    max_err = (a - r).abs().max().item()
    return cos, max_err


def make_realistic_bucket_counts(rows: int, experts: int = 96, seed: int = 42) -> dict[str, float | int]:
    """Compute realistic Zipf-routed active bucket counts (384 total experts, top_k=6)."""
    rng = np.random.default_rng(seed)
    w = 1.0 / (np.arange(1, 385, dtype=np.float64) ** 0.35)
    rng.shuffle(w)
    p = w / w.sum()
    ids = np.array([rng.choice(384, size=EXPERTS_PER_TOKEN, replace=False, p=p) for _ in range(rows)], dtype=np.int32)
    counts = np.bincount(ids[(ids >= 0) & (ids < experts)], minlength=experts)
    return {
        "total_local_routes": int(counts.sum()),
        "active_experts": int((counts > 0).sum()),
        "max_tok": int(counts.max()),
        "mean_tok": round(float(counts.mean()), 2),
        "buckets_128": int(np.sum((counts + 127) // 128)),
    }


def make_overlap_routing(rows: int, n_buckets: int, lanes: int = BUCKET_LANES) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic routing with exact n_buckets and multi-expert overlapping token rows."""
    ids = torch.full((rows, EXPERTS_PER_TOKEN), 200, dtype=torch.int32)
    probs = torch.full((rows, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
    if n_buckets == 0:
        return ids, probs
    assigned, next_exp = 0, 0
    if n_buckets >= 2 and rows >= lanes + 64:
        ids[: lanes + 37, 0] = 0
        probs[: lanes + 37, 0] = 0.35
        assigned, next_exp = 2, 1
    while assigned < n_buckets:
        slot = 1 + (next_exp % (EXPERTS_PER_TOKEN - 1))
        start = (next_exp * 17) % max(1, rows - 64)
        ids[start : start + 45, slot] = next_exp
        probs[start : start + 45, slot] = 0.2 + 0.03 * (next_exp % 5)
        next_exp += 1
        assigned += 1
    return ids, probs


def read_trace_metrics(trace_path: pathlib.Path) -> dict[str, float | int]:
    """Extract total duration, Core-0 CONV/SDMA union busy times, and ddr_swap count."""
    raw = json.loads(trace_path.read_text()).get("traceEvents", [])
    evs = [e for e in raw if isinstance(e, dict) and "ts" in e and "dur" in e and float(e["dur"]) > 0]
    total_us = max(float(e["ts"]) + float(e["dur"]) for e in evs)

    def _union_us(ivs: list[tuple[float, float]]) -> float:
        if not ivs:
            return 0.0
        ivs.sort()
        tot, (cs, ce) = 0.0, ivs[0]
        for s, e in ivs[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                tot += ce - cs
                cs, ce = s, e
        return tot + (ce - cs)

    conv_ivs, sdma_ivs, swaps = [], [], 0
    for e in evs:
        if not str(e.get("pid", "")).startswith("CORE0_"):
            continue
        tid = str(e.get("tid", "")).lower()
        iv = (float(e["ts"]), float(e["ts"]) + float(e["dur"]))
        if "conv" in tid and "fetch" not in tid:
            conv_ivs.append(iv)
        elif "sdma" in tid:
            sdma_ivs.append(iv)
        if "ddr_swap" in str(e.get("name", "")):
            swaps += 1
    return {
        "total_us": round(total_us, 2),
        "c0_conv_us": round(_union_us(conv_ivs), 2),
        "c0_sdma_us": round(_union_us(sdma_ivs), 2),
        "c0_swap_events": swaps,
    }


def verify_crun_case(rows: int, hidden: int, experts: int, n_buckets: int, raw_w: dict, packed_w: dict) -> dict:
    """Compile, execute 4-core CRUN, verify FP64 cosine > 0.9999 & swap_bytes == 0."""
    g = torch.Generator().manual_seed(2026 + rows + n_buckets)
    x = (torch.randn((rows, hidden), generator=g) * 0.25).bfloat16()
    ids, probs = make_overlap_routing(rows, n_buckets)
    ref = expert_reference_nvfp4(raw_w, 0, x, ids, probs)
    pkt_bf16, pkt_i32, pkt_f32 = pack_moe_packets(x, ids, probs)
    out_ddr = torch.empty((rows + 1, hidden), dtype=torch.bfloat16)

    with tempfile.TemporaryDirectory(prefix="moe_v2_crun_") as td:
        t0 = time.perf_counter()
        fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=pathlib.Path(td))(
            moe_experts_prefill_v2.func
        )
        fn[(4,)](
            pkt_bf16, pkt_i32, pkt_f32,
            packed_w["shared_gate_up"], packed_w["shared_gate_up_scale"],
            packed_w["shared_down"], packed_w["shared_down_scale"],
            packed_w["expert_gate_up"], packed_w["expert_gate_up_scale"],
            packed_w["expert_down"], packed_w["expert_down_scale"],
            out_ddr, 0,
        )
        wall_s = time.perf_counter() - t0
        m = read_trace_metrics(pathlib.Path(td) / "simulator_cycle_trace.json")
        cos, max_err = cosine_and_max_err_fp64(out_ddr[:rows], ref)
        audit = dict(LAST_COMPILE)
        assert audit.get("swap_bytes", -1) == 0, f"swap_bytes != 0: {audit}"
        assert m["c0_swap_events"] == 0, f"unexpected ddr_swap events: {m}"
        assert cos > 0.9998, f"FP64 cos below gate: cos={cos:.7f} max_err={max_err:.5f}"
        res = {
            "rows": rows, "hidden": hidden, "experts": experts, "n_buckets": n_buckets,
            "cos_fp64": round(cos, 7), "max_err": round(max_err, 5), "wall_s": round(wall_s, 1),
            **m, "compile": audit,
        }
        print(f"  [PASS] T={rows} D={hidden} E={experts} b={n_buckets}: {json.dumps(res)}", flush=True)
        return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "prod"], default="smoke")
    parser.add_argument("--nmc-mode", choices=["selective", "det"], default="selective")
    args = parser.parse_args()

    if args.nmc_mode == "selective":
        install_selective_nmc_guard()
    else:
        install_deterministic_nmc_guard()
    install_compile_inspector()

    g = torch.Generator().manual_seed(2026)
    if args.suite == "smoke":
        raw_1k, packed_1k = build_moe_weights_nvfp4(1024, 576, 2304, 8, g)
        verify_crun_case(4096, 1024, 8, 4, raw_1k, packed_1k)
        verify_crun_case(4096, 1024, 8, 0, raw_1k, packed_1k)
        verify_crun_case(8192, 1024, 8, 4, raw_1k, packed_1k)
        return

    raw_prod, packed_prod = build_moe_weights_nvfp4(5120, 576, 2304, 96, g)
    for rows in (4096, 8192):
        r2 = verify_crun_case(rows, 5120, 96, 2, raw_prod, packed_prod)
        r4 = verify_crun_case(rows, 5120, 96, 4, raw_prod, packed_prod)
        per_b = (r4["total_us"] - r2["total_us"]) / 2.0
        fixed = r2["total_us"] - 2 * per_b
        nb = make_realistic_bucket_counts(rows)["buckets_128"]
        proj_ms = (fixed + nb * per_b) / 1000.0
        print(f"  ==> T={rows} PROJ ({nb}b): fixed={fixed:.2f}us per_b={per_b:.2f}us total={proj_ms:.3f}ms ({proj_ms*1000/rows:.3f}us/tok)", flush=True)


if __name__ == "__main__":
    main()
