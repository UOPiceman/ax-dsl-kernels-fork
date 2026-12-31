#!/usr/bin/env python3
"""Native NVFP4 Mega-Kernel AOT Compiler + Real C++ SET_IMM/SIG_IMM Parity Gate.

Compiles production AX8860 NeuLink Mega-Kernel template catalogs (`v4_116`, `v8_b16_140`,
`all_256`) from isolated `models/deepseek_v4_1_flash/kernels/mega_nvfp4/` with zero upstream
modifications to `ax-kernels`.

Dataflow per template:
  Dual-sentinel compile (sig_base=0x5A10 vs 0x1010, install_deterministic_nmc_guard)
    -> Audit invariants (swap_bytes==0, nmc==False, addr_mode==0, branch_ops==0, U32[2] desc)
    -> Bind identical unique 64-bit sentinel addresses -> serialize & wrap both .axmodel blobs
    -> Extract SET_IMM sites (8B instruction match) + SIG_IMM sites (2B LE +0x4A00 byte diff)
    -> Cross-check SIG_IMM sites against NeuLink SYNC mcode & optional real C++ SHA-256 parity
    -> Emit <rel>.axmodel + <rel>.axmodel.patch_table.txt + flat manifest.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp

SIG_SENTINEL_HI = 0x5A10
SIG_SENTINEL_LO = 0x1010
SIG_SENTINEL_DIFF = SIG_SENTINEL_HI - SIG_SENTINEL_LO  # 0x4A00

HIDDEN_DIM = 5120
HEAD_DIM = 512
Q_DIM = 1280
NUM_HEADS = 64
IDX_HEADS = 32
IDX_DIM = 128
LOCAL_EXPERTS = 96
SHARED_INNER = 576
ROUTED_INNER = 2304
TOP_K = 512
BLOCK_CAP = 2048
PREFILL_ATTN_LOCAL_ROWS = 256
PREFILL_ATTN_TOTAL_ROWS = 1024
PREFILL_MOE_LOCAL_ROWS = 512
PREFILL_MOE_TOTAL_ROWS = 2048

# Exact 18 NeuLink hardware signal slot indices matching axcl_runtime.cpp:kNeulinkSigNames
NEULINK_SIG_SLOTS: dict[str, int] = {
    "even_s1_b": 0,
    "even_s1_a": 1,
    "even_s2_b": 2,
    "even_s2_a": 3,
    "odd_s1_b": 4,
    "odd_s1_a": 5,
    "odd_s2_b": 6,
    "odd_s2_a": 7,
    "v2_cw_0": 8,
    "v2_ccw_0": 9,
    "v2_cw_1": 10,
    "v2_ccw_1": 11,
    "v2_cw_2": 12,
    "v2_ccw_2": 13,
    "pf_ag1_r1_cw": 14,
    "pf_ag1_r1_ccw": 15,
    "pf_ag1_r2_cw": 16,
    "pf_ag1_r2_ccw": 17,
}

ALLOWED_MEGA_BUF_RESOURCES: frozenset[str] = frozenset({
    "attn_u8",
    "attn_bf16",
    "attn_fp32",
    "attn_i32",
    "moe_x",
    "moe_i32",
    "sync_buf",
    "attn_partial",
    "moe_partial",
})

ALLOWED_MEGA_SIG_RESOURCES: frozenset[str] = frozenset({
    "v2_cw_0",
    "v2_ccw_0",
    "v2_cw_1",
    "v2_ccw_1",
    "v2_cw_2",
    "v2_ccw_2",
    "pf_ag1_r1_cw",
    "pf_ag1_r1_ccw",
    "pf_ag1_r2_cw",
    "pf_ag1_r2_ccw",
})

ALLOWED_MEGA_RESOURCES: frozenset[str] = ALLOWED_MEGA_BUF_RESOURCES | ALLOWED_MEGA_SIG_RESOURCES

VERIFY_ARCHS = (
    ("swa_l0",   0,  "swa_moe_mega_verify_l0",       "swa"),
    ("swa",      1,  "swa_moe_mega_verify",          "swa"),
    ("full",     2,  "csa_full_moe_fused_verify",    "full"),
    ("reuse_r2", 3,  "csa_reuse_r2_moe_mega_verify", "reuse"),
    ("publish",  20, "csa_publish_moe_mega_verify",  "publish"),
    ("reindex",  24, "csa_reindex_moe_mega_verify",  "reindex"),
    ("reuse_r1", 39, "csa_reuse_r1_moe_mega_verify", "reuse"),
)

PREFILL_ATTN_ARCHS = (
    ("swa_l0",   0,  "swa_attn_mega_prefill_l0",       "swa"),
    ("swa",      1,  "swa_attn_mega_prefill",          "swa"),
    ("full",     2,  "csa_full_attn_mega_prefill",     "full"),
    ("reuse_r2", 3,  "csa_reuse_r2_attn_mega_prefill", "reuse"),
    ("publish",  20, "csa_publish_attn_mega_prefill",  "publish"),
    ("reindex",  24, "csa_reindex_attn_mega_prefill",  "reindex"),
    ("reuse_r1", 39, "csa_reuse_r1_attn_mega_prefill", "reuse"),
)

# Priority weight (higher = compile earlier for longest-job-first scheduling)
ARCH_PRIORITY = {
    ("prefill_attn", "publish"): 100,
    ("prefill_attn", "full"): 95,
    ("prefill_attn", "reindex"): 90,
    ("prefill_attn", "reuse_r1"): 85,
    ("prefill_attn", "reuse_r2"): 85,
    ("prefill_attn", "swa"): 80,
    ("prefill_attn", "swa_l0"): 80,
    ("verify", "publish"): 60,
    ("verify", "full"): 55,
    ("verify", "reindex"): 50,
    ("verify", "reuse_r1"): 45,
    ("verify", "reuse_r2"): 45,
    ("verify", "swa"): 40,
    ("verify", "swa_l0"): 40,
    ("prefill_moe", "moe"): 20,
}


@dataclass(frozen=True)
class TemplateSpec:
    kind: str         # "verify", "prefill_attn", "prefill_moe"
    arch: str         # "swa_l0", "swa", "full", "reuse_r2", "publish", "reindex", "reuse_r1", "moe"
    layer: int        # representative layer id
    batch: int        # 2/4/8 for verify, 1 for prefill
    total_rows: int   # 8/16/32 for verify, 1024 for prefill_attn, 2048 for prefill_moe
    rank: int         # 0..3
    manifest_key: str
    rel_filename: str
    slot_cap: int     # compiled slots capacity (0 for swa/moe)
    allowed_deltas: tuple[int, ...]



LAST_COMPILE: dict = {}


def _record_neulink_audit(nl) -> None:
    if nl is None:
        return
    ad = getattr(nl, "address_directory", None)
    LAST_COMPILE["addr_mode"] = getattr(ad, "addr_mode", None)
    from axnn.dsl.device_npu.neulink import InstructionType

    branch_ops = {InstructionType.JUMP.value, InstructionType.BRANCHZ.value}
    infos = (getattr(nl, "neulink_info", None) or {}).values()
    LAST_COMPILE["neulink_branch_ops"] = sum(
        1
        for cinfo in infos
        for inst in getattr(cinfo, "instructions", ())
        if getattr(inst, "opcode", None) in branch_ops
    )


def install_compile_inspector() -> None:
    """Record swap_bytes, has_parallel_fp_nmc, unchunked_ns, and NeuLink audit on every compile."""
    if getattr(AX8860Backend.assemble_model, "_dsv41_inspector", False):
        return
    orig = AX8860Backend.assemble_model

    def _wrapped(self, model, *args, **kwargs):
        # 4-chip cmodel simulator shares TOTAL_CHANNEL=32 LZ4 slots across all chips; disable LZ4
        # mcode compression during 4-chip CRUN simulation (zero effect on numerical/OCM/NeuLink gates).
        opt = kwargs.get("opt") if "opt" in kwargs else (args[0] if args else None)
        if opt is not None and getattr(model, "distributed_info", None) is not None:
            opt.compress_mcode = False
        asm = orig(self, model, *args, **kwargs)
        LAST_COMPILE.clear()
        io_specs = getattr(model, "io_specs", None) or {}
        ddr_swap = io_specs.get("ddr_swap")
        LAST_COMPILE["swap_bytes"] = 0 if ddr_swap is None else int(ddr_swap.size)
        LAST_COMPILE["has_parallel_fp_nmc"] = (getattr(asm, "debug_field", None) or {}).get(
            "has_parallel_fp_nmc"
        )
        LAST_COMPILE["unchunked_ns"] = getattr(asm, "unchunked_timestamp", None)
        _record_neulink_audit(getattr(asm, "neulink_assembled_model", None))
        return asm

    _wrapped._dsv41_inspector = True
    AX8860Backend.assemble_model = _wrapped

def _append_verify_specs(
    specs: list[TemplateSpec],
    *,
    batch: int,
    req_rows: int,
    slot_cap_r2: int,
    slot_cap_r1: int,
    rel_fmt: str,
) -> None:
    """Append 7 Verify archetypes x 4 ranks (=28 templates) for one (batch, req_rows) bucket."""
    total_rows = batch * req_rows
    for arch, layer, stem, mode in VERIFY_ARCHS:
        if mode == "swa":
            sc = 0
        elif arch in ("full", "reuse_r2"):
            sc = slot_cap_r2
        else:
            sc = slot_cap_r1
        for rank in range(4):
            specs.append(TemplateSpec(
                kind="verify",
                arch=arch,
                layer=layer,
                batch=batch,
                total_rows=total_rows,
                rank=rank,
                manifest_key=f"k={stem}_r{rank}|B={batch}|T={total_rows}",
                rel_filename=rel_fmt.format(arch=arch, batch=batch, total_rows=total_rows, rank=rank),
                slot_cap=sc,
                allowed_deltas=(0, 1, 2, 3),
            ))


def build_v8_b16_catalog() -> list[TemplateSpec]:
    """Build 140-template V8+B16 Verify catalog (B=16 V4 + B=2/4/8/16 V8, 128K/user)."""
    specs: list[TemplateSpec] = []
    _append_verify_specs(
        specs,
        batch=16,
        req_rows=4,
        slot_cap_r2=65536,
        slot_cap_r1=131072,
        rel_fmt="verify/{arch}_b{batch}_t{total_rows}_r{rank}.axmodel",
    )
    for batch in (2, 4, 8, 16):
        _append_verify_specs(
            specs,
            batch=batch,
            req_rows=8,
            slot_cap_r2=65536,
            slot_cap_r1=131072,
            rel_fmt="verify_v8/{arch}_b{batch}_t{total_rows}_r{rank}.axmodel",
        )
    assert len(specs) == 140, f"Expected 140 V8+B16 templates, got {len(specs)}"
    return specs


def build_template_catalog(catalog: str = "v4_116") -> list[TemplateSpec]:
    """Build AOT template catalog: v4_116 (116), b2_smoke (28), v8_b16_140 (140), or all_256 (256)."""
    if catalog == "v8_b16_140":
        return build_v8_b16_catalog()

    specs: list[TemplateSpec] = []

    # 1. Legacy V4 Verify: B=2/4/8 x 7 archetypes x 4 ranks = 84 templates (100% backwards-compatible keys/paths)
    for batch in (2, 4, 8):
        _append_verify_specs(
            specs,
            batch=batch,
            req_rows=4,
            slot_cap_r2=131072 // batch,
            slot_cap_r1=262144 // batch,
            rel_fmt="verify/{arch}_b{batch}_r{rank}.axmodel",
        )

    if catalog == "b2_smoke":
        b2 = [s for s in specs if s.kind == "verify" and s.batch == 2 and s.total_rows == 8]
        assert len(b2) == 28, f"Expected 28 b2_smoke templates, got {len(b2)}"
        return b2

    # 2. Prefill Attn: 7 archetypes x 4 ranks = 28 templates (T=1024, m=256)
    for arch, layer, stem, mode in PREFILL_ATTN_ARCHS:
        sc = 0 if mode == "swa" else 131072
        for rank in range(4):
            specs.append(TemplateSpec(
                kind="prefill_attn",
                arch=arch,
                layer=layer,
                batch=1,
                total_rows=PREFILL_ATTN_TOTAL_ROWS,
                rank=rank,
                manifest_key=f"k={stem}_r{rank}|T={PREFILL_ATTN_TOTAL_ROWS}",
                rel_filename=f"prefill/{arch}_t1024_r{rank}.axmodel",
                slot_cap=sc,
                allowed_deltas=(0,),
            ))

    # 3. Prefill MoE: 4 ranks = 4 templates (T=2048, local=512)
    for rank in range(4):
        specs.append(TemplateSpec(
            kind="prefill_moe",
            arch="moe",
            layer=0,
            batch=1,
            total_rows=PREFILL_MOE_TOTAL_ROWS,
            rank=rank,
            manifest_key=f"k=moe_mega_prefill_r{rank}|T={PREFILL_MOE_TOTAL_ROWS}",
            rel_filename=f"prefill/moe_t2048_r{rank}.axmodel",
            slot_cap=0,
            allowed_deltas=(0, 1),
        ))

    assert len(specs) == 116, f"Expected 116 v4_116 templates, got {len(specs)}"
    if catalog == "v4_116":
        return specs
    if catalog == "all_256":
        specs.extend(build_v8_b16_catalog())
        assert len(specs) == 256, f"Expected 256 all_256 templates, got {len(specs)}"
        assert len({s.manifest_key for s in specs}) == 256
        assert len({s.rel_filename for s in specs}) == 256
        return specs
    raise ValueError(f"Unknown catalog: {catalog!r}")


def _install_deterministic_wrap_version() -> None:
    """Pin Pulsar2 version/commit in memory so wrap() needs no .git and stays bit-deterministic."""
    import axnn.frontend.graph_ir as graph_ir_mod
    import axnn.yamain.command.version as ver_mod

    ver_mod.version = lambda: "9.0"
    ver_mod.commit = lambda: "7d28ac10"
    graph_ir_mod.version = lambda: "9.0"
    graph_ir_mod.commit = lambda: "7d28ac10"


def _make_empty_nvfp4(shape_w: tuple[int, ...], shape_s: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(shape_w, dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        torch.empty(shape_s, dtype=torch.float8_e4m3fn),
    )


def _make_empty_nvfp4_2d(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _make_empty_nvfp4((rows, cols // 2), (rows, cols // 16))


def _make_empty_attn_weights(mode: str, *, verify: bool) -> dict[str, torch.Tensor]:
    """Exact production NVFP4-G16 attention weights matching dsv41_weights.cpp."""
    w: dict[str, torch.Tensor] = {
        "hc": torch.empty((24, 4 * HIDDEN_DIM), dtype=torch.bfloat16),
        "base": torch.empty((24,), dtype=torch.float32),
        "gain": torch.empty((3,), dtype=torch.float32),
        "norm": torch.empty((HIDDEN_DIM,), dtype=torch.bfloat16),
        "nq": torch.empty((Q_DIM,), dtype=torch.bfloat16),
        "nkv": torch.empty((HEAD_DIM,), dtype=torch.bfloat16),
    }
    w["wqa"], w["sqa"] = _make_empty_nvfp4_2d(Q_DIM, HIDDEN_DIM)
    w["wkv"], w["skv"] = _make_empty_nvfp4_2d(HEAD_DIM, HIDDEN_DIM)

    heads_r = NUM_HEADS // 4  # 16
    if verify:
        w["sink"] = torch.empty((heads_r,), dtype=torch.float32)
        w["woa"], w["soa"] = _make_empty_nvfp4_2d(8192 // 4, 4096)
        if mode == "swa":
            w["wqb"], w["sqb"] = _make_empty_nvfp4_2d(heads_r * HEAD_DIM, Q_DIM)
            w["wob"], w["sob"] = _make_empty_nvfp4_2d(HIDDEN_DIM, 8192 // 4)
        else:
            # 3D 2-block TP4 wqb/wob matching dsv41_weights.cpp:658,683 (k_tile_size(1280,1024)=640, (2048,1024)=1024)
            w["wqb"], w["sqb"] = _make_empty_nvfp4((2, heads_r * HEAD_DIM, Q_DIM // 4), (2, heads_r * HEAD_DIM, Q_DIM // 32))
            w["wob"], w["sob"] = _make_empty_nvfp4((2, HIDDEN_DIM, 8192 // 16), (2, HIDDEN_DIM, 8192 // 128))
    else:
        # 2D replicated weights for Prefill (rep_weights_2d=true -> dsv41_weights.cpp:623)
        w["sink"] = torch.empty((NUM_HEADS,), dtype=torch.float32)
        w["wqb"], w["sqb"] = _make_empty_nvfp4_2d(NUM_HEADS * HEAD_DIM, Q_DIM)
        w["woa"], w["soa"] = _make_empty_nvfp4_2d(8192, 4096)
        w["wob"], w["sob"] = _make_empty_nvfp4_2d(HIDDEN_DIM, 8192)

    if mode in ("full", "publish"):
        w["wc"], w["sc"] = _make_empty_nvfp4_2d(HEAD_DIM, HIDDEN_DIM)
        w["nc"] = torch.empty((HEAD_DIM,), dtype=torch.bfloat16)
        w["wk"], w["sk"] = _make_empty_nvfp4_2d(IDX_DIM, HEAD_DIM)
        w["nk"] = torch.empty((IDX_DIM,), dtype=torch.bfloat16)
    if mode == "full":
        w["wg"], w["sg"] = _make_empty_nvfp4_2d(HEAD_DIM, HIDDEN_DIM)
    if mode in ("full", "publish", "reindex"):
        w["wh"], w["sh"] = _make_empty_nvfp4_2d(IDX_HEADS, HIDDEN_DIM)
        # Exact dsv41_weights.cpp:697-701: FULL & REINDEX use 3D wi [2, 4096, 320]; PUBLISH uses 2D wi [4096, 640]
        if mode in ("full", "reindex"):
            w["wi"], w["si"] = _make_empty_nvfp4((2, IDX_HEADS * IDX_DIM, Q_DIM // 4), (2, IDX_HEADS * IDX_DIM, Q_DIM // 32))
        else:
            w["wi"], w["si"] = _make_empty_nvfp4_2d(IDX_HEADS * IDX_DIM, Q_DIM)
    return w


def _make_empty_moe_weights() -> dict[str, torch.Tensor]:
    """Exact production NVFP4-G16 MoE weights matching dsv41_weights.cpp."""
    return {
        "hc": torch.empty((24, 4 * HIDDEN_DIM), dtype=torch.bfloat16),
        "base": torch.empty((24,), dtype=torch.float32),
        "gain": torch.empty((3,), dtype=torch.float32),
        "norm": torch.empty((HIDDEN_DIM,), dtype=torch.bfloat16),
        "router": torch.empty((LOCAL_EXPERTS * 4, HIDDEN_DIM), dtype=torch.bfloat16),
        "bias": torch.empty((LOCAL_EXPERTS * 4,), dtype=torch.float32),
        "shared_gate_up": torch.empty((4, 5, 288, 512), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "shared_gate_up_scale": torch.empty((4, 5, 288, 64), dtype=torch.float8_e4m3fn),
        "shared_down": torch.empty((HIDDEN_DIM, 288), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "shared_down_scale": torch.empty((HIDDEN_DIM, 36), dtype=torch.float8_e4m3fn),
        "expert_gate_up": torch.empty((LOCAL_EXPERTS, 5, 4608, 512), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "expert_gate_up_scale": torch.empty((LOCAL_EXPERTS, 5, 4608, 64), dtype=torch.float8_e4m3fn),
        "expert_down": torch.empty((LOCAL_EXPERTS, 4, HIDDEN_DIM, 288), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "expert_down_scale": torch.empty((LOCAL_EXPERTS, 4, HIDDEN_DIM, 36), dtype=torch.float8_e4m3fn),
    }


def _dsl_sigs(names: tuple[str, ...]) -> dict[str, Any]:
    from axnn.backend.base import MemoryType
    from axnn.dsl.dtype import signal_dtype
    from axnn.dsl.util import DslTensor

    return {n: DslTensor(name=n, shape=(1,), dtype=signal_dtype, memory_type=MemoryType.SIGNAL) for n in names}


def build_call_kwargs_and_kernel(spec: TemplateSpec, sig_base: int):
    """Build exact production call kwargs matching C++ dsv41_mega_{verify,prefill}.cpp."""
    from ax_kernels.deepseek_v4_1_flash_c4.exchange import (
        CHIP_NUM,
        PREFILL_ATTN_SIGNAL_NAMES,
        VERIFY4_FUSED_SIGNAL_NAMES,
        moe_exchange_stride_elems,
        prefill_attn_exchange_layout,
        verify_exchange_layout,
    )
    from ax_kernels.deepseek_v4_1_flash_c4.layer import describe_layer
    from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN
    from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
        csa_full_attn_mega_prefill,
        csa_full_moe_fused_verify,
        csa_publish_attn_mega_prefill,
        csa_publish_moe_mega_verify,
        csa_reindex_attn_mega_prefill,
        csa_reindex_moe_mega_verify,
        csa_reuse_attn_mega_prefill,
        csa_reuse_moe_mega_verify,
        moe_mega_prefill,
        swa_attn_mega_prefill,
        swa_moe_mega_verify,
    )

    u32_addr = lambda: torch.zeros((2,), dtype=torch.uint32)

    if spec.kind == "prefill_moe":
        mw = _make_empty_moe_weights()
        moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(PREFILL_MOE_LOCAL_ROWS, HIDDEN_DIM)
        kw = dict(
            moe_x=torch.empty((CHIP_NUM, moe_stride_bf16), dtype=torch.bfloat16),
            moe_i32=torch.empty((CHIP_NUM, moe_stride_i32), dtype=torch.int32),
            shared_gate_up=mw["shared_gate_up"],
            shared_gate_up_scale=mw["shared_gate_up_scale"],
            shared_down=mw["shared_down"],
            shared_down_scale=mw["shared_down_scale"],
            expert_gate_up=mw["expert_gate_up"],
            expert_gate_up_scale=mw["expert_gate_up_scale"],
            expert_down=mw["expert_down"],
            expert_down_scale=mw["expert_down_scale"],
            moe_partial=torch.empty((PREFILL_MOE_TOTAL_ROWS, HIDDEN_DIM), dtype=torch.bfloat16),
            sync_buf=torch.empty((CHIP_NUM, 16), dtype=torch.bfloat16),
            rank=spec.rank,
            local_rows=PREFILL_MOE_LOCAL_ROWS,
            hidden=HIDDEN_DIM,
            sig_base=sig_base,
            **_dsl_sigs(VERIFY4_FUSED_SIGNAL_NAMES),
        )
        return moe_mega_prefill, kw

    layer_spec = describe_layer(spec.layer)
    mode = layer_spec.mode
    ratio = layer_spec.ratio

    if spec.kind == "verify":
        batch = spec.batch
        req_rows = spec.total_rows // batch
        assert req_rows in (4, 8) and batch * req_rows == spec.total_rows, (
            f"Invalid verify spec: batch={batch} total_rows={spec.total_rows}"
        )
        m = spec.total_rows // 4
        total_rows = spec.total_rows
        a = _make_empty_attn_weights(mode, verify=True)
        mw = _make_empty_moe_weights()
        blk_cap = BLOCK_CAP if mode in ("publish", "reindex") else 0

        a_meta = {"mode": mode, "wkv": a["wkv"], "wqa": a["wqa"]}
        if mode in ("full", "publish", "reindex"):
            a_meta["wh"] = a["wh"]
            a_meta["wi"] = a["wi"]
        _, attn_stride_u8 = verify_exchange_layout(
            a_meta, m, top_k=TOP_K if mode in ("full", "publish", "reindex") else 0, block_cap=blk_cap
        )
        moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(m, HIDDEN_DIM)

        kw: dict[str, Any] = dict(
            residual=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
            residual_out=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
            a_hc=a["hc"],
            a_hc_scale=None,
            a_base=a["base"],
            a_gain=a["gain"],
            a_norm=a["norm"],
            wqa=a["wqa"],
            sqa=a["sqa"],
            nq=a["nq"],
            wkv=a["wkv"],
            skv=a["skv"],
            nkv=a["nkv"],
            a_next_pre=torch.empty((m, 4), dtype=torch.float32),
            a_post=torch.empty((m, 4), dtype=torch.float32),
            a_comb=torch.empty((m, 4, 4), dtype=torch.float32),
            wqb=a["wqb"],
            sqb=a["sqb"],
            woa=a["woa"],
            soa=a["soa"],
            wob=a["wob"],
            sob=a["sob"],
            sink=a["sink"],
            positions=torch.empty((total_rows,), dtype=torch.int32),
            cos=torch.empty((total_rows, 32), dtype=torch.float32),
            sin=torch.empty((total_rows, 32), dtype=torch.float32),
            swa=torch.empty((1, HEAD_DIM), dtype=torch.float8_e4m3fn),
            swa_scale=torch.empty((1, HEAD_DIM // 32), dtype=torch.uint8),
            swa_page_indices=torch.empty((total_rows, 128), dtype=torch.int32),
            swa_topk_lengths=torch.empty((total_rows,), dtype=torch.int32),
            swa_out_cache_loc=torch.empty((total_rows,), dtype=torch.int32),
            swa_start_addr=u32_addr(),
            swa_scale_start_addr=u32_addr(),
            m_hc=mw["hc"],
            m_hc_scale=None,
            m_base=mw["base"],
            m_gain=mw["gain"],
            m_norm=mw["norm"],
            router=mw["router"],
            bias=mw["bias"],
            valid=torch.empty((total_rows,), dtype=torch.uint8),
            m_next_pre=torch.empty((m, 4), dtype=torch.float32),
            m_post=torch.empty((m, 4), dtype=torch.float32),
            m_comb=torch.empty((m, 4, 4), dtype=torch.float32),
            shared_gate_up=mw["shared_gate_up"],
            shared_gate_up_scale=mw["shared_gate_up_scale"],
            shared_down=mw["shared_down"],
            shared_down_scale=mw["shared_down_scale"],
            expert_gate_up=mw["expert_gate_up"],
            expert_gate_up_scale=mw["expert_gate_up_scale"],
            expert_down=mw["expert_down"],
            expert_down_scale=mw["expert_down_scale"],
            attn_u8=torch.empty((CHIP_NUM, attn_stride_u8), dtype=torch.uint8),
            attn_bf16=torch.empty((CHIP_NUM, attn_stride_u8 // 2), dtype=torch.bfloat16),
            attn_partial=torch.empty((total_rows, HIDDEN_DIM), dtype=torch.bfloat16),
            moe_x=torch.empty((CHIP_NUM, moe_stride_bf16), dtype=torch.bfloat16),
            moe_i32=torch.empty((CHIP_NUM, moe_stride_i32), dtype=torch.int32),
            moe_partial=torch.empty((total_rows, HIDDEN_DIM), dtype=torch.bfloat16),
            sync_buf=torch.empty((CHIP_NUM, 16), dtype=torch.bfloat16),
            rank=spec.rank,
            sig_base=sig_base,
            **_dsl_sigs(VERIFY4_FUSED_SIGNAL_NAMES),
        )
        if spec.arch != "swa_l0":
            kw.update(
                incoming_pre=torch.empty((m, 4), dtype=torch.float32),
                prev_branch=torch.empty((m, HIDDEN_DIM), dtype=torch.bfloat16),
                prev_post=torch.empty((m, 4), dtype=torch.float32),
                prev_comb=torch.empty((m, 4, 4), dtype=torch.float32),
                prepared_out=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
            )
        if mode in ("swa", "reuse", "reindex"):
            kw["req_rows"] = req_rows
        if mode == "reuse":
            kw["ratio"] = ratio
            kw["with_finish_residual"] = False  # LOCKED: L39 preserves prepared_out (= DSpark tap2)
        if mode != "swa":
            main_t = torch.empty((1, HEAD_DIM // 2), dtype=torch.uint8)
            if mode in ("reuse", "reindex"):
                main_t = main_t.view(torch.float4_e2m1fn_x2)
            kw.update(
                slots=torch.empty((batch, spec.slot_cap), dtype=torch.int32),
                main=main_t,
                main_scale=torch.empty((1, HEAD_DIM // 16), dtype=torch.float8_e4m3fn),
                valid_lengths=torch.empty((total_rows,), dtype=torch.int32),
                extra_topk_lengths=torch.empty((total_rows,), dtype=torch.int32),
                selected=torch.empty((total_rows, TOP_K), dtype=torch.int32),
                selected_slots=torch.empty((total_rows, TOP_K), dtype=torch.int32),
                main_start_addr=u32_addr(),
                main_scale_start_addr=u32_addr(),
            )
        if mode in ("full", "publish", "reindex"):
            kw.update(
                index=torch.empty((1, IDX_DIM // 2), dtype=torch.uint8),
                index_scale=torch.empty((1, IDX_DIM // 32), dtype=torch.uint8),
                index_start_addr=u32_addr(),
                index_scale_start_addr=u32_addr(),
                wi=a["wi"],
                si=a["si"],
                wh=a["wh"],
                sh=a["sh"],
                top_k=TOP_K,
            )
        if mode == "full":
            pair_count = req_rows // 2  # 2 for V4, 4 for V8
            kw.update(
                wc=a["wc"], sc=a["sc"], wg=a["wg"], sg=a["sg"], nc=a["nc"],
                wk=a["wk"], sk=a["sk"], nk=a["nk"],
                ccos=torch.empty((batch, pair_count, 32), dtype=torch.float32),
                csin=torch.empty((batch, pair_count, 32), dtype=torch.float32),
                carry=torch.empty((batch, 2, HEAD_DIM), dtype=torch.float32),
                verify_carry=torch.empty((total_rows, 2, HEAD_DIM), dtype=torch.float32),
                pair_indices=torch.empty((batch, pair_count, 2), dtype=torch.int32),
                attn_fp32=torch.empty((CHIP_NUM, attn_stride_u8 // 4), dtype=torch.float32),
            )
        elif mode == "publish":
            kw.update(
                wc=a["wc"], sc=a["sc"], nc=a["nc"],
                wk=a["wk"], sk=a["sk"], nk=a["nk"],
                ccos=torch.empty((total_rows, 32), dtype=torch.float32),
                csin=torch.empty((total_rows, 32), dtype=torch.float32),
                blocks=torch.empty((total_rows, BLOCK_CAP), dtype=torch.int32),
                block_cap=BLOCK_CAP,
                attn_fp32=torch.empty((CHIP_NUM, attn_stride_u8 // 4), dtype=torch.float32),
            )
        elif mode == "reindex":
            kw.update(
                blocks=torch.empty((total_rows, BLOCK_CAP), dtype=torch.int32),
                block_counts=torch.empty((total_rows,), dtype=torch.int32),
                attn_i32=torch.empty((CHIP_NUM, attn_stride_u8 // 4), dtype=torch.int32),
            )

        kernel = {
            "swa": swa_moe_mega_verify,
            "full": csa_full_moe_fused_verify,
            "reuse": csa_reuse_moe_mega_verify,
            "publish": csa_publish_moe_mega_verify,
            "reindex": csa_reindex_moe_mega_verify,
        }[mode]
        return kernel, kw

    # Prefill Attn (T=1024, m=256)
    m = PREFILL_ATTN_LOCAL_ROWS
    total_rows = PREFILL_ATTN_TOTAL_ROWS
    a = _make_empty_attn_weights(mode, verify=False)
    mw = _make_empty_moe_weights()

    a_meta = {"mode": mode, "wkv": a["wkv"]}
    if mode in ("full", "publish"):
        a_meta["wk"] = a["wk"]
    _, attn_stride_u8 = prefill_attn_exchange_layout(a_meta, local_rows=m, parity=0)

    kw = dict(
        residual=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
        residual_out=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
        a_hc=a["hc"],
        a_hc_scale=None,
        a_base=a["base"],
        a_gain=a["gain"],
        a_norm=a["norm"],
        wqa=a["wqa"],
        sqa=a["sqa"],
        nq=a["nq"],
        wkv=a["wkv"],
        skv=a["skv"],
        nkv=a["nkv"],
        wqb=a["wqb"],
        sqb=a["sqb"],
        woa=a["woa"],
        soa=a["soa"],
        wob=a["wob"],
        sob=a["sob"],
        sink=a["sink"],
        positions=torch.empty((total_rows,), dtype=torch.int32),
        cos=torch.empty((total_rows, 32), dtype=torch.float32),
        sin=torch.empty((total_rows, 32), dtype=torch.float32),
        swa=torch.empty((1, HEAD_DIM), dtype=torch.float8_e4m3fn),
        swa_scale=torch.empty((1, HEAD_DIM // 32), dtype=torch.uint8),
        swa_write_slots=torch.empty((total_rows,), dtype=torch.int32),
        swa_page_indices=torch.empty((total_rows, 128), dtype=torch.int32),
        swa_topk_lengths=torch.empty((total_rows,), dtype=torch.int32),
        swa_start_addr=u32_addr(),
        swa_scale_start_addr=u32_addr(),
        latent=torch.empty((m, Q_DIM), dtype=torch.bfloat16),
        a_next_pre=torch.empty((m, 4), dtype=torch.float32),
        a_post=torch.empty((m, 4), dtype=torch.float32),
        a_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        m_hc=mw["hc"],
        m_hc_scale=None,
        m_base=mw["base"],
        m_gain=mw["gain"],
        m_norm=mw["norm"],
        router=mw["router"],
        bias=mw["bias"],
        valid=torch.empty((total_rows,), dtype=torch.uint8),
        x_out=torch.empty((m, HIDDEN_DIM), dtype=torch.bfloat16),
        ids_out=torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.int32),
        probs_out=torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.float32),
        m_next_pre=torch.empty((m, 4), dtype=torch.float32),
        m_post=torch.empty((m, 4), dtype=torch.float32),
        m_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        attn_u8=torch.empty((CHIP_NUM, attn_stride_u8), dtype=torch.uint8),
        rank=spec.rank,
        sig_val=sig_base,
        **_dsl_sigs(PREFILL_ATTN_SIGNAL_NAMES),
    )
    if spec.arch != "swa_l0":
        kw.update(
            incoming_pre=torch.empty((m, 4), dtype=torch.float32),
            prev_branch=torch.empty((m, HIDDEN_DIM), dtype=torch.bfloat16),
            prev_post=torch.empty((m, 4), dtype=torch.float32),
            prev_comb=torch.empty((m, 4, 4), dtype=torch.float32),
            prepared_out=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
        )
    if mode != "swa":
        main_t = torch.empty((1, HEAD_DIM // 2), dtype=torch.uint8)
        if mode in ("reuse", "reindex"):
            main_t = main_t.view(torch.float4_e2m1fn_x2)
        kw.update(
            slots=torch.empty((spec.slot_cap,), dtype=torch.int32),
            main=main_t,
            main_scale=torch.empty((1, HEAD_DIM // 16), dtype=torch.float8_e4m3fn),
            valid_lengths=torch.empty((total_rows,), dtype=torch.int32),
            selected=torch.empty((m, TOP_K), dtype=torch.int32),  # Matches dsv41_mega_prefill.cpp:153 (loc * 512)
            main_start_addr=u32_addr(),
            main_scale_start_addr=u32_addr(),
        )
    if mode == "reuse":
        kw["ratio"] = ratio
    if mode in ("full", "publish", "reindex"):
        kw.update(
            wi=a["wi"], si=a["si"], wh=a["wh"], sh=a["sh"],
            index=torch.empty((1, IDX_DIM // 2), dtype=torch.uint8),
            index_scale=torch.empty((1, IDX_DIM // 32), dtype=torch.uint8),
            index_start_addr=u32_addr(),
            index_scale_start_addr=u32_addr(),
            iq=torch.empty((m, IDX_HEADS, IDX_DIM), dtype=torch.bfloat16),
            iw=torch.empty((m, IDX_HEADS), dtype=torch.float32),
        )
    if mode == "full":
        kw.update(
            wc=a["wc"], sc=a["sc"], wg=a["wg"], sg=a["sg"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=torch.empty((total_rows // 2, 32), dtype=torch.float32),
            csin=torch.empty((total_rows // 2, 32), dtype=torch.float32),
            compressed_write_slots=torch.empty((total_rows,), dtype=torch.int32),
            compressed_write_valid=torch.empty((total_rows,), dtype=torch.uint8),
            carry=torch.empty((2, HEAD_DIM), dtype=torch.float32),
            tail_row=torch.empty((1,), dtype=torch.int32),
            tail_peer=torch.empty((1,), dtype=torch.int32),
            attn_fp32=torch.empty((CHIP_NUM, attn_stride_u8 // 4), dtype=torch.float32),
            parity=0,
        )
    elif mode == "publish":
        kw.update(
            wc=a["wc"], sc=a["sc"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=torch.empty((total_rows, 32), dtype=torch.float32),
            csin=torch.empty((total_rows, 32), dtype=torch.float32),
            compressed_write_slots=torch.empty((total_rows,), dtype=torch.int32),
            compressed_write_valid=torch.empty((total_rows,), dtype=torch.uint8),
            blocks=torch.empty((m, BLOCK_CAP), dtype=torch.int32),  # Matches dsv41_mega_prefill.cpp:154 (loc * 2048)
        )
    elif mode == "reindex":
        kw["blocks"] = torch.empty((m, BLOCK_CAP), dtype=torch.int32)

    kernel = {
        "swa": swa_attn_mega_prefill,
        "full": csa_full_attn_mega_prefill,
        "reuse": csa_reuse_attn_mega_prefill,
        "publish": csa_publish_attn_mega_prefill,
        "reindex": csa_reindex_attn_mega_prefill,
    }[mode]
    return kernel, kw


def _clone_assembled_for_bind(asm):
    """Clone fields mutated by bind_neulink_addresses() and wrap()."""
    from axnn.backend.base import NPUCore

    a = copy.copy(asm)
    a.addr_space_specs = {k: copy.copy(v) for k, v in asm.addr_space_specs.items()}
    if a.version == 0:
        a.npu_core_info = dict(asm.npu_core_info)
        c0 = copy.copy(asm.npu_core_info[NPUCore.CORE0])
        c0.io_specs = {k: copy.copy(v) for k, v in c0.io_specs.items()}
        c0.buffers = dict(c0.buffers)
        a.npu_core_info[NPUCore.CORE0] = c0
    else:
        a.common_io_specs = {k: copy.copy(v) for k, v in asm.common_io_specs.items()}
        a.common_buffers = dict(asm.common_buffers)
    if getattr(asm, "distributed_info", None) is not None:
        a.distributed_info = copy.deepcopy(asm.distributed_info)
    if getattr(asm, "neulink_assembled_model", None) is not None:
        nl = copy.copy(asm.neulink_assembled_model)
        nl.addr_space_specs = {k: copy.copy(v) for k, v in nl.addr_space_specs.items()}
        nl.runtime_data_spec = copy.copy(nl.runtime_data_spec)
        nl.runtime_data_spec.dma_bases_index = dict(nl.runtime_data_spec.dma_bases_index)
        nl.distributed_info = copy.deepcopy(nl.distributed_info)
        new_nl_info = {}
        for core_k, info_v in nl.neulink_info.items():
            iv = copy.copy(info_v)
            new_chs = []
            for ch in iv.ch_infos:
                c = copy.copy(ch)
                c.mcode = ch.mcode.copy()
                c.ch_entrypoint = dict(ch.ch_entrypoint)
                c.io_specs = dict(ch.io_specs)
                new_chs.append(c)
            iv.ch_infos = new_chs
            new_nl_info[core_k] = iv
        nl.neulink_info = new_nl_info
        a.neulink_assembled_model = nl
    return a


def _finalize_and_wrap_bytes(asm, backend, addresses: dict[tuple[str, int], int], tmp_dir: Path, tag: str):
    """Bind addresses, normalize signal/offset IOs identically to BRUN, and wrap to .axmodel bytes."""
    from axnn.backend import BACKEND
    from axnn.backend.base import GenOption, IOType, MemoryType
    from axnn.dsl.device_npu.neulink import bind_neulink_addresses
    from axnn.yamain.neu_wrapper import wrap

    cloned = _clone_assembled_for_bind(asm)
    nl = cloned.neulink_assembled_model
    sig_names = [
        e.name for e in nl.address_directory.entries
        if e.is_symmetric and e.memory_type == MemoryType.SIGNAL
    ]
    bound_count = bind_neulink_addresses(cloned, addresses)
    for name in sig_names:
        cloned.io_specs[name].size = 4
        cloned.addr_space_specs[name].size = 4
        cloned.addr_space_specs[name].memory_type = MemoryType.DDR
        cloned.buffers[name] = bytes(4)
    for name, io_spec in cloned.io_specs.items():
        if name.endswith("_offset"):
            cloned.buffers[name] = bytes(io_spec.size)

    runtime_io = {
        name: {"type": io_spec.type.name, "size_bytes": int(io_spec.size)}
        for name, io_spec in sorted(cloned.io_specs.items())
        if name not in cloned.buffers and io_spec.type in (IOType.INPUT, IOType.OUTPUT)
    }
    out_p = tmp_dir / f"{tag}.axmodel"
    wrap(backend.serialize(cloned, GenOption()), BACKEND.AX8860, out_p)
    return out_p.read_bytes(), bound_count, runtime_io


def _build_sentinel_addresses(directory) -> dict[tuple[str, int], int]:
    """Assign unique collision-free 64-bit sentinel address to every (resource, peer) pair."""
    addrs: dict[tuple[str, int], int] = {}
    slot_seq = 0
    for entry in directory.entries:
        if entry == directory.system_entry:
            continue
        for col in range(directory.count(entry)):
            peer = col if entry.is_symmetric else directory.local_rank
            lo32 = 0x5A00003C | ((slot_seq & 0xFFFF) << 8)
            hi32 = 0xA50000C3 | ((slot_seq & 0xFFFF) << 8)
            addrs[(entry.name, peer)] = (hi32 << 32) | lo32
            slot_seq += 1
    return addrs


def _build_realistic_test_addrs(rank: int) -> tuple[dict[str, list[int]], dict[int, list[int]]]:
    """Build realistic aliased physical addresses matching C++ neulink_patch_addrs."""
    buf_groups = {
        "attn_partial":  [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0100_0000) // 32 for p in range(4)],
        "moe_partial":   [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0200_0000) // 32 for p in range(4)],
        "mega_attn_pkt": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0300_0000) // 32 for p in range(4)],
        "mega_moe_pkt":  [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0400_0000) // 32 for p in range(4)],
        "mega_sync_buf": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0500_0000) // 32 for p in range(4)],
    }
    sigs: dict[int, list[int]] = {}
    for sidx in range(18):
        row = []
        for p in range(4):
            if p == rank:
                row.append(128 + sidx)  # hwSlot for self
            else:
                row.append(0x48_0000_0000 + p * 0x1_0000_0000 + (128 + sidx) * 4)  # localWindowPa for peer
        sigs[sidx] = row
    return buf_groups, sigs


def _map_test_addrs_for_python(directory, buf_groups: dict[str, list[int]], sigs: dict[int, list[int]]) -> dict[tuple[str, int], int]:
    """Expand C++ aliased address table to Python bind_neulink_addresses() (name, peer) map."""
    py_addrs: dict[tuple[str, int], int] = {}
    for entry in directory.entries:
        if entry == directory.system_entry:
            continue
        name = entry.name
        for col in range(directory.count(entry)):
            peer = col if entry.is_symmetric else directory.local_rank
            if name in ("attn_u8", "attn_bf16", "attn_fp32", "attn_i32"):
                py_addrs[(name, peer)] = buf_groups["mega_attn_pkt"][peer]
            elif name in ("moe_x", "moe_i32"):
                py_addrs[(name, peer)] = buf_groups["mega_moe_pkt"][peer]
            elif name == "sync_buf":
                py_addrs[(name, peer)] = buf_groups["mega_sync_buf"][peer]
            elif name == "attn_partial":
                py_addrs[(name, peer)] = buf_groups["attn_partial"][peer]
            elif name == "moe_partial":
                py_addrs[(name, peer)] = buf_groups["moe_partial"][peer]
            elif name in NEULINK_SIG_SLOTS:
                py_addrs[(name, peer)] = sigs[NEULINK_SIG_SLOTS[name]][peer]
            else:
                raise ValueError(f"Unexpected NeuLink resource name '{name}' (not in C++ runtime whitelist!)")
    return py_addrs


def _write_cpp_addrs_file(path: Path, buf_groups: dict[str, list[int]], sigs: dict[int, list[int]]) -> None:
    lines = []
    for kind, vals in buf_groups.items():
        for peer, val in enumerate(vals):
            lines.append(f"{kind} 0 {peer} {val:x}")
    for sidx, vals in sigs.items():
        for peer, val in enumerate(vals):
            lines.append(f"sig {sidx} {peer} {val:x}")
    path.write_text("\n".join(lines) + "\n")


def _find_all_subbytes(haystack: bytes, needle: bytes) -> list[int]:
    hits = []
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        hits.append(idx)
        pos = idx + 1
    return hits


def _audit_and_extract_patch_table(
    asm_hi,
    asm_lo,
    backend,
    spec: TemplateSpec,
    tmp_dir: Path,
):
    """Extract exact SET_IMM + dual-sentinel SIG_IMM patch table and verify every invariant."""
    from axnn.backend.ax8860.instructions import (
        AddType,
        InstructionNeulink,
        InstructionType,
        Instruction_fields_add_neulink,
    )
    from axnn.backend.base import NPUCore

    nl = asm_hi.neulink_assembled_model
    directory = nl.address_directory
    assert int(directory.addr_mode) == 0, f"{spec.manifest_key}: addr_mode={directory.addr_mode} != 0"

    slots = {
        e.index + col: (e.name, col if e.is_symmetric else directory.local_rank)
        for e in directory.entries
        for col in range(directory.count(e))
    }
    sys_idx = directory.system_entry.index if directory.system_entry is not None else -1

    pair_ref_counts: dict[int, int] = {}
    sync_sentinel_words = 0
    branch_ops = 0
    for ch in nl.neulink_info[NPUCore.NEULINK].ch_infos:
        for _sc, ep in sorted(ch.ch_entrypoint.items()):
            off = ep.offset // 8
            words = ch.mcode[off : off + ep.count]
            ref_pairs: set[int] = set()
            for w in words:
                inst = InstructionNeulink(uint64=int(w))
                op = inst.fields.type
                if op == InstructionType.MV.value:
                    ref_pairs.add(inst.fields_move.gpr_idx_start // 2)
                elif op == InstructionType.SYNC.value:
                    ref_pairs.add(inst.fields_sync.addr_base_gpr_idx // 2)
                    val16 = int(inst.fields_sync.value)
                    if inst.fields_sync.addr_base_gpr_idx // 2 != sys_idx and SIG_SENTINEL_HI <= val16 <= SIG_SENTINEL_HI + 3:
                        sync_sentinel_words += 1
                elif op in (InstructionType.JUMP.value, InstructionType.BRANCHZ.value):
                    branch_ops += 1
            ref_pairs.discard(sys_idx)
            for pair in ref_pairs:
                res_name, _peer = slots[pair]
                assert res_name in ALLOWED_MEGA_RESOURCES, (
                    f"{spec.manifest_key}: NeuLink resource '{res_name}' not in C++ runtime whitelist!"
                )
                pair_ref_counts[pair] = pair_ref_counts.get(pair, 0) + 1

    assert branch_ops == 0, f"{spec.manifest_key}: found {branch_ops} JUMP/BRANCHZ ops!"

    sentinel_addrs = _build_sentinel_addresses(directory)
    bytes_hi, bound_hi, runtime_io = _finalize_and_wrap_bytes(asm_hi, backend, sentinel_addrs, tmp_dir, "tmpl_hi")
    bytes_lo, bound_lo, _ = _finalize_and_wrap_bytes(asm_lo, backend, sentinel_addrs, tmp_dir, "tmpl_lo")
    assert bound_hi == bound_lo, f"{spec.manifest_key}: bound count mismatch {bound_hi} vs {bound_lo}"
    assert len(bytes_hi) == len(bytes_lo), f"{spec.manifest_key}: dual-sentinel size mismatch {len(bytes_hi)} vs {len(bytes_lo)}"

    # 1. Extract SET_IMM sites by exact 8-byte instruction matching
    set_imm_entries: list[tuple[int, int, str, int, int, int]] = []
    for pair in sorted(pair_ref_counts):
        res_name, peer = slots[pair]
        sent_val = sentinel_addrs[(res_name, peer)]
        exp_occ = pair_ref_counts[pair]
        for is_hi, reg, sent_half in (
            (0, 2 * pair, sent_val & 0xFFFFFFFF),
            (1, 2 * pair + 1, (sent_val >> 32) & 0xFFFFFFFF),
        ):
            inst = InstructionNeulink(
                fields_add=Instruction_fields_add_neulink(
                    type=InstructionType.ADD.value,
                    add_type=AddType.SET_IMM.value,
                    gpr_x_idx=reg,
                    imm=sent_half,
                )
            )
            needle = struct.pack("<Q", int(inst.uint64))
            hits = _find_all_subbytes(bytes_hi, needle)
            assert len(hits) == exp_occ, (
                f"{spec.manifest_key}: SET_IMM pair={pair} ({res_name}, peer={peer}, hi={is_hi}) "
                f"expected {exp_occ} hits, found {len(hits)}"
            )
            for word_off in hits:
                set_imm_entries.append((word_off + 4, sent_half, res_name, peer, reg, is_hi))
    set_imm_entries.sort(key=lambda x: x[0])

    # 2. Extract SIG_IMM sites via exact dual-sentinel byte diff (0x5A10 vs 0x1010 -> +0x4A00)
    a_hi = np.frombuffer(bytes_hi, dtype=np.uint8)
    a_lo = np.frombuffer(bytes_lo, dtype=np.uint8)
    diff_idx = np.flatnonzero(a_hi != a_lo)
    assert len(diff_idx) > 0, f"{spec.manifest_key}: zero byte diffs between sig_base 0x5A10 and 0x1010!"

    sig_imm_entries: list[tuple[int, int]] = []
    for idx_i in range(len(diff_idx)):
        # 0x4A00 has low byte 0x00 and high byte 0x4A -> only byte +1 of LE uint16 differs.
        hi_byte_off = int(diff_idx[idx_i])
        assert hi_byte_off >= 1, f"{spec.manifest_key}: unexpected diff at offset 0"
        u16_off = hi_byte_off - 1
        assert u16_off + 2 <= len(bytes_hi)
        v_hi = struct.unpack_from("<H", bytes_hi, u16_off)[0]
        v_lo = struct.unpack_from("<H", bytes_lo, u16_off)[0]
        assert v_hi - v_lo == SIG_SENTINEL_DIFF, (
            f"{spec.manifest_key}: diff at byte {hi_byte_off} decoded u16 hi=0x{v_hi:04x} lo=0x{v_lo:04x} "
            f"(diff=0x{v_hi - v_lo:x}, expected 0x{SIG_SENTINEL_DIFF:x})"
        )
        delta = v_lo - SIG_SENTINEL_LO
        assert delta in spec.allowed_deltas, (
            f"{spec.manifest_key}: SIG_IMM delta={delta} at offset {u16_off} not in allowed {spec.allowed_deltas}"
        )
        if idx_i + 1 < len(diff_idx):
            assert int(diff_idx[idx_i + 1]) != hi_byte_off + 1, (
                f"{spec.manifest_key}: adjacent byte diff at {hi_byte_off + 1}, unexpected non-SIG_IMM diff!"
            )
        sig_imm_entries.append((u16_off, int(delta)))

    assert len(sig_imm_entries) == sync_sentinel_words, (
        f"{spec.manifest_key}: dual-sentinel SIG_IMM count {len(sig_imm_entries)} != SYNC mcode scan {sync_sentinel_words}"
    )

    if spec.kind in ("verify", "prefill_attn"):
        assert "swa_start_addr" in runtime_io and runtime_io["swa_start_addr"]["size_bytes"] == 8, (
            f"{spec.manifest_key}: missing U32[2] swa_start_addr in runtime_io!"
        )
        if spec.arch not in ("swa_l0", "swa"):
            assert "main_start_addr" in runtime_io and runtime_io["main_start_addr"]["size_bytes"] == 8, (
                f"{spec.manifest_key}: missing U32[2] main_start_addr in runtime_io!"
            )

    lines = [
        f"{off} 0x{val:08x} # {rname} peer={peer} gpr={reg} hi={is_hi}"
        for off, val, rname, peer, reg, is_hi in set_imm_entries
    ]
    lines.extend(f"SIG_IMM {off} {delta}" for off, delta in sig_imm_entries)
    table_text = "\n".join(lines) + "\n"
    return bytes_hi, table_text, len(set_imm_entries), len(sig_imm_entries), runtime_io


def _install_nmc_guard(mode: str) -> None:
    """Install configured parallel FP NMC guard mode ('none', 'selective', or 'full')."""
    from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
        install_deterministic_nmc_guard,
        install_selective_nmc_guard,
    )

    if mode == "full":
        install_deterministic_nmc_guard()
    elif mode == "selective":
        install_selective_nmc_guard()
    elif mode != "none":
        raise ValueError(f"Unsupported nmc_guard_mode: {mode!r}")


def compile_one_template_job(args: tuple[TemplateSpec, str, bool, str | None, tuple[int, ...], str]) -> dict[str, Any]:
    """Worker entrypoint: compile one template (dual-sentinel), audit invariants, optionally verify C++ SHA-256."""
    spec, out_dir_s, force, patch_cli_s, verify_sig_bases, nmc_guard_mode = args
    torch.set_num_threads(1)

    import axnn.dsl as ax
    from ax_kernels.deepseek_v4_1_flash_c4.exchange import CHIP_NUM, CORE_NUM
    from ax_kernels.deepseek_v4_1_flash_c4.tests.test_fused_csa_full_moe import _compile_stage

    _install_deterministic_wrap_version()
    _install_nmc_guard(nmc_guard_mode)
    install_compile_inspector()

    out_dir = Path(out_dir_s)
    ax_path = out_dir / spec.rel_filename
    pt_path = out_dir / f"{spec.rel_filename}.patch_table.txt"
    meta_path = out_dir / f"{spec.rel_filename}.meta.json"

    if not force and ax_path.exists() and pt_path.exists() and meta_path.exists() and ax_path.stat().st_size > 0:
        cached = json.loads(meta_path.read_text())
        cached_mode = cached.get("nmc_guard_mode", "full" if cached.get("has_parallel_fp_nmc") is False else "none")
        if (
            cached.get("manifest_key") == spec.manifest_key
            and cached.get("slot_cap") == spec.slot_cap
            and cached_mode == nmc_guard_mode
        ):
            cached["status"] = "cached"
            return cached

    t0 = time.perf_counter()
    ax.init(chip_num=CHIP_NUM, rank_id=spec.rank)

    def _compile_at(sb: int):
        kernel, kw = build_call_kwargs_and_kernel(spec, sig_base=sb)
        k_brun = ax.builder(run_mode=ax.RunMode.BRUN)(kernel.func)
        asm, backend = _compile_stage(k_brun, (CORE_NUM, CORE_NUM), kw, is_neulink=True)
        audit = dict(LAST_COMPILE)
        assert audit.get("swap_bytes") == 0, f"{spec.manifest_key}: swap_bytes={audit.get('swap_bytes')} > 0!"
        if nmc_guard_mode == "full":
            assert audit.get("has_parallel_fp_nmc") is False, f"{spec.manifest_key}: has_parallel_fp_nmc leaked!"
        assert audit.get("addr_mode") == 0, f"{spec.manifest_key}: addr_mode={audit.get('addr_mode')} != 0!"
        assert audit.get("neulink_branch_ops", 0) == 0, f"{spec.manifest_key}: branch_ops={audit.get('neulink_branch_ops')}!"
        return asm, backend, audit

    with tempfile.TemporaryDirectory(prefix=f"mega_aot_{spec.arch}_r{spec.rank}_") as td_s:
        td = Path(td_s)
        asm_hi, backend, audit_hi = _compile_at(SIG_SENTINEL_HI)
        asm_lo, _, _ = _compile_at(SIG_SENTINEL_LO)

        tmpl_bytes, table_text, n_set, n_sig, runtime_io = _audit_and_extract_patch_table(
            asm_hi, asm_lo, backend, spec, td
        )
        total_sites = n_set + n_sig
        del asm_hi, asm_lo
        gc.collect()

        parity_results: list[dict[str, Any]] = []
        if verify_sig_bases:
            assert patch_cli_s and Path(patch_cli_s).is_file(), f"Missing patch_neulink_cli: {patch_cli_s}"
            buf_groups, sigs = _build_realistic_test_addrs(spec.rank)
            addrs_file = td / "test_addrs.txt"
            _write_cpp_addrs_file(addrs_file, buf_groups, sigs)
            tmpl_tmp = td / "tmpl_in.axmodel"
            tbl_tmp = td / "tmpl_in.patch_table.txt"
            tmpl_tmp.write_bytes(tmpl_bytes)
            tbl_tmp.write_text(table_text)

            for sb in verify_sig_bases:
                cpp_out = td / f"cpp_sb{sb}.axmodel"
                subprocess.check_call([
                    patch_cli_s,
                    str(tmpl_tmp),
                    str(tbl_tmp),
                    str(spec.rank),
                    str(total_sites),
                    str(sb),
                    str(addrs_file),
                    str(cpp_out),
                ])
                cpp_bytes = cpp_out.read_bytes()
                sha_cpp = hashlib.sha256(cpp_bytes).hexdigest()

                asm_ref, backend_ref, _ = _compile_at(sb)
                py_addrs = _map_test_addrs_for_python(asm_ref.neulink_assembled_model.address_directory, buf_groups, sigs)
                py_bytes, _, _ = _finalize_and_wrap_bytes(asm_ref, backend_ref, py_addrs, td, f"py_sb{sb}")
                sha_py = hashlib.sha256(py_bytes).hexdigest()
                del asm_ref
                gc.collect()

                assert sha_cpp == sha_py and cpp_bytes == py_bytes, (
                    f"{spec.manifest_key} sig_base={sb}: C++ SHA-256 ({sha_cpp}) != Python SHA-256 ({sha_py})!"
                )
                parity_results.append({"sig_base": sb, "sha256": sha_cpp, "bytes": len(cpp_bytes), "match": True})

        ax_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ax = ax_path.with_suffix(".axmodel.tmp")
        tmp_pt = ax_path.with_suffix(".patch_table.tmp")
        tmp_ax.write_bytes(tmpl_bytes)
        tmp_pt.write_text(table_text)
        os.replace(tmp_ax, ax_path)
        os.replace(tmp_pt, pt_path)

        result = {
            "status": "compiled",
            "manifest_key": spec.manifest_key,
            "filename": spec.rel_filename,
            "patch_table": f"{spec.rel_filename}.patch_table.txt",
            "neulink_fused": True,
            "patch_sites": total_sites,
            "set_imm_sites": n_set,
            "sig_imm_sites": n_sig,
            "slot_cap": spec.slot_cap,
            "bytes": len(tmpl_bytes),
            "sha256": hashlib.sha256(tmpl_bytes).hexdigest(),
            "swap_bytes": int(audit_hi["swap_bytes"]),
            "has_parallel_fp_nmc": bool(audit_hi["has_parallel_fp_nmc"]),
            "nmc_guard_mode": nmc_guard_mode,
            "addr_mode": int(audit_hi["addr_mode"]),
            "neulink_branch_ops": int(audit_hi.get("neulink_branch_ops", 0)),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "parity": parity_results,
            "runtime_io": runtime_io,
        }
        tmp_meta = ax_path.with_suffix(".meta.tmp")
        tmp_meta.write_text(json.dumps(result, indent=2) + "\n")
        os.replace(tmp_meta, meta_path)
        return result


def write_flat_manifest(out_dir: Path, results: list[dict[str, Any]]) -> Path:
    """Write flat manifest.json compatible with dsv41_plan.cpp's custom JSON parser (no nested entry objects!)."""
    entries: dict[str, dict[str, Any]] = {}
    for r in sorted(results, key=lambda x: x["manifest_key"]):
        entries[r["manifest_key"]] = {
            "filename": r["filename"],
            "neulink_fused": True,
            "patch_table": r["patch_table"],
            "patch_sites": int(r["patch_sites"]),
            "set_imm_sites": int(r["set_imm_sites"]),
            "sig_imm_sites": int(r["sig_imm_sites"]),
            "slot_cap": int(r["slot_cap"]),
            "bytes": int(r["bytes"]),
            "sha256": r["sha256"],
            "swap_bytes": int(r["swap_bytes"]),
            "addr_mode": int(r["addr_mode"]),
            "neulink_branch_ops": int(r["neulink_branch_ops"]),
        }
    payload = {
        "schema_version": 1,
        "world": 4,
        "rep_weights_2d": True,
        "entries": entries,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(payload, indent=2) + "\n")
    return mpath


def main() -> None:
    parser = argparse.ArgumentParser(description="Native NVFP4 Mega-Kernel AOT Compiler")
    parser.add_argument("--mode", choices=("smoke", "all"), required=True)
    parser.add_argument(
        "--catalog",
        choices=("v4_116", "b2_smoke", "v8_b16_140", "all_256"),
        default="v4_116",
        help="Template catalog subset to compile (default: v4_116).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--patch-cli", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--nmc-guard-mode",
        choices=("none", "selective", "full"),
        default=None,
        help="Parallel FP NMC guard policy: none, selective (SHARED_OCM / oc_pad_mode!=0), or full (all FP NMC).",
    )
    parser.add_argument(
        "--deterministic-nmc-guard",
        action="store_true",
        default=False,
        help="Alias for --nmc-guard-mode full (disable all hardware parallel FP NMC).",
    )
    args = parser.parse_args()

    if args.nmc_guard_mode is not None:
        nmc_guard_mode = args.nmc_guard_mode
    elif args.deterministic_nmc_guard:
        nmc_guard_mode = "full"
    else:
        nmc_guard_mode = "none"

    all_specs = build_template_catalog(args.catalog)
    if args.mode == "smoke":
        smoke_keys = {
            "k=swa_moe_mega_verify_l0_r0|B=2|T=8",
            "k=swa_attn_mega_prefill_l0_r0|T=1024",
            "k=moe_mega_prefill_r0|T=2048",
        }
        selected = [s for s in all_specs if s.manifest_key in smoke_keys]
        assert len(selected) > 0, f"No smoke keys in catalog={args.catalog}"
        verify_sig_bases = (1, 5, 79, 157)
        workers = min(args.workers, len(selected))
    else:
        selected = sorted(
            all_specs,
            key=lambda s: (-s.total_rows, -ARCH_PRIORITY.get((s.kind, s.arch), 50), -s.batch, s.rank),
        )
        verify_sig_bases = ()
        workers = min(args.workers, len(selected))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[mega-aot] mode={args.mode} catalog={args.catalog} templates={len(selected)} workers={workers} "
        f"nmc_guard_mode={nmc_guard_mode} out_dir={args.out_dir}",
        flush=True,
    )
    t_all = time.perf_counter()

    patch_cli_str = "" if args.patch_cli is None else str(args.patch_cli)
    jobs = [(s, str(args.out_dir), args.force, patch_cli_str, verify_sig_bases, nmc_guard_mode) for s in selected]
    results: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(compile_one_template_job, j): j[0] for j in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            spec = futs[fut]
            done += 1
            try:
                res = fut.result()
                results.append(res)
                parity_tag = ""
                if res.get("parity"):
                    parity_tag = f" cpp_sha256_parity={len(res['parity'])}/{len(res['parity'])} BIT-EXACT"
                print(
                    f"  [{done:3d}/{len(selected)}] {res['status']:8s} {spec.manifest_key:46s} "
                    f"sites={res['patch_sites']:3d}({res['set_imm_sites']}+{res['sig_imm_sites']}) "
                    f"swap={res['swap_bytes']} nmc={res['has_parallel_fp_nmc']} "
                    f"sz={res['bytes']/1024:.0f}KiB {res['elapsed_s']:.1f}s{parity_tag}",
                    flush=True,
                )
            except Exception as exc:
                failed.append((spec.manifest_key, repr(exc)))
                print(f"  [FAIL] {spec.manifest_key}: {exc!r}", flush=True)

    elapsed = time.perf_counter() - t_all
    print(f"[mega-aot] finished {len(results)}/{len(selected)} OK, {len(failed)} failed in {elapsed:.1f}s", flush=True)

    if args.mode == "smoke":
        for r in results:
            print(f"\n=== SMOKE RUNTIME_IO: {r['manifest_key']} ===", flush=True)
            for name, info in r["runtime_io"].items():
                print(f"  {info['type']:6s} {name:28s} {info['size_bytes']:12d} B", flush=True)
            for p in r["parity"]:
                print(f"  [PARITY BIT-EXACT] sig_base={p['sig_base']:3d} sha256={p['sha256']} bytes={p['bytes']}", flush=True)

    if failed:
        raise RuntimeError(f"AOT compile failures ({len(failed)}): {failed[:5]}")

    if args.mode == "all":
        mpath = write_flat_manifest(args.out_dir, results)
        max_swap = max(r["swap_bytes"] for r in results)
        any_nmc = any(r["has_parallel_fp_nmc"] for r in results)
        max_am = max(r["addr_mode"] for r in results)
        max_br = max(r["neulink_branch_ops"] for r in results)
        print(
            f"[mega-aot] MANIFEST WRITTEN: {mpath} ({len(results)} entries, "
            f"max_swap={max_swap}, any_nmc={any_nmc}, max_am={max_am}, max_br={max_br})",
            flush=True,
        )


if __name__ == "__main__":
    main()
