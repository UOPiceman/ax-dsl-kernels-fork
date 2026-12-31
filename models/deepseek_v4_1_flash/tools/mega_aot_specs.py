"""Template catalog specifications and production kwarg builders for NVFP4 Mega-Kernel AOT.

Covers Verify (V4/V8, B=2/4/8/16), Prefill Attention (T=1024), Prefill MoE (T=2048),
and DDR-accumulate Superchunk Prefill MoE v2 (T=4096, T=8192, T=16384 HYB 256+128).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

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
PREFILL_MOE_V2_ROWS = (4096, 8192, 16384)

CATALOG_CHOICES = (
    "v4_116",
    "b2_smoke",
    "v8_b16_140",
    "all_256",
    "moe_v2_t4096",
    "moe_v2_t8192",
    "moe_v2_t16384",
    "moe_v2_all",
    "all_268",
)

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
    ("swa_l0", 0, "swa_moe_mega_verify_l0", "swa"),
    ("swa", 1, "swa_moe_mega_verify", "swa"),
    ("full", 2, "csa_full_moe_fused_verify", "full"),
    ("reuse_r2", 3, "csa_reuse_r2_moe_mega_verify", "reuse"),
    ("publish", 20, "csa_publish_moe_mega_verify", "publish"),
    ("reindex", 24, "csa_reindex_moe_mega_verify", "reindex"),
    ("reuse_r1", 39, "csa_reuse_r1_moe_mega_verify", "reuse"),
)

PREFILL_ATTN_ARCHS = (
    ("swa_l0", 0, "swa_attn_mega_prefill_l0", "swa"),
    ("swa", 1, "swa_attn_mega_prefill", "swa"),
    ("full", 2, "csa_full_attn_mega_prefill", "full"),
    ("reuse_r2", 3, "csa_reuse_r2_attn_mega_prefill", "reuse"),
    ("publish", 20, "csa_publish_attn_mega_prefill", "publish"),
    ("reindex", 24, "csa_reindex_attn_mega_prefill", "reindex"),
    ("reuse_r1", 39, "csa_reuse_r1_attn_mega_prefill", "reuse"),
)

# Priority weight (higher = compile earlier for longest-job-first scheduling)
ARCH_PRIORITY = {
    ("prefill_moe_v2", "moe_v2_t16384"): 110,
    ("prefill_moe_v2", "moe_v2_t8192"): 105,
    ("prefill_moe_v2", "moe_v2_t4096"): 102,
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
    """Immutable descriptor for one compiled AOT mega-kernel template."""

    kind: str         # "verify", "prefill_attn", "prefill_moe", "prefill_moe_v2"
    arch: str         # archetype or "moe" / "moe_v2_t{4096,8192,16384}"
    layer: int        # representative layer id
    batch: int        # 2/4/8/16 for verify, 1 for prefill
    total_rows: int   # 8..128 for verify, 1024 for prefill_attn, 2048..16384 for prefill_moe*
    rank: int         # 0..3
    manifest_key: str
    rel_filename: str
    slot_cap: int     # compiled slots capacity (0 for swa/moe)
    allowed_deltas: tuple[int, ...]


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


def build_moe_v2_catalog(total_rows_list: tuple[int, ...] = PREFILL_MOE_V2_ROWS) -> list[TemplateSpec]:
    """Build DDR-accumulate Prefill MoE v2 specs for T=4096, T=8192, and/or T=16384 HYB(256+128)."""
    specs: list[TemplateSpec] = []
    for total_rows in total_rows_list:
        assert total_rows in PREFILL_MOE_V2_ROWS, f"Unsupported MoE v2 total_rows={total_rows}"
        for rank in range(4):
            specs.append(TemplateSpec(
                kind="prefill_moe_v2",
                arch=f"moe_v2_t{total_rows}",
                layer=0,
                batch=1,
                total_rows=total_rows,
                rank=rank,
                manifest_key=f"k=moe_mega_prefill_v2_r{rank}|T={total_rows}",
                rel_filename=f"prefill/moe_v2_t{total_rows}_r{rank}.axmodel",
                slot_cap=0,
                allowed_deltas=(0, 1),
            ))
    return specs


def build_template_catalog(catalog: str = "v4_116") -> list[TemplateSpec]:
    """Build AOT template catalog (v4_116, b2_smoke, v8_b16_140, all_256, moe_v2_*, all_268)."""
    moe_v2_map = {
        "moe_v2_t4096": (4096,),
        "moe_v2_t8192": (8192,),
        "moe_v2_t16384": (16384,),
        "moe_v2_all": PREFILL_MOE_V2_ROWS,
    }
    if catalog in moe_v2_map:
        return build_moe_v2_catalog(moe_v2_map[catalog])
    if catalog == "v8_b16_140":
        return build_v8_b16_catalog()

    specs: list[TemplateSpec] = []

    # 1. V4 Verify: B=2/4/8 x 7 archetypes x 4 ranks = 84 templates (backwards-compatible keys/paths)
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

    # 3. Prefill MoE T=2048: 4 ranks = 4 templates (local=512)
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
    if catalog in ("all_256", "all_268"):
        specs.extend(build_v8_b16_catalog())
        if catalog == "all_268":
            specs.extend(build_moe_v2_catalog(PREFILL_MOE_V2_ROWS))
        expected = 256 if catalog == "all_256" else 268
        assert len(specs) == expected, f"Expected {expected} {catalog} templates, got {len(specs)}"
        assert len({s.manifest_key for s in specs}) == expected
        assert len({s.rel_filename for s in specs}) == expected
        return specs
    raise ValueError(f"Unknown catalog: {catalog!r}")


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
            # 3D 2-block TP4 wqb/wob matching dsv41_weights.cpp (k_tile_size(1280,1024)=640, (2048,1024)=1024)
            w["wqb"], w["sqb"] = _make_empty_nvfp4(
                (2, heads_r * HEAD_DIM, Q_DIM // 4), (2, heads_r * HEAD_DIM, Q_DIM // 32)
            )
            w["wob"], w["sob"] = _make_empty_nvfp4(
                (2, HIDDEN_DIM, 8192 // 16), (2, HIDDEN_DIM, 8192 // 128)
            )
    else:
        # 2D replicated weights for Prefill (rep_weights_2d=true)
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
        # FULL & REINDEX use 3D wi [2, 4096, 320]; PUBLISH uses 2D wi [4096, 640]
        if mode in ("full", "reindex"):
            w["wi"], w["si"] = _make_empty_nvfp4(
                (2, IDX_HEADS * IDX_DIM, Q_DIM // 4), (2, IDX_HEADS * IDX_DIM, Q_DIM // 32)
            )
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


def _u32_addr() -> torch.Tensor:
    return torch.zeros((2,), dtype=torch.uint32)


def _build_prefill_moe_kwargs(spec: TemplateSpec, sig_base: int):
    """Build kwargs and kernel for Prefill MoE (T=2048 v1 or T=4096/8192/16384 v2)."""
    from ax_kernels.deepseek_v4_1_flash_c4.exchange import (
        CHIP_NUM,
        VERIFY4_FUSED_SIGNAL_NAMES,
        moe_exchange_stride_elems,
    )

    mw = _make_empty_moe_weights()
    local_rows = spec.total_rows // 4
    moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(local_rows, HIDDEN_DIM)
    partial_rows = spec.total_rows if spec.kind == "prefill_moe" else spec.total_rows + 1
    kw = {
        "moe_x": torch.empty((CHIP_NUM, moe_stride_bf16), dtype=torch.bfloat16),
        "moe_i32": torch.empty((CHIP_NUM, moe_stride_i32), dtype=torch.int32),
        "shared_gate_up": mw["shared_gate_up"],
        "shared_gate_up_scale": mw["shared_gate_up_scale"],
        "shared_down": mw["shared_down"],
        "shared_down_scale": mw["shared_down_scale"],
        "expert_gate_up": mw["expert_gate_up"],
        "expert_gate_up_scale": mw["expert_gate_up_scale"],
        "expert_down": mw["expert_down"],
        "expert_down_scale": mw["expert_down_scale"],
        "moe_partial": torch.empty((partial_rows, HIDDEN_DIM), dtype=torch.bfloat16),
        "sync_buf": torch.empty((CHIP_NUM, 16), dtype=torch.bfloat16),
        "rank": spec.rank,
        "local_rows": local_rows,
        "hidden": HIDDEN_DIM,
        "sig_base": sig_base,
        **_dsl_sigs(VERIFY4_FUSED_SIGNAL_NAMES),
    }
    if spec.kind == "prefill_moe":
        from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import moe_mega_prefill

        return moe_mega_prefill, kw
    if spec.total_rows in (4096, 8192):
        from models.deepseek_v4_1_flash.kernels.moe_prefill_v2_opt import moe_mega_prefill_v2_nonzero

        return moe_mega_prefill_v2_nonzero, kw
    if spec.total_rows == 16384:
        from models.deepseek_v4_1_flash.kernels.moe_prefill_v2_t16384 import moe_mega_prefill_v2_t16384_hyb

        return moe_mega_prefill_v2_t16384_hyb, kw
    raise ValueError(f"Unsupported prefill_moe_v2 total_rows={spec.total_rows}")


def _attach_verify_mode_kwargs(
    kw: dict[str, Any],
    spec: TemplateSpec,
    mode: str,
    ratio: int,
    a: dict[str, torch.Tensor],
    attn_stride_u8: int,
    chip_num: int,
) -> None:
    """Attach CSA/SWA mode-specific tensors to Verify kwargs dict in place."""
    batch = spec.batch
    req_rows = spec.total_rows // batch
    total_rows = spec.total_rows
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
            main_start_addr=_u32_addr(),
            main_scale_start_addr=_u32_addr(),
        )
    if mode in ("full", "publish", "reindex"):
        kw.update(
            index=torch.empty((1, IDX_DIM // 2), dtype=torch.uint8),
            index_scale=torch.empty((1, IDX_DIM // 32), dtype=torch.uint8),
            index_start_addr=_u32_addr(),
            index_scale_start_addr=_u32_addr(),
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
            attn_fp32=torch.empty((chip_num, attn_stride_u8 // 4), dtype=torch.float32),
        )
    elif mode == "publish":
        kw.update(
            wc=a["wc"], sc=a["sc"], nc=a["nc"],
            wk=a["wk"], sk=a["sk"], nk=a["nk"],
            ccos=torch.empty((total_rows, 32), dtype=torch.float32),
            csin=torch.empty((total_rows, 32), dtype=torch.float32),
            blocks=torch.empty((total_rows, BLOCK_CAP), dtype=torch.int32),
            block_cap=BLOCK_CAP,
            attn_fp32=torch.empty((chip_num, attn_stride_u8 // 4), dtype=torch.float32),
        )
    elif mode == "reindex":
        kw.update(
            blocks=torch.empty((total_rows, BLOCK_CAP), dtype=torch.int32),
            block_counts=torch.empty((total_rows,), dtype=torch.int32),
            attn_i32=torch.empty((chip_num, attn_stride_u8 // 4), dtype=torch.int32),
        )


def _common_attn_mhc_kwargs(
    m: int, total_rows: int, a: dict[str, torch.Tensor], mw: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """Build shared residual, attention weight, SWA cache, and mHC/router tensors."""
    return dict(
        residual=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
        residual_out=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
        a_hc=a["hc"], a_hc_scale=None, a_base=a["base"], a_gain=a["gain"], a_norm=a["norm"],
        wqa=a["wqa"], sqa=a["sqa"], nq=a["nq"],
        wkv=a["wkv"], skv=a["skv"], nkv=a["nkv"],
        wqb=a["wqb"], sqb=a["sqb"], woa=a["woa"], soa=a["soa"], wob=a["wob"], sob=a["sob"],
        sink=a["sink"],
        positions=torch.empty((total_rows,), dtype=torch.int32),
        cos=torch.empty((total_rows, 32), dtype=torch.float32),
        sin=torch.empty((total_rows, 32), dtype=torch.float32),
        swa=torch.empty((1, HEAD_DIM), dtype=torch.float8_e4m3fn),
        swa_scale=torch.empty((1, HEAD_DIM // 32), dtype=torch.uint8),
        swa_page_indices=torch.empty((total_rows, 128), dtype=torch.int32),
        swa_topk_lengths=torch.empty((total_rows,), dtype=torch.int32),
        swa_start_addr=_u32_addr(), swa_scale_start_addr=_u32_addr(),
        a_next_pre=torch.empty((m, 4), dtype=torch.float32),
        a_post=torch.empty((m, 4), dtype=torch.float32),
        a_comb=torch.empty((m, 4, 4), dtype=torch.float32),
        m_hc=mw["hc"], m_hc_scale=None, m_base=mw["base"], m_gain=mw["gain"], m_norm=mw["norm"],
        router=mw["router"], bias=mw["bias"],
        valid=torch.empty((total_rows,), dtype=torch.uint8),
        m_next_pre=torch.empty((m, 4), dtype=torch.float32),
        m_post=torch.empty((m, 4), dtype=torch.float32),
        m_comb=torch.empty((m, 4, 4), dtype=torch.float32),
    )


def _attach_prev_branch_kwargs(kw: dict[str, Any], arch: str, m: int) -> None:
    """Attach fused previous-layer residual-finish tensors for non-L0 layers."""
    if arch != "swa_l0":
        kw.update(
            incoming_pre=torch.empty((m, 4), dtype=torch.float32),
            prev_branch=torch.empty((m, HIDDEN_DIM), dtype=torch.bfloat16),
            prev_post=torch.empty((m, 4), dtype=torch.float32),
            prev_comb=torch.empty((m, 4, 4), dtype=torch.float32),
            prepared_out=torch.empty((m, 4, HIDDEN_DIM), dtype=torch.bfloat16),
        )


def _build_verify_kwargs(spec: TemplateSpec, mode: str, ratio: int, sig_base: int):
    """Build exact production Verify mega-kernel kwargs matching dsv41_mega_verify.cpp."""
    from ax_kernels.deepseek_v4_1_flash_c4.exchange import (
        CHIP_NUM,
        VERIFY4_FUSED_SIGNAL_NAMES,
        moe_exchange_stride_elems,
        verify_exchange_layout,
    )
    from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
        csa_full_moe_fused_verify,
        csa_publish_moe_mega_verify,
        csa_reindex_moe_mega_verify,
        csa_reuse_moe_mega_verify,
        swa_moe_mega_verify,
    )

    batch = spec.batch
    req_rows = spec.total_rows // batch
    assert req_rows in (4, 8) and batch * req_rows == spec.total_rows, (
        f"Invalid verify spec: batch={batch} total_rows={spec.total_rows}"
    )
    m, total_rows = spec.total_rows // 4, spec.total_rows
    a, mw = _make_empty_attn_weights(mode, verify=True), _make_empty_moe_weights()
    blk_cap = BLOCK_CAP if mode in ("publish", "reindex") else 0
    a_meta = {"mode": mode, "wkv": a["wkv"], "wqa": a["wqa"]}
    if mode in ("full", "publish", "reindex"):
        a_meta["wh"], a_meta["wi"] = a["wh"], a["wi"]
    _, attn_stride_u8 = verify_exchange_layout(
        a_meta, m, top_k=TOP_K if mode in ("full", "publish", "reindex") else 0, block_cap=blk_cap
    )
    moe_stride_bf16, moe_stride_i32 = moe_exchange_stride_elems(m, HIDDEN_DIM)

    kw = _common_attn_mhc_kwargs(m, total_rows, a, mw)
    kw.update(
        swa_out_cache_loc=torch.empty((total_rows,), dtype=torch.int32),
        shared_gate_up=mw["shared_gate_up"], shared_gate_up_scale=mw["shared_gate_up_scale"],
        shared_down=mw["shared_down"], shared_down_scale=mw["shared_down_scale"],
        expert_gate_up=mw["expert_gate_up"], expert_gate_up_scale=mw["expert_gate_up_scale"],
        expert_down=mw["expert_down"], expert_down_scale=mw["expert_down_scale"],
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
    _attach_prev_branch_kwargs(kw, spec.arch, m)
    _attach_verify_mode_kwargs(kw, spec, mode, ratio, a, attn_stride_u8, CHIP_NUM)
    kernel = {
        "swa": swa_moe_mega_verify,
        "full": csa_full_moe_fused_verify,
        "reuse": csa_reuse_moe_mega_verify,
        "publish": csa_publish_moe_mega_verify,
        "reindex": csa_reindex_moe_mega_verify,
    }[mode]
    return kernel, kw


def _attach_prefill_attn_mode_kwargs(
    kw: dict[str, Any],
    spec: TemplateSpec,
    mode: str,
    ratio: int,
    a: dict[str, torch.Tensor],
    attn_stride_u8: int,
    chip_num: int,
) -> None:
    """Attach CSA/SWA mode-specific tensors to Prefill Attn kwargs dict in place."""
    m = PREFILL_ATTN_LOCAL_ROWS
    total_rows = PREFILL_ATTN_TOTAL_ROWS
    if mode != "swa":
        main_t = torch.empty((1, HEAD_DIM // 2), dtype=torch.uint8)
        if mode in ("reuse", "reindex"):
            main_t = main_t.view(torch.float4_e2m1fn_x2)
        kw.update(
            slots=torch.empty((spec.slot_cap,), dtype=torch.int32),
            main=main_t,
            main_scale=torch.empty((1, HEAD_DIM // 16), dtype=torch.float8_e4m3fn),
            valid_lengths=torch.empty((total_rows,), dtype=torch.int32),
            selected=torch.empty((m, TOP_K), dtype=torch.int32),
            main_start_addr=_u32_addr(),
            main_scale_start_addr=_u32_addr(),
        )
    if mode == "reuse":
        kw["ratio"] = ratio
    if mode in ("full", "publish", "reindex"):
        kw.update(
            wi=a["wi"], si=a["si"], wh=a["wh"], sh=a["sh"],
            index=torch.empty((1, IDX_DIM // 2), dtype=torch.uint8),
            index_scale=torch.empty((1, IDX_DIM // 32), dtype=torch.uint8),
            index_start_addr=_u32_addr(),
            index_scale_start_addr=_u32_addr(),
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
            attn_fp32=torch.empty((chip_num, attn_stride_u8 // 4), dtype=torch.float32),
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
            blocks=torch.empty((m, BLOCK_CAP), dtype=torch.int32),
        )
    elif mode == "reindex":
        kw["blocks"] = torch.empty((m, BLOCK_CAP), dtype=torch.int32)


def _build_prefill_attn_kwargs(spec: TemplateSpec, mode: str, ratio: int, sig_base: int):
    """Build exact production Prefill Attn mega-kernel kwargs matching dsv41_mega_prefill.cpp."""
    from ax_kernels.deepseek_v4_1_flash_c4.exchange import (
        CHIP_NUM,
        PREFILL_ATTN_SIGNAL_NAMES,
        prefill_attn_exchange_layout,
    )
    from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN
    from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
        csa_full_attn_mega_prefill,
        csa_publish_attn_mega_prefill,
        csa_reindex_attn_mega_prefill,
        csa_reuse_attn_mega_prefill,
        swa_attn_mega_prefill,
    )

    m = PREFILL_ATTN_LOCAL_ROWS
    total_rows = PREFILL_ATTN_TOTAL_ROWS
    a = _make_empty_attn_weights(mode, verify=False)
    mw = _make_empty_moe_weights()

    a_meta = {"mode": mode, "wkv": a["wkv"]}
    if mode in ("full", "publish"):
        a_meta["wk"] = a["wk"]
    _, attn_stride_u8 = prefill_attn_exchange_layout(a_meta, local_rows=m, parity=0)

    kw = _common_attn_mhc_kwargs(m, total_rows, a, mw)
    kw.update(
        swa_write_slots=torch.empty((total_rows,), dtype=torch.int32),
        latent=torch.empty((m, Q_DIM), dtype=torch.bfloat16),
        x_out=torch.empty((m, HIDDEN_DIM), dtype=torch.bfloat16),
        ids_out=torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.int32),
        probs_out=torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.float32),
        attn_u8=torch.empty((CHIP_NUM, attn_stride_u8), dtype=torch.uint8),
        rank=spec.rank,
        sig_val=sig_base,
        **_dsl_sigs(PREFILL_ATTN_SIGNAL_NAMES),
    )
    _attach_prev_branch_kwargs(kw, spec.arch, m)
    _attach_prefill_attn_mode_kwargs(kw, spec, mode, ratio, a, attn_stride_u8, CHIP_NUM)
    kernel = {
        "swa": swa_attn_mega_prefill,
        "full": csa_full_attn_mega_prefill,
        "reuse": csa_reuse_attn_mega_prefill,
        "publish": csa_publish_attn_mega_prefill,
        "reindex": csa_reindex_attn_mega_prefill,
    }[mode]
    return kernel, kw


def build_call_kwargs_and_kernel(spec: TemplateSpec, sig_base: int):
    """Build exact production call kwargs matching C++ dsv41_mega_{verify,prefill}.cpp."""
    if spec.kind in ("prefill_moe", "prefill_moe_v2"):
        return _build_prefill_moe_kwargs(spec, sig_base)

    from ax_kernels.deepseek_v4_1_flash_c4.layer import describe_layer

    layer_spec = describe_layer(spec.layer)
    if spec.kind == "verify":
        return _build_verify_kwargs(spec, layer_spec.mode, layer_spec.ratio, sig_base)
    if spec.kind == "prefill_attn":
        return _build_prefill_attn_kwargs(spec, layer_spec.mode, layer_spec.ratio, sig_base)
    raise ValueError(f"Unknown TemplateSpec kind: {spec.kind!r}")
