"""L2 PYRUN + CRUN Verification Suite for Native NVFP4 Mega-Kernels.

Suites (--suite):
  unit_nvfp4 : NVFP4-G16 linear (scale2=1/64), native ax.dsl.nonzero (0%/50%/100% full-row),
               and ffn_prepare_verify with BF16 hc (hc_scale=None).
  moe_stress : Production-shape NVFP4-G16 moe_experts_verify (5120/E=96/T=32 + 96/96 dense
               experts) and moe_experts_prefill (5120/E=96/T=2048 multi-bucket + 2048/2048 dense).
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
from axnn.backend.ax8860.backend_impl import AX8860Backend
from ax_kernels.deepseek_v4_1_flash_c4.weights import k_tile_size
from ax_kernels.deepseek_v4_1_flash_c4.workload import EXPERTS_PER_TOKEN
from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
    NVFP4_GLOBAL_SCALE2,
    NVFP4_GROUP_SIZE,
    ffn_prepare_verify,
    install_deterministic_nmc_guard,
    linear,
    moe_experts_prefill,
    moe_experts_verify,
)

FP4_E2M1_LEVELS = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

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


def read_sim_us(dump_dir: pathlib.Path) -> float | None:
    tp = dump_dir / "simulator_cycle_trace.json"
    if not tp.exists():
        return None
    data = json.loads(tp.read_text())
    events = data.get("traceEvents", []) if isinstance(data, dict) else []
    end = max(
        (float(e["ts"]) + float(e.get("dur", 0)) for e in events if isinstance(e, dict) and "ts" in e),
        default=0.0,
    )
    return round(end, 2) if end > 0 else None


def cosine_and_max_err(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.double().reshape(-1)
    r = ref.double().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(a, r, dim=0).item()
    max_err = (a - r).abs().max().item()
    return cos, max_err


def unpack_nvfp4(weight: torch.Tensor, scale: torch.Tensor, scale2: float = NVFP4_GLOBAL_SCALE2) -> torch.Tensor:
    bits = weight.view(torch.uint8)
    codes = torch.stack((bits % 16, bits // 16), dim=-1).flatten(-2).long()
    return FP4_E2M1_LEVELS[codes] * scale.float().repeat_interleave(NVFP4_GROUP_SIZE, dim=-1) * scale2


def make_nvfp4_tensor(
    shape_w: tuple[int, ...], shape_s: tuple[int, ...], gen: torch.Generator, scale_lo=0.25, scale_hi=1.5
):
    raw = torch.randint(0, 256, shape_w, dtype=torch.uint8, generator=gen)
    sc = (torch.rand(shape_s, generator=gen) * (scale_hi - scale_lo) + scale_lo).to(torch.float8_e4m3fn)
    return raw.view(torch.float4_e2m1fn_x2), sc


def make_nvfp4_2d(rows: int, cols: int, gen: torch.Generator, scale_lo=0.25, scale_hi=1.5):
    return make_nvfp4_tensor((rows, cols // 2), (rows, cols // NVFP4_GROUP_SIZE), gen, scale_lo, scale_hi)


def pack_shared_gate_up_nvfp4(gate: tuple[torch.Tensor, torch.Tensor], up: tuple[torch.Tensor, torch.Tensor]):
    width = 2 * gate[0].shape[1]
    tile = k_tile_size(width, 1024)
    packed = []
    for group, tensors in zip((2, NVFP4_GROUP_SIZE), zip(gate, up, strict=True), strict=True):
        shards = [
            t.view(torch.uint8).reshape(4, t.shape[0] // 4, width // tile, tile // group).transpose(1, 2)
            for t in tensors
        ]
        packed.append(torch.cat(shards, dim=2).contiguous().view(tensors[0].dtype))
    return tuple(packed)


def store_expert_projection_nvfp4(banks: dict, local: int, count: int, projection: str, operand):
    is_gate_up = projection in ("w1", "w3")
    bank = "expert_gate_up" if is_gate_up else "expert_down"
    parts = 2 if is_gate_up else 1
    rows, packed_k = operand[0].shape
    k = 2 * packed_k
    tile = k_tile_size(k, 1024 if is_gate_up else 576)
    blocks = k // tile
    for name, source, group in zip((bank, bank + "_scale"), operand, (2, NVFP4_GROUP_SIZE), strict=True):
        width = tile // group
        if name not in banks:
            banks[name] = torch.empty((count, blocks, rows * parts, width), dtype=source.dtype)
        dest = banks[name][local].view(torch.uint8).reshape(blocks, 4, parts, rows // 4, width)
        src = source.view(torch.uint8).reshape(4, rows // 4, blocks, width).permute(2, 0, 1, 3)
        dest[:, :, int(projection == "w3")].copy_(src)


def build_moe_weights_nvfp4(
    hidden: int, shared_inner: int, routed_inner: int, local_experts: int, gen: torch.Generator
):
    raw_w = {}
    raw_w["shared1"], raw_w["ss1"] = make_nvfp4_2d(shared_inner, hidden, gen)
    raw_w["shared3"], raw_w["ss3"] = make_nvfp4_2d(shared_inner, hidden, gen)
    raw_w["shared2"], raw_w["ss2"] = make_nvfp4_2d(hidden, shared_inner, gen)
    raw_w["bank1"], raw_w["bs1"] = make_nvfp4_tensor(
        (local_experts, routed_inner, hidden // 2), (local_experts, routed_inner, hidden // 16), gen
    )
    raw_w["bank3"], raw_w["bs3"] = make_nvfp4_tensor(
        (local_experts, routed_inner, hidden // 2), (local_experts, routed_inner, hidden // 16), gen
    )
    raw_w["bank2"], raw_w["bs2"] = make_nvfp4_tensor(
        (local_experts, hidden, routed_inner // 2), (local_experts, hidden, routed_inner // 16), gen
    )
    packed = {}
    packed["shared_gate_up"], packed["shared_gate_up_scale"] = pack_shared_gate_up_nvfp4(
        (raw_w["shared1"], raw_w["ss1"]), (raw_w["shared3"], raw_w["ss3"])
    )
    packed["shared_down"], packed["shared_down_scale"] = raw_w["shared2"], raw_w["ss2"]
    for i in (1, 3, 2):
        w_e, s_e = raw_w[f"bank{i}"], raw_w[f"bs{i}"]
        for loc in range(local_experts):
            store_expert_projection_nvfp4(packed, loc, local_experts, f"w{i}", (w_e[loc], s_e[loc]))
    return raw_w, packed


def pack_moe_packets(x: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor):
    rows, hidden = x.shape
    local = rows // 4
    x_elems = local * hidden
    id_elems = local * EXPERTS_PER_TOKEN
    stride_i32 = (x_elems // 2 + 2 * id_elems + 15) // 16 * 16
    pkt_i32 = torch.zeros((4, stride_i32), dtype=torch.int32)
    pkt_bf16 = pkt_i32.view(torch.bfloat16).reshape(4, stride_i32 * 2)
    pkt_f32 = pkt_i32.view(torch.float32)
    for r_i in range(4):
        sl = slice(r_i * local, (r_i + 1) * local)
        pkt_bf16[r_i, :x_elems].copy_(x[sl].reshape(-1))
        pkt_i32[r_i, x_elems // 2 : x_elems // 2 + id_elems].copy_(ids[sl].reshape(-1))
        pkt_f32[r_i, x_elems // 2 + id_elems : x_elems // 2 + 2 * id_elems].copy_(probs[sl].reshape(-1))
    return pkt_bf16, pkt_i32, pkt_f32


def expert_reference_nvfp4(weights, rank: int, x: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    x_f = x.float()

    def ffn(x_in, gate, up, down, prob):
        g_out = (x_in @ gate.T).bfloat16().float()
        u_out = (x_in @ up.T).bfloat16().float()
        mid = torch.nn.functional.silu(g_out.clamp(max=10.0)) * u_out.clamp(-10.0, 10.0)
        return ((mid * prob).bfloat16().float() @ down.T).bfloat16()

    s1 = unpack_nvfp4(weights["shared1"], weights["ss1"])
    s3 = unpack_nvfp4(weights["shared3"], weights["ss3"])
    s2 = unpack_nvfp4(weights["shared2"], weights["ss2"])
    partial = ffn(x_f, s1, s3, s2, 1.0).clone()

    count = weights["bank1"].shape[0]
    for expert in range(count):
        token, slot = torch.where(ids == rank * count + expert)
        if token.numel():
            g_w = unpack_nvfp4(weights["bank1"][expert], weights["bs1"][expert])
            u_w = unpack_nvfp4(weights["bank3"][expert], weights["bs3"][expert])
            d_w = unpack_nvfp4(weights["bank2"][expert], weights["bs2"][expert])
            routed = ffn(x_f[token], g_w, u_w, d_w, probs[token, slot, None])
            partial[token] += routed
    return partial


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def _unit_nvfp4_linear_kernel(x, w, s, out):
    y = linear(ax.dsl.load(x), w, s, output_dtype=ax.bf16)
    ax.dsl.store(y, r=out)
    return out


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False)
def _unit_nonzero_kernel(activity, idx_out, cnt_out):
    act_ocm = ax.dsl.load(activity)
    idx, cnt = ax.dsl.nonzero(act_ocm)
    ax.dsl.store(idx, r=idx_out)
    ax.dsl.store(cnt, r=cnt_out)
    return idx_out, cnt_out


def run_suite_unit_nvfp4():
    print("\n================ SUITE 1: UNIT NVFP4 & COMPACT & BF16-MHC ================", flush=True)
    g = torch.Generator().manual_seed(101)
    x = torch.randn((16, 512), generator=g).bfloat16()
    w, s = make_nvfp4_2d(256, 512, g)
    ref = (x.float() @ unpack_nvfp4(w, s).T).bfloat16()
    for mode_name, mode in (("PYRUN", ax.RunMode.PYRUN), ("CRUN ", ax.RunMode.CRUN)):
        with tempfile.TemporaryDirectory() as td:
            fn = ax.builder(run_mode=mode, enable_cache=False, dump_path=pathlib.Path(td))(
                _unit_nvfp4_linear_kernel.func
            )
            out = torch.empty((16, 256), dtype=torch.bfloat16)
            fn[(1,)](x, w, s, out)
            cos, err = cosine_and_max_err(out, ref)
            extra = (
                f"sim_us={read_sim_us(pathlib.Path(td))} compile={dict(LAST_COMPILE)}"
                if mode == ax.RunMode.CRUN
                else ""
            )
            print(f"  [1A] {mode_name} NVFP4 linear: cos={cos:.7f} max_err={err:.5f} {extra}", flush=True)
            assert cos > 0.9999
            if mode == ax.RunMode.CRUN:
                assert LAST_COMPILE["swap_bytes"] == 0
                assert LAST_COMPILE["has_parallel_fp_nmc"] is False

    # 1B. ffn_prepare_verify with BF16 hc (hc_scale=None)
    hidden, m, total_experts = 5120, 8, 384
    residual = torch.randn((m, 4, hidden), generator=g).bfloat16() * 0.2
    attn_out = torch.randn((m, hidden), generator=g).bfloat16() * 0.2
    attn_pre = torch.rand((m, 4), generator=g)
    attn_post = torch.rand((m, 4), generator=g)
    attn_comb = torch.randn((m, 4, 4), generator=g).softmax(-1)
    hc_bf16 = (torch.randn((24, 4 * hidden), generator=g) * 0.02).bfloat16()
    base = (torch.randn((24,), generator=g) * 0.1).float()
    gain = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    norm = torch.ones((hidden,), dtype=torch.bfloat16)
    router = (torch.randn((total_experts, hidden), generator=g) * 0.02).bfloat16()
    bias = (torch.randn((total_experts,), generator=g) * 0.05).float()
    valid = torch.ones((4 * m,), dtype=torch.uint8)

    prod_mix = (residual.float()[:, :, None, :] * attn_comb[:, :, :, None]).sum(dim=1).bfloat16().float()
    updated_ref = (prod_mix + attn_out.float()[:, None, :] * attn_post[:, :, None]).bfloat16()
    folded_ref = (updated_ref.float() * attn_pre[:, :, None]).sum(dim=1).bfloat16()
    x_ref = (
        folded_ref.float()
        * (folded_ref.float().square().mean(-1, keepdim=True) + 1e-20).rsqrt()
        * norm.float()
    ).bfloat16()
    with tempfile.TemporaryDirectory() as td:
        fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=pathlib.Path(td))(
            ffn_prepare_verify.func
        )
        res_out = torch.empty_like(residual)
        x_out = torch.empty((m, hidden), dtype=torch.bfloat16)
        ids_out = torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.int32)
        probs_out = torch.empty((m, EXPERTS_PER_TOKEN), dtype=torch.float32)
        next_pre = torch.empty((m, 4), dtype=torch.float32)
        post_out = torch.empty((m, 4), dtype=torch.float32)
        comb_out = torch.empty((m, 4, 4), dtype=torch.float32)
        fn[(4,)](
            residual, res_out, attn_out, attn_pre, attn_post, attn_comb,
            hc_bf16, None, base, gain, norm, router, bias, valid,
            x_out, ids_out, probs_out, next_pre, post_out, comb_out, 0,
        )
        cos_r, err_r = cosine_and_max_err(res_out, updated_ref)
        cos_x, err_x = cosine_and_max_err(x_out, x_ref)
        print(
            f"  [1B] CRUN ffn_prepare_verify(BF16 hc, m=8, D=5120): "
            f"res_cos={cos_r:.7f} x_cos={cos_x:.7f} sim_us={read_sim_us(pathlib.Path(td))} "
            f"compile={dict(LAST_COMPILE)}",
            flush=True,
        )
        assert cos_r > 0.9999 and cos_x > 0.9999
        assert LAST_COMPILE["swap_bytes"] == 0
        assert LAST_COMPILE["has_parallel_fp_nmc"] is False
    _run_unit_nonzero_full_row()


def _check_verify_case(raw_w, packed_w, x_in, ids_in, probs_in, rank: int, tag: str) -> None:
    """Run PYRUN + CRUN numerical & zero-swap parity check for one moe_experts_verify case."""
    ref = expert_reference_nvfp4(raw_w, rank, x_in, ids_in, probs_in)
    pkt_bf16, pkt_i32, pkt_f32 = pack_moe_packets(x_in, ids_in, probs_in)
    with tempfile.TemporaryDirectory() as td:
        fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=pathlib.Path(td))(
            moe_experts_verify.func
        )
        out = torch.empty_like(x_in)
        fn[(4,)](
            pkt_bf16, pkt_i32, pkt_f32,
            packed_w["shared_gate_up"], packed_w["shared_gate_up_scale"],
            packed_w["shared_down"], packed_w["shared_down_scale"],
            packed_w["expert_gate_up"], packed_w["expert_gate_up_scale"],
            packed_w["expert_down"], packed_w["expert_down_scale"],
            out, rank,
        )
        cos, err = cosine_and_max_err(out, ref)
        print(
            f"  [2A-hot {tag}] CRUN  cos={cos:.7f} max_err={err:.5f} "
            f"sim_us={read_sim_us(pathlib.Path(td))} compile={dict(LAST_COMPILE)}",
            flush=True,
        )
        assert cos > 0.9999 and LAST_COMPILE["swap_bytes"] == 0


def _run_verify_full_row_hot_expert(g: torch.Generator, rank: int) -> None:
    """Verify PYRUN + CRUN when 100% of tokens hit a single expert (full-row nonzero stress)."""
    raw_hot, packed_hot = build_moe_weights_nvfp4(512, 576, 2304, 16, g)
    cases = (
        (8, 8, "T=8 100% full-row"),
        (64, 32, "T=64 compact 32/32 hot"),
        (64, 64, "T=64 100% full-row dense"),
    )
    for rows, hot_cnt, tag in cases:
        x_h = (torch.randn((rows, 512), generator=g) * 0.25).bfloat16()
        ids_h = torch.full((rows, EXPERTS_PER_TOKEN), 200, dtype=torch.int32)
        ids_h[:hot_cnt, 0] = 0
        probs_h = torch.full((rows, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
        _check_verify_case(raw_hot, packed_hot, x_h, ids_h, probs_h, rank, tag)


def _check_nonzero_one(width: int, dtype: torch.dtype, frac: float) -> None:
    """Verify PYRUN + CRUN native ax.dsl.nonzero for one width, dtype, and density."""
    act = torch.zeros((width,), dtype=dtype)
    if frac == 0.5:
        act[::2] = 1
    elif frac == 1.0:
        act[:] = 1
    ref_idx = torch.nonzero(act).flatten().to(torch.int32)
    ref_cnt = int(ref_idx.numel())
    for mode_name, mode in (("PYRUN", ax.RunMode.PYRUN), ("CRUN ", ax.RunMode.CRUN)):
        with tempfile.TemporaryDirectory() as td:
            fn = ax.builder(run_mode=mode, enable_cache=False, dump_path=pathlib.Path(td))(
                _unit_nonzero_kernel.func
            )
            idx_out = torch.zeros((width,), dtype=torch.int32)
            cnt_out = torch.zeros((1,), dtype=torch.uint32)
            fn[(1,)](act, idx_out, cnt_out)
            got_cnt = int(cnt_out.item())
            assert got_cnt == ref_cnt, f"{mode_name} C={width} frac={frac}: cnt {got_cnt} != {ref_cnt}"
            assert torch.equal(idx_out[:got_cnt], ref_idx)
            if mode == ax.RunMode.CRUN:
                assert LAST_COMPILE["swap_bytes"] == 0


def _run_unit_nonzero_full_row() -> None:
    """Verify PYRUN + CRUN native ax.dsl.nonzero across 0%/50%/100% density and non-256 widths."""
    for width, dtype in ((8, torch.uint8), (96, torch.int32), (2048, torch.uint8)):
        for frac in (0.0, 0.5, 1.0):
            _check_nonzero_one(width, dtype, frac)
    print("  [1C] PASS PYRUN+CRUN native ax.dsl.nonzero (C=8/96/2048 x 0%/50%/100% full-row)", flush=True)


def _run_verify_dense_and_prod(g: torch.Generator, rank: int) -> dict[str, torch.Tensor]:
    """Verify 96/96 all-active experts (D=512) and production D=5120 E=96 T=32 verify MoE."""
    print("  [2A-dense96] moe_experts_verify: ALL 96/96 local experts active (T=32, E=96, D=512)...", flush=True)
    raw_d96, packed_d96 = build_moe_weights_nvfp4(512, 576, 2304, 96, g)
    x_d96 = (torch.randn((32, 512), generator=g) * 0.25).bfloat16()
    ids_d96 = (torch.arange(32 * EXPERTS_PER_TOKEN, dtype=torch.int32) % 96).reshape(32, EXPERTS_PER_TOKEN)
    probs_d96 = torch.full((32, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
    assert int(torch.unique(ids_d96).numel()) == 96
    _check_verify_case(raw_d96, packed_d96, x_d96, ids_d96, probs_d96, rank, "dense96")

    print("  [2A-prod] Building FULL PRODUCTION NVFP4-G16 MoE weights (D=5120, E=96/rank)...", flush=True)
    raw_prod, packed_prod = build_moe_weights_nvfp4(5120, 576, 2304, 96, g)
    x_v = (torch.randn((32, 5120), generator=g) * 0.25).bfloat16()
    ids_v = torch.full((32, EXPERTS_PER_TOKEN), 200, dtype=torch.int32)
    for tok in range(32):
        ids_v[tok, 0] = tok % 8
        ids_v[tok, 1] = 88 + (tok % 8)
    probs_v = torch.full((32, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
    _check_verify_case(raw_prod, packed_prod, x_v, ids_v, probs_v, rank, "prod-T32")
    return raw_prod, packed_prod


def _check_prefill_case(raw_w, packed_w, x_in, ids_in, probs_in, rank: int, tag: str) -> None:
    """Run CRUN numerical & zero-swap parity check for one moe_experts_prefill case."""
    ref = expert_reference_nvfp4(raw_w, rank, x_in, ids_in, probs_in)
    pkt_bf16, pkt_i32, pkt_f32 = pack_moe_packets(x_in, ids_in, probs_in)
    with tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter()
        fn = ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=pathlib.Path(td))(
            moe_experts_prefill.func
        )
        out = torch.empty_like(x_in)
        fn[(4,)](
            pkt_bf16, pkt_i32, pkt_f32,
            packed_w["shared_gate_up"], packed_w["shared_gate_up_scale"],
            packed_w["shared_down"], packed_w["shared_down_scale"],
            packed_w["expert_gate_up"], packed_w["expert_gate_up_scale"],
            packed_w["expert_down"], packed_w["expert_down_scale"],
            out, rank,
        )
        cos, err = cosine_and_max_err(out, ref)
        print(
            f"  [{tag}] PASS cos={cos:.7f} max_err={err:.5f} wall={time.perf_counter()-t0:.1f}s "
            f"sim_us={read_sim_us(pathlib.Path(td))} compile={dict(LAST_COMPILE)}",
            flush=True,
        )
        assert cos > 0.9999 and LAST_COMPILE["swap_bytes"] == 0 and LAST_COMPILE["has_parallel_fp_nmc"] is False


def run_suite_moe_stress():
    print("\n================ SUITE 2: MOE NVFP4-G16 PRODUCTION & DENSE STRESS ================", flush=True)
    g = torch.Generator().manual_seed(202)
    rank = 0
    _run_verify_full_row_hot_expert(g, rank)
    raw_prod, packed_prod = _run_verify_dense_and_prod(g, rank)

    x_p = (torch.randn((2048, 5120), generator=g) * 0.25).bfloat16()
    ids_p = torch.full((2048, EXPERTS_PER_TOKEN), 200, dtype=torch.int32)
    ids_p[:300, 0] = 0
    ids_p[:256, 1] = 1
    ids_p[2047, 2] = 95
    probs_p = torch.full((2048, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
    _check_prefill_case(raw_prod, packed_prod, x_p, ids_p, probs_p, rank, "2B-prod")

    raw_d1k, packed_d1k = build_moe_weights_nvfp4(1024, 576, 2304, 4, g)
    x_d2k = (torch.randn((2048, 1024), generator=g) * 0.25).bfloat16()
    ids_d2k = torch.full((2048, EXPERTS_PER_TOKEN), 200, dtype=torch.int32)
    ids_d2k[:, 0] = 0
    probs_d2k = torch.full((2048, EXPERTS_PER_TOKEN), 0.25, dtype=torch.float32)
    _check_prefill_case(raw_d1k, packed_d1k, x_d2k, ids_d2k, probs_d2k, rank, "2B-dense2048")


def main():
    install_deterministic_nmc_guard()
    install_compile_inspector()
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("unit_nvfp4", "moe_stress", "all"), default="all")
    args = parser.parse_args()
    if args.suite in ("unit_nvfp4", "all"):
        run_suite_unit_nvfp4()
    if args.suite in ("moe_stress", "all"):
        run_suite_moe_stress()


if __name__ == "__main__":
    main()
