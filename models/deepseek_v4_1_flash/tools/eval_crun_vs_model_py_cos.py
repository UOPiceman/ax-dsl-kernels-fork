#!/usr/bin/env python3
"""Exact cosine similarity audit: AX8860 CRUN vs official DeepSeek-V4.1-Flash model.py.

Separates:
  1. End-to-end cosine similarity: CRUN (MXFP4) vs model.py (original FP8/BF16 + native FP4 weights)
  2. Pure CRUN arithmetic cosine similarity: CRUN (MXFP4) vs PyTorch FP32/BF16 ref on identical MXFP4 weights
  3. Optimization fidelity: optimized kernels vs baseline CRUN
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/axnn")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/ax-kernels")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/ax-dsl-kernels")

import axnn.dsl as ax
from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
from ax_kernels.deepseek_v4_1_flash_c4.cache import verification_buffers
from ax_kernels.deepseek_v4_1_flash_c4.tests.reference import unpack
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint, DEFAULT_CHECKPOINT, pack_mxfp4
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.tools.bench_r7_eu_opt_crun import make_inputs

MODEL_DIR = Path(DEFAULT_CHECKPOINT)
W_INDEX = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]


def load_raw(name: str) -> torch.Tensor:
    with safe_open(MODEL_DIR / W_INDEX[name], framework="pt") as f:
        return f.get_tensor(name)


def dequant_fp8_block(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Exact model.py block-32x32 FP8 dequantization -> float32."""
    sf = s.float().repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return w.float() * sf[: w.shape[0], : w.shape[1]]


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def eval_engram():
    print("\n=== 1. Engram (Layer 1, real FP8 wkv [25600, 6144]) ===", flush=True)
    r9 = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r9_out")
    res = {}
    for rows in (4, 8):
        jb = json.loads((r9 / f"engram_base_t{rows}.json").read_text())
        jo = json.loads((r9 / f"engram_opt_t{rows}.json").read_text())
        ob = torch.load(r9 / f"engram_base_t{rows}.pt", weights_only=True)
        oo = torch.load(r9 / f"engram_opt_t{rows}.pt", weights_only=True)
        c_ob = cos_sim(oo, ob)
        d_ob = (oo.float() - ob.float()).abs().max().item()
        res[f"engram_t{rows}"] = {
            "crun_opt_vs_model_py_fp8_cos": jo["cos_vs_fp32"],
            "crun_base_vs_model_py_fp8_cos": jb["cos_vs_fp32"],
            "crun_opt_vs_base_cos": round(c_ob, 6),
            "crun_opt_vs_base_max_diff": round(d_ob, 6),
        }
        print(f"  T={rows}: CRUN_opt vs model.py(FP8) cos={jo['cos_vs_fp32']:.6f} | opt vs base cos={c_ob:.6f} max_diff={d_ob:.6f}", flush=True)
    return res


def model_py_moe_rank0(layer: int, residual: torch.Tensor, incoming_pre: torch.Tensor, use_mxfp4_dense: bool) -> torch.Tensor:
    """Exact model.py MoE (rank=0: 96 local FP4 experts + TP4-sharded shared expert) on real weights."""
    prefix = f"layers.{layer}."
    norm_w = load_raw(prefix + "ffn_norm.weight").float()
    folded = (residual.float() * incoming_pre[:, :, None].float()).sum(dim=1).bfloat16()
    x = (folded.float() * (folded.float().square().mean(-1, keepdim=True) + 1e-20).rsqrt() * norm_w).bfloat16().float()

    # Router gate: original is BF16; c4 packs to MXFP4
    gate_w = load_raw(prefix + "ffn.gate.weight").float()
    if use_mxfp4_dense:
        gate_w = unpack(*pack_mxfp4(gate_w))
    bias = load_raw(prefix + "ffn.gate.bias").float()

    scores = F.softplus(x @ gate_w.T).sqrt()
    indices = (scores + bias).topk(6, dim=-1).indices
    probs = scores.gather(1, indices)
    probs = 1.5 * (probs / (probs.sum(dim=-1, keepdim=True) + 1e-20))

    # Shared expert TP4 rank=0 slice (w1/w3 split dim0 [0:576], w2 split dim1 [0:576])
    def load_dense(k: str, split_dim: int | None = None):
        w = dequant_fp8_block(load_raw(k + ".weight"), load_raw(k + ".scale"))
        if split_dim == 0:
            w = w[: w.shape[0] // 4]
        elif split_dim == 1:
            w = w[:, : w.shape[1] // 4]
        if use_mxfp4_dense:
            w = unpack(*pack_mxfp4(w))
        return w

    sw1 = load_dense(prefix + "ffn.shared_experts.w1", split_dim=0)
    sw3 = load_dense(prefix + "ffn.shared_experts.w3", split_dim=0)
    sw2 = load_dense(prefix + "ffn.shared_experts.w2", split_dim=1)

    def ffn(inp, w1, w3, w2, prob=None):
        g = (inp @ w1.T).bfloat16().float().clamp(max=10.0)
        u = (inp @ w3.T).bfloat16().float().clamp(-10.0, 10.0)
        mid = F.silu(g) * u
        if prob is not None:
            mid = mid * prob
        return (mid.bfloat16().float() @ w2.T).bfloat16()

    out = ffn(x, sw1, sw3, sw2, None).float()

    # Routed experts 0..95 (native MXFP4 in checkpoint!)
    active = torch.unique(indices[indices < 96]).tolist()
    for e in active:
        tok, slot = torch.where(indices == e)
        ep = prefix + f"ffn.experts.{e}."
        ew1 = unpack(load_raw(ep + "w1.weight").view(torch.float4_e2m1fn_x2), load_raw(ep + "w1.scale"))
        ew3 = unpack(load_raw(ep + "w3.weight").view(torch.float4_e2m1fn_x2), load_raw(ep + "w3.scale"))
        ew2 = unpack(load_raw(ep + "w2.weight").view(torch.float4_e2m1fn_x2), load_raw(ep + "w2.scale"))
        out[tok] += ffn(x[tok], ew1, ew3, ew2, probs[tok, slot, None]).float()
    return out.bfloat16()


def eval_moe():
    print("\n=== 2. MoE (Layer 2, real checkpoint: BF16 router + FP8 shared + 96 native FP4 experts) ===", flush=True)
    r8 = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r8_out")
    res = {}
    for case, rows, aff in [("moe_t20_base", 20, False), ("moe_t40_aff_base", 40, True)]:
        crun_out = torch.load(r8 / f"{case}.pt", weights_only=True)
        residual = make_inputs(rows, aff)
        pre = torch.zeros(rows, 4)
        pre[:, 0] = 1.0
        ref_orig = model_py_moe_rank0(2, residual, pre, use_mxfp4_dense=False)
        ref_mxfp4 = model_py_moe_rank0(2, residual, pre, use_mxfp4_dense=True)
        c_orig = cos_sim(crun_out, ref_orig)
        c_mx = cos_sim(crun_out, ref_mxfp4)
        res[case] = {
            "crun_vs_model_py_orig_cos": round(c_orig, 6),
            "crun_vs_mxfp4_ref_cos": round(c_mx, 6),
        }
        print(f"  {case}: CRUN vs model.py(orig FP8/BF16+FP4) cos={c_orig:.6f} | CRUN vs PyTorch(MXFP4) cos={c_mx:.6f}", flush=True)
        # Also check optional prune=0.85 if present
        p_case = case.replace("_base", "_p85")
        if (r8 / f"{p_case}.pt").is_file():
            p_out = torch.load(r8 / f"{p_case}.pt", weights_only=True)
            cp_orig = cos_sim(p_out, ref_orig)
            res[p_case] = {"crun_vs_model_py_orig_cos": round(cp_orig, 6)}
            print(f"  {p_case}: CRUN(prune=0.85) vs model.py(orig) cos={cp_orig:.6f}", flush=True)
    return res


def precompute_rope_cos_sin(seqlen: int, dim: int = 64, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(seqlen, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False):
    # x: [..., seqlen, ..., 64]
    x_f = x.float()
    x1 = x_f[..., 0::2]
    x2 = x_f[..., 1::2]
    s = -sin if inverse else sin
    y1 = x1 * cos - x2 * s
    y2 = x1 * s + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2).to(x.dtype)


def model_py_attn_l0_swa(residual: torch.Tensor, incoming_pre: torch.Tensor, use_mxfp4: bool) -> torch.Tensor:
    """Exact model.py Layer 0 SWA Attention forward (start_pos=0, T=4) on real checkpoint weights."""
    rows = residual.shape[0]
    prefix = "layers.0."
    norm_w = load_raw(prefix + "attn_norm.weight").float()
    folded = (residual.float() * incoming_pre[:, :, None].float()).sum(dim=1).bfloat16()
    x = (folded.float() * (folded.float().square().mean(-1, keepdim=True) + 1e-20).rsqrt() * norm_w).bfloat16().float()

    def load_w(k: str):
        w = dequant_fp8_block(load_raw(prefix + "attn." + k + ".weight"), load_raw(prefix + "attn." + k + ".scale"))
        if use_mxfp4:
            w = unpack(*pack_mxfp4(w))
        return w

    wqa = load_w("wq_a")
    wqb = load_w("wq_b")
    wkv = load_w("wkv")
    woa = load_w("wo_a")  # [8192, 4096] -> [8 groups, 1024, 4096]
    wob = load_w("wo_b")  # [5120, 8192]
    qn = load_raw(prefix + "attn.q_norm.weight").float()
    kvn = load_raw(prefix + "attn.kv_norm.weight").float()
    sink = load_raw(prefix + "attn.attn_sink").float()  # [64]

    cos, sin = precompute_rope_cos_sin(rows, 64, 10000.0)
    qr = (x @ wqa.T).bfloat16().float()
    qr = (qr * (qr.square().mean(-1, keepdim=True) + 1e-20).rsqrt() * qn).bfloat16().float()
    q = (qr @ wqb.T).bfloat16().reshape(rows, 64, 512)
    q[..., -64:] = apply_rope(q[..., -64:], cos[:, None, :], sin[:, None, :], inverse=False)

    kv = (x @ wkv.T).bfloat16().float()
    kv = (kv * (kv.square().mean(-1, keepdim=True) + 1e-20).rsqrt() * kvn).bfloat16()
    kv[..., -64:] = apply_rope(kv[..., -64:], cos, sin, inverse=False)
    # Match official model.py:708 act_quant(kv, fp8_block_size=32, e8m0, e4m3)
    from models.deepseek_v4_1_flash.kernels.weights_native import pack_mxfp8
    _kq, _ks = pack_mxfp8(kv.float())
    kv = (_kq.float() * _ks.float().repeat_interleave(32, dim=-1)).bfloat16()

    # Causal SWA attention with per-head sink logit
    scale = 512.0 ** -0.5
    qf = q.float()        # [T, 64, 512]
    kvf = kv.float()      # [T, 512]
    scores = torch.einsum("thd,sd->ths", qf, kvf) * scale  # [T, 64, T]
    causal = torch.triu(torch.full((rows, rows), float("-inf")), diagonal=1)
    scores = scores + causal[:, None, :]
    # Append per-head sink column
    logits = torch.cat([scores, sink[None, :, None].expand(rows, 64, 1)], dim=-1)
    probs = F.softmax(logits, dim=-1)[..., :-1]  # drop sink prob
    o = torch.einsum("ths,sd->thd", probs, kvf).bfloat16()
    o[..., -64:] = apply_rope(o[..., -64:], cos[:, None, :], sin[:, None, :], inverse=True)

    # Group-diagonal wo_a + wo_b
    og = o.float().reshape(rows, 8, 4096)
    woa_g = woa.reshape(8, 1024, 4096)
    oa = torch.einsum("tgd,grd->tgr", og, woa_g).reshape(rows, 8192).bfloat16().float()
    out = (oa @ wob.T).bfloat16()
    return out


def eval_attn_l0():
    print("\n=== 3. Attention (Layer 0 SWA, T=4, start_pos=0, real FP8 weights) ===", flush=True)
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(DEFAULT_CHECKPOINT)
    weights = ckpt.bind_layer(0, 0, branch="attention", verify=True)

    torch.manual_seed(42)
    rows = 4
    residual = (torch.randn((rows, 4, 5120), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    pre = torch.zeros(rows, 4)
    pre[:, 0] = 1.0
    next_pre = torch.empty_like(pre)
    state = cache_operands(0, 0, rows, random_history=False)
    scratch = verification_buffers(state, weights, main_rows=rows)

    dump_dir = Path("/tmp/r9_cos_l0")
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    runner = ax.builder(
        check=ax.Check.NO_CHECK,
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        dump_dsl_perf=False,
        dump_path=dump_dir,
    )(attention_opt.func)
    runner[4, 4](
        residual=residual,
        incoming_pre=pre,
        **weights,
        **state,
        **scratch,
        next_pre=next_pre,
        query_start=0,
        opt_prefetch_q_all_index=True,
        opt_shard_index=False,
        opt_share_verify_index=False,
    )
    shutil.rmtree(dump_dir, ignore_errors=True)
    crun_out = scratch["partial"].clone()

    ref_orig = model_py_attn_l0_swa(residual, pre, use_mxfp4=False)
    ref_mxfp4 = model_py_attn_l0_swa(residual, pre, use_mxfp4=True)
    c_orig = cos_sim(crun_out, ref_orig)
    c_mx = cos_sim(crun_out, ref_mxfp4)
    print(f"  L0 SWA T=4: CRUN vs model.py(orig FP8) cos={c_orig:.6f} | CRUN vs PyTorch(MXFP4) cos={c_mx:.6f}", flush=True)
    return {
        "attn_l0_swa_t4": {
            "crun_vs_model_py_orig_cos": round(c_orig, 6),
            "crun_vs_mxfp4_ref_cos": round(c_mx, 6),
        }
    }


def main():
    summary = {}
    summary.update(eval_engram())
    summary.update(eval_moe())
    summary.update(eval_attn_l0())
    out_path = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r9_out/crun_vs_model_py_cos.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
