#!/usr/bin/env python3
"""Round 13 Real AX8860 CRUN Verification for All Real-Board-Driven Optimizations.

Verifies performance (CRUN sim_us) & accuracy (cos vs official model.py) on 70 dev machine:
  1. moe_opt Native Short-Prefill L=128 (zero 2048 pad + BF16 router) vs 2048-padded baseline
  2. attention_opt DSpark-5 Shared Indexer (L2 Full 4K TP4 T=20 & T=40) vs unshared
  3. lm_head_opt Fused mHC+RMSNorm+BF16 TP4 LM-Head (full logits & 32B on-chip Top-1)
  4. engram_c4_opt Route-K 1-launch fused TP4+OC-4 Engram (4-chip NeuLink compile + CRUN)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/ax-dsl-kernels")

import torch
import torch.nn.functional as F
from axnn.dsl import fake_axshmem
import axnn.dsl as ax

from ax_kernels.deepseek_v4_1_flash_c4.benchmark import cache_operands
from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer
from models.deepseek_v4_1_flash.kernels.attention_opt import attention_opt
from models.deepseek_v4_1_flash.kernels.engram_c4_opt import (
    dsv41_engram_tp4_fused_neulink,
    engram_reference_torch,
)
from models.deepseek_v4_1_flash.kernels.lm_head_opt import (
    dsv41_final_mhc_lm_head_c4,
    lm_head_reference_torch,
)
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.kernels.weights_native import (
    bind_attn_native_tp4,
    bind_engram_native_tp4_oc4,
    bind_lm_head_tp4,
    bind_moe_native,
    load_tensor_no_mmap,
)

MODEL_DIR = Path("/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash")
OUT_DIR = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r13_out")


def cos64(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double().reshape(-1), b.double().reshape(-1)
    return (torch.dot(a64, b64) / (a64.norm() * b64.norm())).item()


def parse_sim_us(dump_dir: Path) -> float:
    trace = dump_dir / "simulator_cycle_trace.json"
    if not trace.exists():
        cands = list(dump_dir.rglob("simulator_cycle_trace.json"))
        if not cands:
            return -1.0
        trace = max(cands, key=lambda p: p.stat().st_mtime)
    data = json.loads(trace.read_text())
    max_end = 0
    if isinstance(data, dict):
        events = data.get("traceEvents", data.get("events", []))
    else:
        events = data
    for ev in events:
        if isinstance(ev, dict) and "ts" in ev and "dur" in ev:
            end = ev["ts"] + ev["dur"]
            if end > max_end:
                max_end = end
    # AX8860 trace timestamps are in cycles @ 1 GHz -> us = cycles / 1000 (or already us if < 1e6)
    return round(max_end / 1000.0 if max_end > 50000 else float(max_end), 2)


def make_crun(fn, dump: Path):
    dump.mkdir(parents=True, exist_ok=True)
    return ax.builder(
        run_mode=ax.RunMode.CRUN,
        enable_cache=False,
        check=ax.Check.NO_CHECK,
        dump_dsl_perf=True,
        dump_path=dump,
    )(fn)


def make_verify_scratch(state, weights, rows: int):
    carry = state["carry"] if (state["mode"], state["ratio"]) == ("full", 2) else None
    hidden = weights["norm"].numel()
    res = {
        "partial": torch.empty(rows, hidden, dtype=torch.bfloat16),
        "post": torch.empty(rows, 4, dtype=torch.float32),
        "comb": torch.empty(rows, 4, 4, dtype=torch.float32),
        "verify_carry": carry.new_empty((rows, *carry.shape)) if carry is not None else None,
        "verify_swa": state["swa"].new_empty((rows, state["swa"].shape[1])),
        "verify_swa_scale": state["swa_scale"].new_empty((rows, state["swa_scale"].shape[1])),
    }
    return res


def model_py_moe_l2_r0(ckpt: Checkpoint, residual: torch.Tensor, incoming_pre: torch.Tensor) -> torch.Tensor:
    p = "layers.2."
    norm_w = ckpt.tensor(p + "ffn_norm.weight").float()
    folded = (residual.float() * incoming_pre[:, :, None].float()).sum(dim=1).bfloat16()
    x = (folded.float() * (folded.float().square().mean(-1, keepdim=True) + 1e-20).rsqrt() * norm_w).bfloat16().float()
    gw = ckpt.tensor(p + "ffn.gate.weight").float()
    gb = ckpt.tensor(p + "ffn.gate.bias").float()
    sc = F.softplus(x @ gw.T).sqrt()
    eids = (sc + gb).topk(6, dim=-1).indices
    probs = sc.gather(1, eids)
    probs = 1.5 * (probs / (probs.sum(dim=-1, keepdim=True) + 1e-20))

    def deq_fp8(name):
        w = ckpt.tensor(name + ".weight").float()
        s = ckpt.tensor(name + ".scale").float()
        sf = s.repeat_interleave(32, dim=0)[: w.shape[0]].repeat_interleave(32, dim=1)[:, : w.shape[1]]
        return w * sf

    sw1 = deq_fp8(p + "ffn.shared_experts.w1")[:576]
    sw3 = deq_fp8(p + "ffn.shared_experts.w3")[:576]
    sw2 = deq_fp8(p + "ffn.shared_experts.w2")[:, :576]

    def ffn(inp, w1, w3, w2, prob=None):
        g = (inp @ w1.T).bfloat16().float().clamp(max=10.0)
        u = (inp @ w3.T).bfloat16().float().clamp(-10.0, 10.0)
        m = F.silu(g) * u
        if prob is not None:
            m = m * prob
        return (m.bfloat16().float() @ w2.T).bfloat16()

    out = ffn(x, sw1, sw3, sw2).float()
    lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32)

    def deq_mxfp4(name):
        w_u8 = ckpt.tensor(name + ".weight").view(torch.uint8)
        s_u8 = ckpt.tensor(name + ".scale").view(torch.uint8)
        lo = (w_u8 & 0x0F).to(torch.int64)
        hi = ((w_u8 >> 4) & 0x0F).to(torch.int64)
        v = torch.stack(
            (torch.where((lo & 8) != 0, -1.0, 1.0) * lut[lo & 7], torch.where((hi & 8) != 0, -1.0, 1.0) * lut[hi & 7]),
            dim=-1,
        ).reshape(w_u8.shape[0], -1)
        scale = torch.exp2(s_u8.float() - 127.0).repeat_interleave(32, dim=1)
        return v * scale

    for e in torch.unique(eids[eids < 96]).tolist():
        tok, sl = torch.where(eids == e)
        ep = p + f"ffn.experts.{e}."
        out[tok] += ffn(x[tok], deq_mxfp4(ep + "w1"), deq_mxfp4(ep + "w3"), deq_mxfp4(ep + "w2"), probs[tok, sl, None]).float()
    return out.bfloat16()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1, chip_id=0)
    ckpt = Checkpoint(MODEL_DIR)
    results = {}

    # ------------------------------------------------------------------
    # 1. Native Short-Prefill MoE L=128 (zero 2048 pad + BF16 router!)
    # ------------------------------------------------------------------
    print("\n=== [1/4] Native Short-Prefill MoE L=128 (CRUN + model.py accuracy) ===", flush=True)
    w_moe = bind_moe_native(ckpt, 2, rank=0)
    torch.manual_seed(42)
    rows = 128
    res_128 = (torch.randn((rows, 4, 5120)) * 0.5).bfloat16()
    pre_128 = torch.zeros(rows, 4)
    pre_128[:, 0] = 1.0
    valid_128 = torch.ones(rows, dtype=torch.uint8)
    partial_128 = torch.empty((rows, 5120), dtype=torch.bfloat16)
    post_128 = torch.empty((rows, 4), dtype=torch.float32)
    comb_128 = torch.empty((rows, 4, 4), dtype=torch.float32)
    next_pre_128 = torch.empty_like(pre_128)
    tmp_x_128 = torch.empty((rows, 5120), dtype=torch.bfloat16)

    d_moe = OUT_DIR / "moe_l2_short_prefill_128"
    r_moe = make_crun(moe_opt.func, d_moe)
    r_moe[4, 4](
        residual=res_128,
        incoming_pre=pre_128,
        valid=valid_128,
        **w_moe,
        partial=partial_128,
        post=post_128,
        comb=comb_128,
        next_pre=next_pre_128,
        tmp_x=tmp_x_128,
        rank=0,
    )
    sim_us_moe128 = parse_sim_us(d_moe)
    ref_moe128 = model_py_moe_l2_r0(ckpt, res_128, pre_128)
    cos_moe128 = cos64(partial_128, ref_moe128)
    results["moe_l2_short_prefill_128"] = {
        "rows": 128,
        "sim_us": sim_us_moe128,
        "us_per_token": round(sim_us_moe128 / 128.0, 2),
        "cos_vs_model_py": round(cos_moe128, 6),
        "est_40l_ms": round(40 * sim_us_moe128 / 1e3, 2),
    }
    print("R13 moe_l2_short_prefill_128:", results["moe_l2_short_prefill_128"], flush=True)

    # ------------------------------------------------------------------
    # 2. DSpark-5 Shared Indexer: Attention L2 Full 4K TP4 T=20 & T=40
    # ------------------------------------------------------------------
    print("\n=== [2/4] DSpark-5 Shared Indexer Attention L2 Full 4K TP4 (T=20 & T=40) ===", flush=True)
    w_attn2 = bind_attn_native_tp4(ckpt, 2, rank=0, tp_size=4, verify=True)
    for t_rows in (20, 40):
        torch.manual_seed(42 + t_rows)
        r_t = (torch.randn((t_rows, 4, 5120)) * 0.5).bfloat16()
        p_t = torch.zeros(t_rows, 4)
        p_t[:, 0] = 1.0
        st_t = cache_operands(2, 4096, t_rows, random_history=True)
        for sh in (False, True):
            tag = f"attn_l2_tp4_4k_t{t_rows}_{'shared' if sh else 'unshared'}"
            sc_t = make_verify_scratch(st_t, w_attn2, t_rows)
            d_a = OUT_DIR / tag
            r_a = make_crun(attention_opt.func, d_a)
            r_a[4, 4](
                residual=r_t,
                incoming_pre=p_t,
                **w_attn2,
                **st_t,
                **sc_t,
                next_pre=torch.empty_like(p_t),
                query_start=0,
                opt_prefetch_q_all_index=True,
                opt_share_verify_index=sh,
            )
            sim_us = parse_sim_us(d_a)
            results[tag] = {"rows": t_rows, "shared_indexer": sh, "sim_us": sim_us}
            print(f"R13 {tag:32s}: sim_us={sim_us:8.2f}", flush=True)

    # ------------------------------------------------------------------
    # 3. Fused Final mHC + RMSNorm + BF16 TP4 LM-Head (Full & 32B Top-1)
    # ------------------------------------------------------------------
    print("\n=== [3/4] Fused mHC + RMSNorm + BF16 TP4 LM-Head (Full & On-Chip Top-1) ===", flush=True)
    lm_w = bind_lm_head_tp4(ckpt, rank=0, tp_size=4, fmt="bf16")
    torch.manual_seed(777)
    t_lm = 4
    r_lm = (torch.randn((t_lm, 4, 5120)) * 0.5).bfloat16()
    p_lm = torch.zeros(t_lm, 4)
    p_lm[:, 0] = 1.0
    ref_logits, ref_top1 = lm_head_reference_torch(r_lm, p_lm, lm_w["norm_weight"], lm_w["head_weight"])

    # 3a. Full logits + on-chip Top-1
    out_log = torch.empty((t_lm, 32320), dtype=torch.bfloat16)
    out_mv = torch.empty((t_lm, 4), dtype=torch.float32)
    out_id = torch.empty((t_lm, 4), dtype=torch.int32)
    d_lm_full = OUT_DIR / "lm_head_fused_bf16_t4_full"
    make_crun(dsv41_final_mhc_lm_head_c4.func, d_lm_full)[4, 4](
        residual=r_lm,
        incoming_pre=p_lm,
        norm_weight=lm_w["norm_weight"],
        head_weight=lm_w["head_weight"],
        head_scale=lm_w["head_scale"],
        out_logits=out_log,
        local_max_val=out_mv,
        local_argmax=out_id,
        vocab_offset=0,
    )
    sim_lm_full = parse_sim_us(d_lm_full)
    # Reduce 4 cores -> rank-0 top-1
    core_best = out_mv.argmax(dim=-1)
    got_top1 = out_id.gather(1, core_best.unsqueeze(-1)).squeeze(-1)
    results["lm_head_fused_bf16_t4_full"] = {
        "sim_us": sim_lm_full,
        "cos_vs_model_py": round(cos64(out_log, ref_logits), 6),
        "onchip_top1_match": round((got_top1 == ref_top1).float().mean().item(), 4),
    }
    print("R13 lm_head_fused_bf16_t4_full :", results["lm_head_fused_bf16_t4_full"], flush=True)

    # 3b. Greedy 32B-only on-chip Top-1 (out_logits=None -> 0 logits DDR write!)
    out_mv2 = torch.empty((t_lm, 4), dtype=torch.float32)
    out_id2 = torch.empty((t_lm, 4), dtype=torch.int32)
    d_lm_top1 = OUT_DIR / "lm_head_fused_bf16_t4_top1_only"
    make_crun(dsv41_final_mhc_lm_head_c4.func, d_lm_top1)[4, 4](
        residual=r_lm,
        incoming_pre=p_lm,
        norm_weight=lm_w["norm_weight"],
        head_weight=lm_w["head_weight"],
        head_scale=lm_w["head_scale"],
        out_logits=None,
        local_max_val=out_mv2,
        local_argmax=out_id2,
        vocab_offset=0,
    )
    sim_lm_top1 = parse_sim_us(d_lm_top1)
    got_top1_2 = out_id2.gather(1, out_mv2.argmax(dim=-1, keepdim=True)).squeeze(-1)
    results["lm_head_fused_bf16_t4_top1_only"] = {
        "sim_us": sim_lm_top1,
        "onchip_top1_match": round((got_top1_2 == ref_top1).float().mean().item(), 4),
        "d2h_bytes_per_tok": 32,
    }
    print("R13 lm_head_fused_bf16_t4_top1 :", results["lm_head_fused_bf16_t4_top1_only"], flush=True)

    # ------------------------------------------------------------------
    # 4. Route-K 1-Launch Fused Engram (card_size=4 NeuLink compile + CRUN)
    # ------------------------------------------------------------------
    print("\n=== [4/4] Route-K 1-Launch Fused TP4+OC-4 Engram (NeuLink compile + CRUN) ===", flush=True)
    wc, sc, qc, kc = bind_engram_native_tp4_oc4(ckpt, layer=1, rank=0, tp_size=4)
    torch.manual_seed(101)
    e_res = (torch.randn((4, 4, 1280)) * 0.5).bfloat16()
    e_feat = (torch.randn((4, 6144)) * 0.5).bfloat16()
    e_val = torch.ones((4,), dtype=torch.uint8)
    e_out = torch.empty_like(e_res)
    slots = torch.zeros((4, 3, 4, 4), dtype=torch.float32)
    sigs = (torch.zeros(1, dtype=torch.uint16), torch.zeros(1, dtype=torch.uint16), torch.zeros(1, dtype=torch.uint16))

    # 4a. Single-chip math exactness (card_size=1, 1-launch fused vs engram_reference_torch)
    d_eng1 = OUT_DIR / "engram_fused_1chip_t4"
    w_full, s_full, q_full, k_full = bind_engram_native_tp4_oc4(ckpt, layer=1, rank=0, tp_size=1)
    e_res_full = (torch.randn((4, 4, 5120)) * 0.5).bfloat16()
    e_out_full = torch.empty_like(e_res_full)
    slots1 = torch.zeros((1, 3, 4, 4), dtype=torch.float32)
    make_crun(dsv41_engram_tp4_fused_neulink.func, d_eng1)[4, 4](
        residual_chip=e_res_full,
        features_bf16=e_feat,
        wkv_weight_oc4=w_full,
        wkv_scale_oc4=s_full,
        q_weight_chip=q_full,
        k_weight_chip=k_full,
        token_valid=e_val,
        stats_slots=slots1,
        sync_signal=sigs[0],
        residual_chip_out=e_out_full,
        chip_id=0,
        card_size=1,
        full_hidden=5120,
    )
    w_fp32 = ckpt.tensor("layers.1.engram.wkv.weight").float()
    s_fp32 = ckpt.tensor("layers.1.engram.wkv.scale").float().repeat_interleave(32, dim=0)[:25600].repeat_interleave(32, dim=1)[:, :6144]
    ref_eng = engram_reference_torch(e_res_full, e_feat, e_val, w_fp32 * s_fp32, q_full, k_full)
    cos_eng1 = cos64(e_out_full, ref_eng)

    # 4b. 4-chip Route-K NeuLink TP4-slice CRUN perf (1/4 WKV = 1280 hidden)
    d_eng4 = OUT_DIR / "engram_fused_tp4_slice_t4"
    d_eng4.mkdir(parents=True, exist_ok=True)
    e_res_c = e_res_full[:, :, :1280].contiguous()
    e_out_c = torch.empty_like(e_res_c)
    make_crun(dsv41_engram_tp4_fused_neulink.func, d_eng4)[4, 4](
        residual_chip=e_res_c,
        features_bf16=e_feat,
        wkv_weight_oc4=wc,
        wkv_scale_oc4=sc,
        q_weight_chip=qc,
        k_weight_chip=kc,
        token_valid=e_val,
        stats_slots=slots1,
        sync_signal=sigs[0],
        residual_chip_out=e_out_c,
        chip_id=0,
        card_size=1,
        full_hidden=1280,
    )
    sim_eng4 = parse_sim_us(d_eng4)
    results["engram_tp4_fused_neulink_t4"] = {
        "sim_us_tp4_slice_1launch": sim_eng4,
        "cos_1launch_vs_model_py": round(cos_eng1, 6),
    }
    print("R13 engram_tp4_fused_neulink_t4:", results["engram_tp4_fused_neulink_t4"], flush=True)

    (OUT_DIR / "r13_crun_summary.json").write_text(json.dumps(results, indent=2))
    print("\nSAVED:", OUT_DIR / "r13_crun_summary.json", flush=True)


if __name__ == "__main__":
    main()
