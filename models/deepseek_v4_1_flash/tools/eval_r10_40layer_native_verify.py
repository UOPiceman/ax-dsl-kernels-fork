#!/usr/bin/env python3
"""Stage 1 (Teacher-Forcing ALL 40 Layers, target >0.9999) + Stage 2 (40-Layer Cumulative + Logits)
for Native-Precision deployment (MXFP8 Dense/Attn/Shared + BF16/FP32 Vec/Router/hc + MXFP4 Experts)
vs official DeepSeek-V4.1-Flash `inference/model.py`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/npu-codebase/ax-kernels")
sys.path.insert(0, "/data/zhangbing/workspace/codex_debug/ax-dsl-kernels")

from models.deepseek_v4_1_flash.kernels.weights_native import pack_mxfp8
from models.deepseek_v4_1_flash.tools.eval_40layer_cumulative_acc import (
    CFG,
    COMPRESS_RATIOS,
    KV_SOURCES,
    MODEL_DIR,
    W_MAP,
    apply_rope,
    dequant_fp8,
    fp4_act_quant_e4m3,
    hc_mixes,
    hc_post,
    hc_pre,
    load_raw,
    precompute_rope,
    rmsnorm,
    unpack_fast,
)

torch.set_num_threads(8)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double().reshape(-1), b.double().reshape(-1)
    return (torch.dot(a64, b64) / (a64.norm() * b64.norm())).item()


def q_mxfp8_roundtrip(mat_fp32: torch.Tensor) -> torch.Tensor:
    q, s = pack_mxfp8(mat_fp32)
    return q.float() * s.float().repeat_interleave(32, dim=-1)


def main():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    prompt = "DeepSeek-V4.1 Flash 是一款稀疏混合专家大模型，请证明勾股定理并给出 Python 代码。"
    ids = tok.encode(prompt).ids[:16]
    S = len(ids)

    with safe_open(MODEL_DIR / W_MAP["embed.weight"], framework="pt") as f:
        emb_slice = f.get_slice("embed.weight")
        h_init = torch.stack([emb_slice[i] for i in ids], dim=0).bfloat16()

    h_orig = h_init.unsqueeze(1).repeat(1, 4, 1).contiguous()
    h_cum = h_orig.clone()
    pre_orig = torch.zeros(S, 4, dtype=torch.float32)
    pre_orig[:, 0] = 1.0
    pre_cum = pre_orig.clone()

    cos_main, sin_main = precompute_rope(S, 64, float(CFG["rope_theta"]))
    cos_comp, sin_comp = precompute_rope(S, 64, float(CFG["compress_rope_theta"]))
    comp_orig = None
    comp_cum = None

    layer_rows = []
    t0 = time.perf_counter()

    for layer in range(40):
        tl = time.perf_counter()
        p = f"layers.{layer}."
        ratio = COMPRESS_RATIOS[layer]
        is_kv_src = layer in KV_SOURCES

        # Official checkpoint weights (dense/attn/shared are ALREADY native FP8_E4M3 + E8M0 -> 0 re-quant!)
        wqa = dequant_fp8(p + "attn.wq_a")
        wqb = dequant_fp8(p + "attn.wq_b")
        wkv = dequant_fp8(p + "attn.wkv")
        woa = dequant_fp8(p + "attn.wo_a")
        wob = dequant_fp8(p + "attn.wo_b")
        qn = load_raw(p + "attn.q_norm.weight").float()
        kvn = load_raw(p + "attn.kv_norm.weight").float()
        an = load_raw(p + "attn_norm.weight").float()
        sink_orig = load_raw(p + "attn.attn_sink").float()
        sink_nat = sink_orig  # Exact checkpoint FP32 sink via _sparse_context_fp32 in attention_opt.py

        hc_a_fn_orig = load_raw(p + "hc_attn_fn").float()
        hc_a_fn_nat = hc_a_fn_orig.bfloat16().float()  # BF16 hc_attn_fn on AX8860
        hc_a_b = load_raw(p + "hc_attn_base").float()
        hc_a_s = load_raw(p + "hc_attn_scale").float()

        wc = wg = nc = None
        if is_kv_src:
            wc = dequant_fp8(p + "attn.compressor.wkv")
            nc = load_raw(p + "attn.compressor.norm.weight").float()
            if ratio > 1:
                wg = dequant_fp8(p + "attn.compressor.wgate")

        def run_attn(h_in, pre_in, comp_in, is_native: bool):
            a_pre, a_post, a_comb = hc_mixes(h_in, hc_a_fn_nat if is_native else hc_a_fn_orig, hc_a_s, hc_a_b)
            x = rmsnorm(hc_pre(h_in, pre_in), an).float()
            qr = rmsnorm((x @ wqa.T).bfloat16(), qn).float()
            q = (qr @ wqb.T).bfloat16().reshape(S, 64, 512)
            q[..., -64:] = apply_rope(q[..., -64:], cos_main[:, None, :], sin_main[:, None, :], False)
            kv_win = rmsnorm((x @ wkv.T).bfloat16(), kvn)
            kv_win[..., -64:] = apply_rope(kv_win[..., -64:], cos_main, sin_main, False)
            kv_win = q_mxfp8_roundtrip(kv_win).bfloat16()  # Exact model.py:708 & AX8860 encode_swa FP8

            comp_out = comp_in
            if is_kv_src:
                if ratio == 1:
                    lat = rmsnorm((x @ wc.T).bfloat16(), nc)
                    lat[..., -64:] = apply_rope(lat[..., -64:], cos_comp, sin_comp, False)
                else:
                    cut = S - (S % ratio)
                    ckv = (x[:cut] @ wc.T).reshape(-1, ratio, 512)
                    csc = (x[:cut] @ wg.T).reshape(-1, ratio, 512)
                    lat = rmsnorm((ckv * F.softmax(csc, dim=1)).sum(dim=1).bfloat16(), nc)
                    lat[..., -64:] = apply_rope(lat[..., -64:], cos_comp[:cut:ratio], sin_comp[:cut:ratio], False)
                comp_out = fp4_act_quant_e4m3(lat, 16)

            qf, kvf = q.float(), kv_win.float()
            scores_w = torch.einsum("thd,sd->ths", qf, kvf) * (512.0 ** -0.5)
            scores_w = scores_w + torch.triu(torch.full((S, S), float("-inf")), diagonal=1)[:, None, :]
            sk = sink_nat if is_native else sink_orig
            if ratio > 0 and comp_out is not None:
                ckvf = comp_out.float()
                nc_len = ckvf.shape[0]
                scores_c = torch.einsum("thd,sd->ths", qf, ckvf) * (512.0 ** -0.5)
                t_pos = torch.arange(S)[:, None]
                c_end = (torch.arange(nc_len)[None, :] + 1) * ratio - 1
                scores_c = scores_c + torch.where(c_end <= t_pos, 0.0, float("-inf"))[:, None, :]
                all_scores = torch.cat([scores_w, scores_c, sk[None, :, None].expand(S, 64, 1)], dim=-1)
                all_kv = torch.cat([kvf, ckvf], dim=0)
            else:
                all_scores = torch.cat([scores_w, sk[None, :, None].expand(S, 64, 1)], dim=-1)
                all_kv = kvf

            probs = F.softmax(all_scores, dim=-1)[..., :-1]
            o = torch.einsum("ths,sd->thd", probs, all_kv).bfloat16()
            o[..., -64:] = apply_rope(o[..., -64:], cos_main[:, None, :], sin_main[:, None, :], True)
            oa = torch.einsum("tgd,grd->tgr", o.float().reshape(S, 8, 4096), woa.reshape(8, 1024, 4096)).reshape(S, 8192).bfloat16().float()
            attn_out = (oa @ wob.T).bfloat16()
            return hc_post(attn_out, h_in, a_post, a_comb), a_pre, comp_out

        # Run Attention: orig, Stage-1 teacher-forced (same input as orig), Stage-2 cumulative
        h_a_orig, apre_orig, comp_orig = run_attn(h_orig, pre_orig, comp_orig, is_native=False)
        h_a_tf, apre_tf, _ = run_attn(h_orig, pre_orig, comp_orig, is_native=True)
        h_a_cum, apre_cum, comp_cum = run_attn(h_cum, pre_cum, comp_cum, is_native=True)

        del wqa, wqb, wkv, woa, wob

        # MoE sublayer
        fn = load_raw(p + "ffn_norm.weight").float()
        gw_orig = load_raw(p + "ffn.gate.weight").float()
        gw_nat = gw_orig.bfloat16().float()
        gb = load_raw(p + "ffn.gate.bias").float()
        hc_f_fn_orig = load_raw(p + "hc_ffn_fn").float()
        hc_f_fn_nat = hc_f_fn_orig.bfloat16().float()  # Native BF16 hc_ffn_fn on AX8860 (hc_scale=None)
        hc_f_b = load_raw(p + "hc_ffn_base").float()
        hc_f_s = load_raw(p + "hc_ffn_scale").float()
        sw1 = dequant_fp8(p + "ffn.shared_experts.w1")
        sw3 = dequant_fp8(p + "ffn.shared_experts.w3")
        sw2 = dequant_fp8(p + "ffn.shared_experts.w2")

        def plan_moe(h_in, a_pre_in, is_native: bool):
            f_pre, f_post, f_comb = hc_mixes(h_in, hc_f_fn_nat if is_native else hc_f_fn_orig, hc_f_s, hc_f_b)
            x = rmsnorm(hc_pre(h_in, a_pre_in), fn).float()
            sc = F.softplus(x @ (gw_nat if is_native else gw_orig).T).sqrt()
            eids = (sc + gb).topk(6, dim=-1).indices
            eprobs = sc.gather(1, eids)
            eprobs = 1.5 * (eprobs / (eprobs.sum(dim=-1, keepdim=True) + 1e-20))
            return x, f_pre, f_post, f_comb, eids, eprobs

        p_orig = plan_moe(h_a_orig, apre_orig, False)
        p_tf = plan_moe(h_a_tf, apre_tf, True)
        p_cum = plan_moe(h_a_cum, apre_cum, True)

        active = set(torch.unique(p_orig[4]).tolist()) | set(torch.unique(p_tf[4]).tolist()) | set(torch.unique(p_cum[4]).tolist())
        exp_cache = {}
        for e in sorted(active):
            ep = p + f"ffn.experts.{e}."
            exp_cache[e] = (
                unpack_fast(load_raw(ep + "w1.weight"), load_raw(ep + "w1.scale")),
                unpack_fast(load_raw(ep + "w3.weight"), load_raw(ep + "w3.scale")),
                unpack_fast(load_raw(ep + "w2.weight"), load_raw(ep + "w2.scale")),
            )

        def exec_moe(h_in, plan):
            x, f_pre, f_post, f_comb, eids, eprobs = plan
            def ffn(inp, w1, w3, w2, prob=None):
                g = (inp @ w1.T).bfloat16().float().clamp(max=10.0)
                u = (inp @ w3.T).bfloat16().float().clamp(-10.0, 10.0)
                mid = F.silu(g) * u
                if prob is not None:
                    mid = mid * prob
                return (mid.bfloat16().float() @ w2.T).bfloat16()
            out = ffn(x, sw1, sw3, sw2).float()
            for e in torch.unique(eids).tolist():
                tok, slot = torch.where(eids == e)
                out[tok] += ffn(x[tok], *exp_cache[e], eprobs[tok, slot, None]).float()
            return hc_post(out.bfloat16(), h_in, f_post, f_comb), f_pre

        h_orig_next, pre_orig_next = exec_moe(h_a_orig, p_orig)
        h_tf_next, _ = exec_moe(h_a_tf, p_tf)
        h_cum_next, pre_cum_next = exec_moe(h_a_cum, p_cum)

        c_tf = cos_sim(h_tf_next, h_orig_next)
        c_cum = cos_sim(h_cum_next, h_orig_next)
        top6_tf = sum(len(set(p_orig[4][t].tolist()) & set(p_tf[4][t].tolist())) for t in range(S)) / (S * 6)
        top6_cum = sum(len(set(p_orig[4][t].tolist()) & set(p_cum[4][t].tolist())) for t in range(S)) / (S * 6)

        h_orig, pre_orig = h_orig_next, pre_orig_next
        h_cum, pre_cum = h_cum_next, pre_cum_next

        rec = {
            "layer": layer,
            "stage1_teacher_forced_cos": round(c_tf, 6),
            "stage2_cumulative_cos": round(c_cum, 6),
            "top6_tf": round(top6_tf, 4),
            "top6_cum": round(top6_cum, 4),
            "elapsed_s": round(time.perf_counter() - tl, 2),
        }
        layer_rows.append(rec)
        print(
            f"L{layer:02d} ({rec['elapsed_s']:4.1f}s): Stage1(same-in)={c_tf:.6f} (top6={top6_tf*100:5.1f}%) | "
            f"Stage2(cum)={c_cum:.6f} (top6={top6_cum*100:5.1f}%)",
            flush=True,
        )
        del exp_cache, sw1, sw3, sw2

    # Final RMSNorm + 129,280-vocab lm_head (native BF16 -> FP32)
    norm_w = load_raw("norm.weight").float()
    head_w = load_raw("head.weight").float()  # native BF16 in checkpoint
    lg_orig = rmsnorm(hc_pre(h_orig, pre_orig), norm_w).float() @ head_w.T
    lg_cum = rmsnorm(hc_pre(h_cum, pre_cum), norm_w).float() @ head_w.T

    c_all = cos_sim(lg_cum, lg_orig)
    c_last = cos_sim(lg_cum[-1], lg_orig[-1])
    top1 = (lg_cum.argmax(dim=-1) == lg_orig.argmax(dim=-1)).float().mean().item()
    last_top1 = bool(lg_cum[-1].argmax().item() == lg_orig[-1].argmax().item())
    ref_top5 = lg_orig.topk(5, dim=-1).indices
    in_top5 = sum(int(lg_cum[t].argmax().item() in ref_top5[t].tolist()) for t in range(S)) / S
    kl = F.kl_div(F.log_softmax(lg_cum, dim=-1), F.softmax(lg_orig, dim=-1), reduction="batchmean").item()

    min_s1 = min(r["stage1_teacher_forced_cos"] for r in layer_rows)
    min_s2 = min(r["stage2_cumulative_cos"] for r in layer_rows)
    out = {
        "S": S,
        "tokens": ids,
        "wall_s": round(time.perf_counter() - t0, 1),
        "stage1_min_cos_40layers": min_s1,
        "stage1_all_gt_0_9999": min_s1 >= 0.9999,
        "stage2_min_cos_40layers": min_s2,
        "stage2_L39_cos": layer_rows[-1]["stage2_cumulative_cos"],
        "logits": {
            "cos_all": round(c_all, 6),
            "cos_last": round(c_last, 6),
            "top1_match_rate": round(top1, 4),
            "last_token_top1_match": last_top1,
            "pred_in_ref_top5_rate": round(in_top5, 4),
            "kl_div": round(kl, 6),
        },
        "layers": layer_rows,
    }
    out_path = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r10_out/40layer_native_precision_verify.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== SUMMARY (ALL 40 LAYERS + 129,280-VOCAB LOGITS) ===", flush=True)
    print(f"  Stage 1 (same-input, all 40 layers): min_cos = {min_s1:.6f}  (ALL >= 0.9999: {min_s1 >= 0.9999})", flush=True)
    print(f"  Stage 2 (40-layer cumulative L39)  : L39_cos = {out['stage2_L39_cos']:.6f}  min_cos = {min_s2:.6f}", flush=True)
    print(f"  Final Logits (129,280 vocab)       : cos_all={c_all:.6f} cos_last={c_last:.6f} top1={top1*100:.1f}% (last={last_top1}) in_top5={in_top5*100:.1f}% KL={kl:.6f}", flush=True)


if __name__ == "__main__":
    main()
