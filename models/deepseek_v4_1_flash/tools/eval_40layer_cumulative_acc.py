#!/usr/bin/env python3
"""Fast 40-Layer Streaming End-to-End Cumulative Accuracy Audit (Layer 0 -> Layer 39 + 129,280 lm_head).

Uses vectorized PyTorch E2M1 MXFP4 simulation (verified identical to c4/weights.py:pack_mxfp4)
so all 40 layers + lm_head complete in ~2-3 minutes across 5 deployment configs simultaneously:
  - orig:               Official model.py (FP8 attn/shared, BF16 router/norms/head, FP32 hc/bias/sink, native FP4 experts)
  - cfg_A_c4_base:      Upstream c4/weights.py (MXFP4 on all matrices + 4-bit pack_vector on all 1D vectors!)
  - cfg_B_bf16_router:  Round 9 fix (native BF16 router + FP32 gate.bias + BF16 ffn_norm)
  - cfg_C1_no_vec_q:    cfg_B + keep ALL 1D vectors unquantized (attn_norm, q_norm, kv_norm, sink, hc_base, hc_scale, comp_norm, final norm)
                        -> 0 extra latency, < 1 MiB extra memory beyond BF16 router!
  - cfg_C2_plus_small:  cfg_C1 + native BF16/FP32 on small projections (hc_fn, compressor, wq_a, wkv, lm_head)
  - cfg_D_attn_fp8:     cfg_C2 + native FP8 on bulk attention (wq_b, wo_a, wo_b) [only shared+routed MXFP4]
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
from ax_kernels.deepseek_v4_1_flash_c4.weights import DEFAULT_CHECKPOINT, pack_mxfp4, pack_vector, restore_vector

MODEL_DIR = Path(DEFAULT_CHECKPOINT)
CFG = json.loads((MODEL_DIR / "config.json").read_text())["text_config"]
W_MAP = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
COMPRESS_RATIOS = CFG["compress_ratios"][:40]
KV_SOURCES = set(CFG["kv_source_layer_ids"])

torch.set_num_threads(32)

# Exact E2M1 positive levels & midpoints (round-to-nearest-even matching ml_dtypes.float4_e2m1fn)
_E2M1_LEVELS = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def load_raw(name: str) -> torch.Tensor:
    with safe_open(MODEL_DIR / W_MAP[name], framework="pt") as f:
        return f.get_tensor(name)


def dequant_fp8(name: str) -> torch.Tensor:
    w = load_raw(name + ".weight")
    if (name + ".scale") in W_MAP:
        s = load_raw(name + ".scale").float().repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
        return w.float() * s[: w.shape[0], : w.shape[1]]
    return w.float()


def unpack_fast(w_i8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
    bits = w_i8.view(torch.uint8)
    lo = _E2M1_LEVELS[(bits & 15).long()]
    hi = _E2M1_LEVELS[(bits >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(bits.shape[0], bits.shape[1] * 2)
    return vals * s_e8m0.float().repeat_interleave(32, dim=-1)


def q_mxfp4_fast(mat_fp32: torch.Tensor) -> torch.Tensor:
    """Fast vectorized PyTorch E2M1 MXFP4 (K=32, E8M0 scale) matching c4/weights.py:pack_mxfp4."""
    orig_shape = mat_fp32.shape
    b = mat_fp32.float().reshape(-1, 32)
    amax = b.abs().amax(dim=-1, keepdim=True)
    exp = torch.where(amax > 0, torch.ceil(torch.log2(amax / 6.0)), torch.zeros_like(amax)).clamp(-127.0, 127.0)
    scale = torch.exp2(exp)
    x = (b / scale).clamp(-6.0, 6.0)
    ax_v = x.abs()
    # Exact E2M1 round-to-nearest-even buckets for |x| in [0, 6]:
    # levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
    # midpoints: 0.25 (even->0), 0.75 (even->1), 1.25 (even->1), 1.75 (even->2), 2.5 (even->2), 3.5 (even->4), 5.0 (even->4)
    q = torch.where(
        ax_v <= 0.25, torch.zeros_like(ax_v),
        torch.where(ax_v < 0.75, torch.full_like(ax_v, 0.5),
        torch.where(ax_v <= 1.25, torch.full_like(ax_v, 1.0),
        torch.where(ax_v < 1.75, torch.full_like(ax_v, 1.5),
        torch.where(ax_v <= 2.5, torch.full_like(ax_v, 2.0),
        torch.where(ax_v < 3.5, torch.full_like(ax_v, 3.0),
        torch.where(ax_v <= 5.0, torch.full_like(ax_v, 4.0), torch.full_like(ax_v, 6.0))))))))
    return (torch.copysign(q, x) * scale).reshape(orig_shape)


def q_vec(vec: torch.Tensor) -> torch.Tensor:
    return restore_vector(*pack_vector(vec), vec.numel(), vec.dtype).float()


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def precompute_rope(seqlen: int, dim: int = 64, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(seqlen, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    s = -sin if inverse else sin
    return torch.stack((x1 * cos - x2 * s, x1 * s + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


def hc_mixes(x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
    flat = x.reshape(x.shape[0], -1).float()
    rsqrt = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + 1e-20)
    mix = (flat @ hc_fn.float().T) * rsqrt
    pre = torch.sigmoid(mix[:, :4] * hc_scale[0] + hc_base[:4]) + 1e-6
    post = 2.0 * torch.sigmoid(mix[:, 4:8] * hc_scale[1] + hc_base[4:8])
    comb = F.softmax(mix[:, 8:].reshape(-1, 4, 4) * hc_scale[2] + hc_base[8:].reshape(1, 4, 4), dim=-1) + 1e-6
    for i in range(20):
        if i:
            comb = comb / (comb.sum(dim=-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + 1e-6)
    return pre, post, comb


def hc_pre(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return (x.float() * pre.unsqueeze(-1)).sum(dim=1).to(x.dtype)


def hc_post(branch: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    mixed = torch.einsum("sji,sjd->sid", comb, residual.float())
    return (mixed + post.unsqueeze(-1) * branch.float().unsqueeze(1)).to(residual.dtype)


def fp4_act_quant_e4m3(x: torch.Tensor, group: int = 16) -> torch.Tensor:
    orig_shape = x.shape
    b = x.float().reshape(-1, group)
    amax = b.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 6.0).clamp(min=1e-12).to(torch.float8_e4m3fn).float()
    v = (b / scale).clamp(-6.0, 6.0)
    av = v.abs()
    q = torch.where(
        av <= 0.25, torch.zeros_like(av),
        torch.where(av < 0.75, torch.full_like(av, 0.5),
        torch.where(av <= 1.25, torch.full_like(av, 1.0),
        torch.where(av < 1.75, torch.full_like(av, 1.5),
        torch.where(av <= 2.5, torch.full_like(av, 2.0),
        torch.where(av < 3.5, torch.full_like(av, 3.0),
        torch.where(av <= 5.0, torch.full_like(av, 4.0), torch.full_like(av, 6.0))))))))
    return (torch.copysign(q, v) * scale).reshape(orig_shape).to(x.dtype)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def main():
    # Self-check q_mxfp4_fast vs pack_mxfp4
    t_chk = torch.randn(64, 128)
    ref_p, ref_s = pack_mxfp4(t_chk)
    diff_q = (q_mxfp4_fast(t_chk) - unpack_fast(ref_p, ref_s)).abs().max().item()
    assert diff_q == 0.0, f"q_mxfp4_fast mismatch: {diff_q}"
    print(f"Verified q_mxfp4_fast == c4 pack_mxfp4 bit-exact (max_diff={diff_q})", flush=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    prompt = "DeepSeek-V4.1 Flash 是一款稀疏混合专家大模型，请证明勾股定理并给出 Python 代码。"
    ids = tok.encode(prompt).ids[:16]
    S = len(ids)
    print(f"Running 40-layer cumulative audit on S={S} real tokens: {ids}", flush=True)

    with safe_open(MODEL_DIR / W_MAP["embed.weight"], framework="pt") as f:
        emb_slice = f.get_slice("embed.weight")
        h_init = torch.stack([emb_slice[i] for i in ids], dim=0).bfloat16()
    h0 = h_init.unsqueeze(1).repeat(1, 4, 1).contiguous()
    pre0 = torch.zeros(S, 4, dtype=torch.float32)
    pre0[:, 0] = 1.0

    cos_main, sin_main = precompute_rope(S, 64, float(CFG["rope_theta"]))
    cos_comp, sin_comp = precompute_rope(S, 64, float(CFG["compress_rope_theta"]))

    NAMES = (
        "orig",
        "cfg_A_c4_base",
        "cfg_B_bf16_router",
        "cfg_C1_no_vec_q",
        "cfg_C2_plus_small",
        "cfg_D_attn_fp8",
    )
    states = {n: h0.clone() for n in NAMES}
    pres = {n: pre0.clone() for n in NAMES}
    comp_kv = {n: None for n in NAMES}
    layer_metrics = []
    t_start = time.perf_counter()

    for layer in range(40):
        t_l = time.perf_counter()
        p = f"layers.{layer}."
        ratio = COMPRESS_RATIOS[layer]
        is_kv_src = layer in KV_SOURCES

        wqa_f = dequant_fp8(p + "attn.wq_a")
        wqb_f = dequant_fp8(p + "attn.wq_b")
        wkv_f = dequant_fp8(p + "attn.wkv")
        woa_f = dequant_fp8(p + "attn.wo_a")
        wob_f = dequant_fp8(p + "attn.wo_b")
        qn_f = load_raw(p + "attn.q_norm.weight").float()
        kvn_f = load_raw(p + "attn.kv_norm.weight").float()
        an_f = load_raw(p + "attn_norm.weight").float()
        sink_f = load_raw(p + "attn.attn_sink").float()
        hc_a_fn_f = load_raw(p + "hc_attn_fn").float()
        hc_a_b_f = load_raw(p + "hc_attn_base").float()
        hc_a_s_f = load_raw(p + "hc_attn_scale").float()

        wqa_q = q_mxfp4_fast(wqa_f)
        wqb_q = q_mxfp4_fast(wqb_f)
        wkv_q = q_mxfp4_fast(wkv_f)
        woa_q = q_mxfp4_fast(woa_f)
        wob_q = q_mxfp4_fast(wob_f)
        qn_q = q_vec(qn_f)
        kvn_q = q_vec(kvn_f)
        an_q = q_vec(an_f)
        sink_q = q_vec(sink_f).bfloat16().float()
        hc_a_fn_q = q_mxfp4_fast(hc_a_fn_f)
        hc_a_b_q = q_vec(hc_a_b_f)
        hc_a_s_q = q_vec(hc_a_s_f)

        wc_f = wg_f = nc_f = wc_q = wg_q = nc_q = None
        if is_kv_src:
            wc_f = dequant_fp8(p + "attn.compressor.wkv")
            nc_f = load_raw(p + "attn.compressor.norm.weight").float()
            wc_q = q_mxfp4_fast(wc_f)
            nc_q = q_vec(nc_f)
            if ratio > 1:
                wg_f = dequant_fp8(p + "attn.compressor.wgate")
                wg_q = q_mxfp4_fast(wg_f)

        attn_pres = {}
        for name in NAMES:
            vec_fp = name in ("orig", "cfg_C1_no_vec_q", "cfg_C2_plus_small", "cfg_D_attn_fp8")
            small_fp = name in ("orig", "cfg_C2_plus_small", "cfg_D_attn_fp8")
            bulk_fp = name in ("orig", "cfg_D_attn_fp8")

            h = states[name]
            pre_in = pres[name]

            a_pre, a_post, a_comb = hc_mixes(
                h,
                hc_a_fn_f if small_fp else hc_a_fn_q,
                hc_a_s_f if vec_fp else hc_a_s_q,
                hc_a_b_f if vec_fp else hc_a_b_q,
            )
            attn_pres[name] = a_pre
            x = rmsnorm(hc_pre(h, pre_in), an_f if vec_fp else an_q).float()

            wqa = wqa_f if small_fp else wqa_q
            wkv = wkv_f if small_fp else wkv_q
            wqb = wqb_f if bulk_fp else wqb_q
            woa = woa_f if bulk_fp else woa_q
            wob = wob_f if bulk_fp else wob_q
            qn = qn_f if vec_fp else qn_q
            kvn = kvn_f if vec_fp else kvn_q
            sink = sink_f if vec_fp else sink_q

            qr = rmsnorm((x @ wqa.T).bfloat16(), qn).float()
            q = (qr @ wqb.T).bfloat16().reshape(S, 64, 512)
            q[..., -64:] = apply_rope(q[..., -64:], cos_main[:, None, :], sin_main[:, None, :], False)

            kv_win = rmsnorm((x @ wkv.T).bfloat16(), kvn)
            kv_win[..., -64:] = apply_rope(kv_win[..., -64:], cos_main, sin_main, False)

            if is_kv_src:
                wc = wc_f if small_fp else wc_q
                nc = nc_f if vec_fp else nc_q
                if ratio == 1:
                    lat = rmsnorm((x @ wc.T).bfloat16(), nc)
                    lat[..., -64:] = apply_rope(lat[..., -64:], cos_comp, sin_comp, False)
                else:
                    wg = wg_f if small_fp else wg_q
                    cut = S - (S % ratio)
                    ckv = (x[:cut] @ wc.T).reshape(-1, ratio, 512)
                    csc = (x[:cut] @ wg.T).reshape(-1, ratio, 512)
                    lat = rmsnorm((ckv * F.softmax(csc, dim=1)).sum(dim=1).bfloat16(), nc)
                    lat[..., -64:] = apply_rope(lat[..., -64:], cos_comp[:cut:ratio], sin_comp[:cut:ratio], False)
                comp_kv[name] = fp4_act_quant_e4m3(lat, 16)

            qf = q.float()
            kvf = kv_win.float()
            scores_w = torch.einsum("thd,sd->ths", qf, kvf) * (512.0 ** -0.5)
            causal_w = torch.triu(torch.full((S, S), float("-inf")), diagonal=1)
            scores_w = scores_w + causal_w[:, None, :]

            if ratio > 0 and comp_kv[name] is not None:
                ckvf = comp_kv[name].float()
                nc_len = ckvf.shape[0]
                scores_c = torch.einsum("thd,sd->ths", qf, ckvf) * (512.0 ** -0.5)
                t_pos = torch.arange(S)[:, None]
                c_end = (torch.arange(nc_len)[None, :] + 1) * ratio - 1
                causal_c = torch.where(c_end <= t_pos, 0.0, float("-inf"))
                scores_c = scores_c + causal_c[:, None, :]
                all_scores = torch.cat([scores_w, scores_c, sink[None, :, None].expand(S, 64, 1)], dim=-1)
                all_kv = torch.cat([kvf, ckvf], dim=0)
            else:
                all_scores = torch.cat([scores_w, sink[None, :, None].expand(S, 64, 1)], dim=-1)
                all_kv = kvf

            probs = F.softmax(all_scores, dim=-1)[..., :-1]
            o = torch.einsum("ths,sd->thd", probs, all_kv).bfloat16()
            o[..., -64:] = apply_rope(o[..., -64:], cos_main[:, None, :], sin_main[:, None, :], True)

            oa = torch.einsum("tgd,grd->tgr", o.float().reshape(S, 8, 4096), woa.reshape(8, 1024, 4096)).reshape(S, 8192).bfloat16().float()
            attn_out = (oa @ wob.T).bfloat16()
            states[name] = hc_post(attn_out, h, a_post, a_comb)

        del wqa_f, wqb_f, wkv_f, woa_f, wob_f, wqa_q, wqb_q, wkv_q, woa_q, wob_q

        # --- MoE sublayer ---
        fn_f = load_raw(p + "ffn_norm.weight").float()
        gw_f = load_raw(p + "ffn.gate.weight").float()
        gb_f = load_raw(p + "ffn.gate.bias").float()
        hc_f_fn_f = load_raw(p + "hc_ffn_fn").float()
        hc_f_b_f = load_raw(p + "hc_ffn_base").float()
        hc_f_s_f = load_raw(p + "hc_ffn_scale").float()
        sw1_f = dequant_fp8(p + "ffn.shared_experts.w1")
        sw3_f = dequant_fp8(p + "ffn.shared_experts.w3")
        sw2_f = dequant_fp8(p + "ffn.shared_experts.w2")

        fn_q = q_vec(fn_f)
        gw_q = q_mxfp4_fast(gw_f)
        gb_q = q_vec(gb_f)
        hc_f_fn_q = q_mxfp4_fast(hc_f_fn_f)
        hc_f_b_q = q_vec(hc_f_b_f)
        hc_f_s_q = q_vec(hc_f_s_f)
        sw1_q = q_mxfp4_fast(sw1_f)
        sw3_q = q_mxfp4_fast(sw3_f)
        sw2_q = q_mxfp4_fast(sw2_f)

        routed_plans = {}
        active_experts = set()
        for name in NAMES:
            router_fp = name != "cfg_A_c4_base"
            vec_fp = name in ("orig", "cfg_C1_no_vec_q", "cfg_C2_plus_small", "cfg_D_attn_fp8")
            small_fp = name in ("orig", "cfg_C2_plus_small", "cfg_D_attn_fp8")
            h = states[name]
            f_pre, f_post, f_comb = hc_mixes(
                h,
                hc_f_fn_f if small_fp else hc_f_fn_q,
                hc_f_s_f if vec_fp else hc_f_s_q,
                hc_f_b_f if vec_fp else hc_f_b_q,
            )
            x = rmsnorm(hc_pre(h, attn_pres[name]), fn_f if router_fp else fn_q).float()
            gw = gw_f if router_fp else gw_q
            gb = gb_f if router_fp else gb_q
            sc = F.softplus(x @ gw.T).sqrt()
            eids = (sc + gb).topk(6, dim=-1).indices
            eprobs = sc.gather(1, eids)
            eprobs = 1.5 * (eprobs / (eprobs.sum(dim=-1, keepdim=True) + 1e-20))
            routed_plans[name] = (x, f_pre, f_post, f_comb, eids, eprobs)
            active_experts.update(torch.unique(eids).tolist())

        exp_cache = {}
        for e in sorted(active_experts):
            ep = p + f"ffn.experts.{e}."
            ew1 = unpack_fast(load_raw(ep + "w1.weight"), load_raw(ep + "w1.scale"))
            ew3 = unpack_fast(load_raw(ep + "w3.weight"), load_raw(ep + "w3.scale"))
            ew2 = unpack_fast(load_raw(ep + "w2.weight"), load_raw(ep + "w2.scale"))
            exp_cache[e] = (ew1, ew3, ew2)

        def ffn_exec(inp, w1, w3, w2, prob=None):
            g = (inp @ w1.T).bfloat16().float().clamp(max=10.0)
            u = (inp @ w3.T).bfloat16().float().clamp(-10.0, 10.0)
            mid = F.silu(g) * u
            if prob is not None:
                mid = mid * prob
            return (mid.bfloat16().float() @ w2.T).bfloat16()

        for name in NAMES:
            is_orig = name == "orig"
            x, f_pre, f_post, f_comb, eids, eprobs = routed_plans[name]
            out = ffn_exec(x, sw1_f if is_orig else sw1_q, sw3_f if is_orig else sw3_q, sw2_f if is_orig else sw2_q).float()
            for e in torch.unique(eids).tolist():
                tok, slot = torch.where(eids == e)
                ew1, ew3, ew2 = exp_cache[e]
                out[tok] += ffn_exec(x[tok], ew1, ew3, ew2, eprobs[tok, slot, None]).float()
            states[name] = hc_post(out.bfloat16(), states[name], f_post, f_comb)
            pres[name] = f_pre

        del exp_cache, sw1_f, sw3_f, sw2_f, sw1_q, sw3_q, sw2_q

        ref_h = states["orig"]
        ref_ids = routed_plans["orig"][4]
        rec = {"layer": layer, "elapsed_s": round(time.perf_counter() - t_l, 2), "active_exp_union": len(active_experts)}
        for name in NAMES[1:]:
            rec[f"{name}_cos"] = round(cos_sim(states[name], ref_h), 6)
            ov = sum(len(set(ref_ids[t].tolist()) & set(routed_plans[name][4][t].tolist())) for t in range(S)) / (S * 6)
            rec[f"{name}_top6"] = round(ov, 4)
        layer_metrics.append(rec)
        if layer in (0, 1, 2, 5, 10, 15, 19, 20, 25, 30, 35, 39):
            print(
                f"L{layer:02d} ({rec['elapsed_s']:4.1f}s): "
                f"A(c4)={rec['cfg_A_c4_base_cos']:.4f} | "
                f"B(+rBF16)={rec['cfg_B_bf16_router_cos']:.4f} | "
                f"C1(noVecQ)={rec['cfg_C1_no_vec_q_cos']:.4f} | "
                f"C2(+smBF16)={rec['cfg_C2_plus_small_cos']:.4f} | "
                f"D(+attnFP8)={rec['cfg_D_attn_fp8_cos']:.4f}",
                flush=True,
            )

    norm_f = load_raw("norm.weight").float()
    norm_q = q_vec(norm_f)
    head_f = load_raw("head.weight").float()
    head_q = q_mxfp4_fast(head_f)

    logits = {}
    for name in NAMES:
        vec_fp = name in ("orig", "cfg_C1_no_vec_q", "cfg_C2_plus_small", "cfg_D_attn_fp8")
        small_fp = name in ("orig", "cfg_C2_plus_small", "cfg_D_attn_fp8")
        h_final = hc_pre(states[name], pres[name])
        h_norm = rmsnorm(h_final, norm_f if vec_fp else norm_q).float()
        w_head = head_f if small_fp else head_q
        logits[name] = h_norm @ w_head.T

    ref_lg = logits["orig"]
    ref_p = F.softmax(ref_lg, dim=-1)
    ref_top1 = ref_lg.argmax(dim=-1)
    ref_top5 = ref_lg.topk(5, dim=-1).indices

    final_summary = {"S": S, "tokens": ids, "total_wall_s": round(time.perf_counter() - t_start, 1), "logits": {}, "layers": layer_metrics}
    print("\n=== FINAL 40-LAYER END-TO-END LOGITS (129,280 vocab, S=16 real tokens) ===", flush=True)
    for name in NAMES[1:]:
        lg = logits[name]
        c_all = cos_sim(lg, ref_lg)
        c_last = cos_sim(lg[-1], ref_lg[-1])
        top1_acc = (lg.argmax(dim=-1) == ref_top1).float().mean().item()
        last_top1 = int(lg[-1].argmax().item() == ref_top1[-1].item())
        top5_in = sum(int(lg[t].argmax().item() in ref_top5[t].tolist()) for t in range(S)) / S
        kl = F.kl_div(F.log_softmax(lg, dim=-1), ref_p, reduction="batchmean").item()
        rec = {
            "logits_cos_all": round(c_all, 6),
            "logits_cos_last": round(c_last, 6),
            "top1_match_rate": round(top1_acc, 4),
            "last_token_top1_match": bool(last_top1),
            "pred_in_ref_top5_rate": round(top5_in, 4),
            "kl_div": round(kl, 5),
        }
        final_summary["logits"][name] = rec
        print(
            f"  {name:18s}: cos_all={c_all:.5f} cos_last={c_last:.5f} "
            f"top1={top1_acc*100:5.1f}% (last={last_top1}) in_top5={top5_in*100:5.1f}% KL={kl:.5f}",
            flush=True,
        )

    out_path = Path("/data/zhangbing/workspace/codex_debug/dsv41_rba/r10_out/40layer_cumulative_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(final_summary, indent=2))
    print(f"Saved {out_path} (total {final_summary['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
