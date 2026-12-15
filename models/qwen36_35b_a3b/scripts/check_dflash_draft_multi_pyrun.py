#!/usr/bin/env python3
"""Bit-exact PYRUN check: dflash2_draft_{2x8,4x8}_layers vs independent single-slot dflash_draft_layers."""
import os, sys
from pathlib import Path

os.environ["RUN_MODE"] = "PYRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from ax_kernels.models.weights import block_arguments

import kernels.dflash_draft as df1_mod
from kernels.lm_head_online import rmsnorm_gemm as online_rmsnorm_gemm
from kernels.mlp_dflash2 import dense_mlp as df2_dense_mlp
df1_mod.rmsnorm_gemm = online_rmsnorm_gemm
df1_mod.dense_mlp = df2_dense_mlp

from kernels.dflash_draft import dflash_draft_layers
from kernels.dflash_draft_multi import dflash2_draft_2x8_layers, dflash2_draft_4x8_layers


def make_dflash2_weights(L=2, H=2048, I=6144, QH=32, KVH=8, HD=128, V=2048, PAGES=4):
    torch.manual_seed(42)
    def nvfp4_w(shape):
        w = torch.randint(0, 256, (*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s = (torch.rand(*shape[:-1], shape[-1] // 16) * 0.5 + 0.25).to(torch.float8_e4m3fn)
        s2 = torch.full((shape[0], 1) if len(shape) == 3 else (1,), 0.05, dtype=torch.float32)
        zp = torch.zeros((shape[0], 1), dtype=torch.bfloat16) if len(shape) == 3 else None
        return w, s, s2, zp

    wq, wsq, ws2q, wzq = nvfp4_w((L, QH * HD, H))
    wk, wsk, ws2k, wzk = nvfp4_w((L, KVH * HD, H))
    wv, wsv, ws2v, wzv = nvfp4_w((L, KVH * HD, H))
    wo, wso, ws2o, wzo = nvfp4_w((L, H, QH * HD))
    w1, ws1, ws21, wz1 = nvfp4_w((L, I, H))
    w2, ws2, ws22, wz2 = nvfp4_w((L, I, H))
    w3, ws3, ws23, wz3 = nvfp4_w((L, H, I))
    lmw, lms, lms2, _ = nvfp4_w((V, H))
    acw, acs, _, _ = nvfp4_w((L, 512, H))
    fcw, fcs, _, _ = nvfp4_w((L, 512, H))
    dummy_kv = torch.zeros((L, PAGES, 2, KVH, 256, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)

    layers = []
    for li in range(L):
        attn = dict(
            w_norm_attn=torch.ones((H,), dtype=torch.float32),
            w_q=wq[li], w_scale_q=wsq[li], w_scale2_q=ws2q[li], w_zeropoint_q=wzq[li],
            w_norm_q=torch.ones((HD,), dtype=torch.float32),
            w_k=wk[li], w_scale_k=wsk[li], w_scale2_k=ws2k[li], w_zeropoint_k=wzk[li],
            w_norm_k=torch.ones((HD,), dtype=torch.float32),
            w_v=wv[li], w_scale_v=wsv[li], w_scale2_v=ws2v[li], w_zeropoint_v=wzv[li],
            w_o=wo[li], w_scale_o=wso[li], w_scale2_o=ws2o[li], w_zeropoint_o=wzo[li],
        )
        mlp = dict(
            w_norm=torch.ones((H,), dtype=torch.float32),
            input_permutation=torch.zeros((1,), dtype=torch.int32),
            w1=w1[li], w_scale1=ws1[li], w_scale2_1=ws21[li], w_zp_scale1=wz1[li],
            w2=w2[li], w_scale2=ws2[li], w_scale2_2=ws22[li], w_zp_scale2=wz2[li],
            w3=w3[li], w_scale3=ws3[li], w_scale2_3=ws23[li], w_zp_scale3=wz3[li],
        )
        layers.append((dummy_kv[li], attn, mlp))

    layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=1)
    bank_tensors.pop("kv_pool", None)
    bank_tensors.update(dict(
        hidden_norm_w=torch.ones(H, dtype=torch.float32),
        lm_norm_weight=torch.ones(H, dtype=torch.float32),
        lm_head_weight=lmw, lm_head_scale=lms, lm_head_scale2=lms2,
        df2_attn_conv_w=acw, df2_attn_conv_scale=acs, df2_attn_conv_scale2=torch.full((L, 1), 0.05, dtype=torch.float32),
        df2_attn_conv_base=torch.randn((L, 4, H), dtype=torch.bfloat16) * 0.1,
        df2_ffn_conv_w=fcw, df2_ffn_conv_scale=fcs, df2_ffn_conv_scale2=torch.full((L, 1), 0.05, dtype=torch.float32),
        df2_ffn_conv_base=torch.randn((L, 4, H), dtype=torch.bfloat16) * 0.1,
    ))
    return layout, bank_tensors


def run_check(num_slots):
    L, H, B, PAGES, KVH, HD, V = 2, 2048, 8, 4, 8, 128, 2048
    layout, wdict = make_dflash2_weights(L=L, H=H, V=V, PAGES=PAGES)
    torch.manual_seed(100 + num_slots)

    noises = [torch.randn((B, H), dtype=torch.bfloat16) * 0.5 for _ in range(num_slots)]
    ctxs = [torch.randn((B, H), dtype=torch.bfloat16) * 0.5 for _ in range(num_slots)]
    cvalids = [5, 0, 8, 3][:num_slots]
    vlens = [20, 40, 12, 300][:num_slots]
    kv_ref = [((torch.rand((L, PAGES, 2, KVH, 256, HD)) - 0.5) * 0.5).to(torch.float8_e4m3fn) for _ in range(num_slots)]
    kv_mut = [k.clone() for k in kv_ref]

    cpos_list, cloc_list, npos_list, ccos_list, csin_list, ncos_list, nsin_list = [], [], [], [], [], [], []
    ref_out, ref_ids, ref_tkv, ref_tki, ref_hx = [], [], [], [], []
    indptr = [0]
    indices = []

    for s in range(num_slots):
        vl = vlens[s]
        cv = cvalids[s]
        npages = (vl + 255) // 256
        indptr.append(indptr[-1] + npages)
        indices.extend(list(range(npages)))

        abs_cp = torch.arange(vl - cv, vl - cv + B, dtype=torch.int32).clamp(min=0)
        cl = torch.zeros((B, 2), dtype=torch.int32)
        for i in range(B):
            pos_i = int(abs_cp[i])
            cl[i, 0] = pos_i // 256
            cl[i, 1] = pos_i % 256
        abs_np = torch.arange(vl, vl + B, dtype=torch.int32)
        cp = torch.arange(B, dtype=torch.int32)
        np_ = torch.arange(B, dtype=torch.int32)
        cc = torch.cos(abs_cp[:, None].float() * 0.01 + torch.arange(64).float() * 0.03)
        cs = torch.sin(abs_cp[:, None].float() * 0.01 + torch.arange(64).float() * 0.03)
        nc = torch.cos(abs_np[:, None].float() * 0.01 + torch.arange(64).float() * 0.03)
        ns = torch.sin(abs_np[:, None].float() * 0.01 + torch.arange(64).float() * 0.03)

        cpos_list.append(cp); cloc_list.append(cl); npos_list.append(np_)
        ccos_list.append(cc); csin_list.append(cs); ncos_list.append(nc); nsin_list.append(ns)

        idx1 = torch.arange(PAGES, dtype=torch.int32)
        ip1 = torch.tensor([0, npages], dtype=torch.int32)
        o1 = torch.zeros((B, H), dtype=torch.bfloat16)
        id1 = torch.zeros((B,), dtype=torch.int32)
        tkv1 = torch.zeros((B, 16), dtype=torch.float32)
        tki1 = torch.zeros((B, 16), dtype=torch.int32)
        hx1 = torch.zeros((B, H), dtype=torch.bfloat16)
        dflash_draft_layers[4, 4](
            noises[s],
            ctx_raw=ctxs[s], ctx_valid=torch.tensor([cv], dtype=torch.int32),
            ctx_position_ids=cp, ctx_cache_location=cl,
            noise_position_ids=np_, indptr=ip1, indices=idx1,
            valid_kv_len=torch.tensor([vl], dtype=torch.int32),
            kv_pool=kv_ref[s], cos_ctx=cc, sin_ctx=cs, cos_noise=nc, sin_noise=ns,
            output=o1, draft_ids=id1, draft_topk_vals=tkv1, draft_topk_ids=tki1, head_x=hx1,
            layout=layout, **wdict,
        )
        ref_out.append(o1); ref_ids.append(id1); ref_tkv.append(tkv1); ref_tki.append(tki1); ref_hx.append(hx1)

    indices_t = torch.zeros((num_slots * PAGES,), dtype=torch.int32)
    indices_t[:len(indices)] = torch.tensor(indices, dtype=torch.int32)
    rows = num_slots * B
    om = torch.zeros((rows, H), dtype=torch.bfloat16)
    idm = torch.zeros((rows,), dtype=torch.int32)
    tkvm = torch.zeros((rows, 16), dtype=torch.float32)
    tkim = torch.zeros((rows, 16), dtype=torch.int32)
    hxm = torch.zeros((rows, H), dtype=torch.bfloat16)

    fn = dflash2_draft_2x8_layers if num_slots == 2 else dflash2_draft_4x8_layers
    kv_kwargs = {f"kv_pool{s}": kv_mut[s] for s in range(num_slots)}
    fn[4, 4](
        torch.cat(noises, dim=0),
        ctx_raw=torch.cat(ctxs, dim=0),
        ctx_valid=torch.tensor(cvalids, dtype=torch.int32),
        ctx_position_ids=torch.arange(rows, dtype=torch.int32),
        ctx_cache_location=torch.cat(cloc_list, dim=0),
        noise_position_ids=torch.arange(rows, dtype=torch.int32),
        indptr=torch.tensor(indptr, dtype=torch.int32),
        indices=indices_t,
        valid_kv_len=torch.tensor(vlens, dtype=torch.int32),
        cos_ctx=torch.cat(ccos_list, dim=0), sin_ctx=torch.cat(csin_list, dim=0),
        cos_noise=torch.cat(ncos_list, dim=0), sin_noise=torch.cat(nsin_list, dim=0),
        output=om, draft_ids=idm, draft_topk_vals=tkvm, draft_topk_ids=tkim, head_x=hxm,
        layout=layout, **kv_kwargs, **wdict,
    )

    d_out = (om.float() - torch.cat(ref_out, dim=0).float()).abs().max().item()
    d_hx  = (hxm.float() - torch.cat(ref_hx, dim=0).float()).abs().max().item()
    d_ids = (idm - torch.cat(ref_ids, dim=0)).abs().max().item()
    d_tkv = (tkvm - torch.cat(ref_tkv, dim=0)).abs().max().item()
    d_tki = (tkim - torch.cat(ref_tki, dim=0)).abs().max().item()
    d_kv  = max((kv_mut[s].float() - kv_ref[s].float()).abs().max().item() for s in range(num_slots))
    print(f"PYRUN S={num_slots}: out={d_out:.6f} hx={d_hx:.6f} ids={d_ids} tkv={d_tkv:.6f} tki={d_tki} kv={d_kv:.6f}", flush=True)
    assert d_out == 0.0 and d_hx == 0.0 and d_ids == 0 and d_tkv == 0.0 and d_tki == 0 and d_kv == 0.0


if __name__ == "__main__":
    ax.init(chip_num=1)
    run_check(2)
    run_check(4)
    print("DFLASH_DRAFT_MULTI_PYRUN_BIT_EXACT_OK")
