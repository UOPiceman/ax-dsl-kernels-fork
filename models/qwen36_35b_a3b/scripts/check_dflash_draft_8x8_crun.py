#!/usr/bin/env python3
"""1-layer CRUN check for dflash2_draft_8x8_layers: padded 5/8 active + full 8/8 back-to-back."""
import os, sys
from pathlib import Path
os.environ["RUN_MODE"] = "CRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from ax_kernels.models.weights import block_arguments
from kernels.dflash_draft_multi import dflash2_draft_8x8_layers

ax.init(chip_num=1)
L, H, I, QH, KVH, HD, V, B, PAGES, S = 1, 2048, 6144, 32, 8, 128, 2048, 8, 16, 8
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
kv_pool = ((torch.rand((L, PAGES, 2, KVH, 256, HD)) - 0.5) * 0.5).to(torch.float8_e4m3fn)

layers = [(kv_pool[li],
    dict(w_norm_attn=torch.ones((H,), dtype=torch.float32),
         w_q=wq[li], w_scale_q=wsq[li], w_scale2_q=ws2q[li], w_zeropoint_q=wzq[li], w_norm_q=torch.ones((HD,), dtype=torch.float32),
         w_k=wk[li], w_scale_k=wsk[li], w_scale2_k=ws2k[li], w_zeropoint_k=wzk[li], w_norm_k=torch.ones((HD,), dtype=torch.float32),
         w_v=wv[li], w_scale_v=wsv[li], w_scale2_v=ws2v[li], w_zeropoint_v=wzv[li],
         w_o=wo[li], w_scale_o=wso[li], w_scale2_o=ws2o[li], w_zeropoint_o=wzo[li]),
    dict(w_norm=torch.ones((H,), dtype=torch.float32), input_permutation=torch.zeros((1,), dtype=torch.int32),
         w1=w1[li], w_scale1=ws1[li], w_scale2_1=ws21[li], w_zp_scale1=wz1[li],
         w2=w2[li], w_scale2=ws2[li], w_scale2_2=ws22[li], w_zp_scale2=wz2[li],
         w3=w3[li], w_scale3=ws3[li], w_scale2_3=ws23[li], w_zp_scale3=wz3[li])) for li in range(L)]
layout, wdict = block_arguments(layers, "mlp", layers_per_block=1)
wdict.pop("kv_pool", None)
wdict.update(dict(
    hidden_norm_w=torch.ones(H, dtype=torch.float32),
    lm_norm_weight=torch.ones(H, dtype=torch.float32),
    lm_head_weight=lmw, lm_head_scale=lms, lm_head_scale2=lms2,
    df2_attn_conv_w=acw, df2_attn_conv_scale=acs, df2_attn_conv_scale2=torch.full((L, 1), 0.05, dtype=torch.float32),
    df2_attn_conv_base=torch.randn((L, 4, H), dtype=torch.bfloat16) * 0.1,
    df2_ffn_conv_w=fcw, df2_ffn_conv_scale=fcs, df2_ffn_conv_scale2=torch.full((L, 1), 0.05, dtype=torch.float32),
    df2_ffn_conv_base=torch.randn((L, 4, H), dtype=torch.bfloat16) * 0.1,
))

rows = S * B
def run_case(tag, active_n):
    cl = torch.zeros((rows, 2), dtype=torch.int32)
    cval = torch.zeros((S,), dtype=torch.int32)
    indptr = torch.zeros((S + 1,), dtype=torch.int32)
    indices = torch.zeros((PAGES,), dtype=torch.int32)
    vlen = torch.zeros((S,), dtype=torch.int32)
    cur = 0
    for s in range(S):
        if s < active_n:
            cval[s] = 4 if s % 2 else 8
            for r in range(B):
                cl[s * B + r, 0] = s if r < cval[s] else (PAGES - 1)
                cl[s * B + r, 1] = (20 + r) if r < cval[s] else 0
            indices[cur] = s
            cur += 1
            indptr[s + 1] = cur
            vlen[s] = 20 + int(cval[s])
        else:
            for r in range(B):
                cl[s * B + r, 0] = PAGES - 1
                cl[s * B + r, 1] = 0
            indptr[s + 1] = cur
            vlen[s] = 0
    om = torch.zeros((rows, H), dtype=torch.bfloat16)
    idm = torch.zeros((rows,), dtype=torch.int32)
    tkvm = torch.zeros((rows, 16), dtype=torch.float32)
    tkim = torch.zeros((rows, 16), dtype=torch.int32)
    hxm = torch.zeros((rows, H), dtype=torch.bfloat16)
    dflash2_draft_8x8_layers[4, 4](
        torch.randn((rows, H), dtype=torch.bfloat16) * 0.5,
        ctx_raw=torch.randn((rows, H), dtype=torch.bfloat16) * 0.5,
        ctx_valid=cval,
        ctx_position_ids=torch.arange(rows, dtype=torch.int32),
        ctx_cache_location=cl,
        noise_position_ids=torch.arange(rows, dtype=torch.int32),
        indptr=indptr,
        indices=indices,
        valid_kv_len=vlen,
        kv_pool=kv_pool,
        cos_ctx=torch.randn((rows, 64), dtype=torch.float32),
        sin_ctx=torch.randn((rows, 64), dtype=torch.float32),
        cos_noise=torch.randn((rows, 64), dtype=torch.float32),
        sin_noise=torch.randn((rows, 64), dtype=torch.float32),
        output=om, draft_ids=idm, draft_topk_vals=tkvm, draft_topk_ids=tkim, head_x=hxm,
        layout=layout, **wdict,
    )
    bad_nan = torch.isnan(tkvm).any().item() or torch.isnan(om).any().item()
    bad_inf = torch.isinf(tkvm).any().item() or torch.isinf(om).any().item()
    print(f"{tag}: active={active_n} nan={bad_nan} inf={bad_inf} s0_top={tkim[1,:3].tolist()} s4_top={tkim[33,:3].tolist()} s7_top={tkim[57,:3].tolist()}", flush=True)
    assert not bad_nan and not bad_inf, f"{tag} FAILED nan/inf!"

run_case("CRUN_8x8_call1_padded5", 5)
run_case("CRUN_8x8_call2_full8", 8)
print("ALL_CRUN_8X8_PASSED", flush=True)
