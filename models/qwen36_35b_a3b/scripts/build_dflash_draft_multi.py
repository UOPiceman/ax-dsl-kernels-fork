#!/usr/bin/env python3
"""Compile unified-kv_pool (512 pages) DFlash2 kernels for Qwen3.6-35B-A3B: ctx_prefill, draft1, draft2, draft4."""
import argparse, os, shutil, sys, time
from pathlib import Path

os.environ["RUN_MODE"] = "BRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from ax_kernels.models.weights import block_arguments
from kernels.dflash_draft import dflash_ctx_prefill_layers, dflash_draft_layers
from kernels.dflash_draft_multi import dflash2_draft_2x8_layers, dflash2_draft_4x8_layers, dflash2_draft_8x8_layers


def build_dflash2_metadata(L=6, H=2048, I=6144, QH=32, KVH=8, HD=128, V=248320, PAGES=512, ctx_only=False):
    def meta_nvfp4(shape):
        w = torch.empty((*shape[:-1], shape[-1] // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        s = torch.empty((*shape[:-1], shape[-1] // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
        s2 = torch.ones((shape[0], 1) if len(shape) == 3 else (1,), dtype=torch.float32)
        zp = torch.zeros((shape[0], 1), dtype=torch.bfloat16) if len(shape) == 3 else None
        return w, s, s2, zp

    wk, wsk, ws2k, wzk = meta_nvfp4((L, KVH * HD, H))
    wv, wsv, ws2v, wzv = meta_nvfp4((L, KVH * HD, H))
    dummy_kv = torch.empty((L, PAGES, 2, KVH, 256, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)

    if ctx_only:
        layers = []
        for li in range(L):
            attn = dict(
                w_k=wk[li], w_scale_k=wsk[li], w_scale2_k=ws2k[li],
                w_norm_k=torch.empty((HD,), dtype=torch.float32),
                w_v=wv[li], w_scale_v=wsv[li], w_scale2_v=ws2v[li],
            )
            layers.append((dummy_kv[li], attn, {}))
        layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=1)
        bank_tensors["hidden_norm_w"] = torch.empty((H,), dtype=torch.float32)
        return layout, bank_tensors

    wq, wsq, ws2q, wzq = meta_nvfp4((L, QH * HD, H))
    wo, wso, ws2o, wzo = meta_nvfp4((L, H, QH * HD))
    w1, ws1, ws21, wz1 = meta_nvfp4((L, I, H))
    w2, ws2, ws22, wz2 = meta_nvfp4((L, I, H))
    w3, ws3, ws23, wz3 = meta_nvfp4((L, H, I))
    lmw, lms, lms2, _ = meta_nvfp4((V, H))
    acw, acs, _, _ = meta_nvfp4((L, 512, H))
    fcw, fcs, _, _ = meta_nvfp4((L, 512, H))

    layers = []
    for li in range(L):
        attn = dict(
            w_norm_attn=torch.empty((H,), dtype=torch.float32),
            w_q=wq[li], w_scale_q=wsq[li], w_scale2_q=ws2q[li], w_zeropoint_q=wzq[li],
            w_norm_q=torch.empty((HD,), dtype=torch.float32),
            w_k=wk[li], w_scale_k=wsk[li], w_scale2_k=ws2k[li], w_zeropoint_k=wzk[li],
            w_norm_k=torch.empty((HD,), dtype=torch.float32),
            w_v=wv[li], w_scale_v=wsv[li], w_scale2_v=ws2v[li], w_zeropoint_v=wzv[li],
            w_o=wo[li], w_scale_o=wso[li], w_scale2_o=ws2o[li], w_zeropoint_o=wzo[li],
        )
        mlp = dict(
            w_norm=torch.empty((H,), dtype=torch.float32),
            input_permutation=torch.empty((1,), dtype=torch.int32),
            w1=w1[li], w_scale1=ws1[li], w_scale2_1=ws21[li], w_zp_scale1=wz1[li],
            w2=w2[li], w_scale2=ws2[li], w_scale2_2=ws22[li], w_zp_scale2=wz2[li],
            w3=w3[li], w_scale3=ws3[li], w_scale2_3=ws23[li], w_zp_scale3=wz3[li],
        )
        layers.append((dummy_kv[li], attn, mlp))

    layout, bank_tensors = block_arguments(layers, "mlp", layers_per_block=1)
    bank_tensors.update(dict(
        hidden_norm_w=torch.empty((H,), dtype=torch.float32),
        lm_norm_weight=torch.empty((H,), dtype=torch.float32),
        lm_head_weight=lmw, lm_head_scale=lms, lm_head_scale2=lms2,
        df2_attn_conv_w=acw, df2_attn_conv_scale=acs, df2_attn_conv_scale2=torch.empty((L, 1), dtype=torch.float32),
        df2_attn_conv_base=torch.empty((L, 4, H), dtype=torch.bfloat16),
        df2_ffn_conv_w=fcw, df2_ffn_conv_scale=fcs, df2_ffn_conv_scale2=torch.empty((L, 1), dtype=torch.float32),
        df2_ffn_conv_base=torch.empty((L, 4, H), dtype=torch.bfloat16),
    ))
    return layout, bank_tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ctx_prefill", "draft1", "draft2", "draft4", "draft8"])
    ap.add_argument("--pages", type=int, default=512)
    ap.add_argument("--out", default=f"{ROOT}/out")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    L, H, KVH, HD, V, PAGES = 6, 2048, 8, 128, 248320, args.pages
    t0 = time.time()

    if args.mode == "ctx_prefill":
        C = 256
        layout, wdict = build_dflash2_metadata(L=L, H=H, KVH=KVH, HD=HD, PAGES=PAGES, ctx_only=True)
        compiled = dflash_ctx_prefill_layers[4, 4].compile(
            torch.empty((C, H), dtype=torch.bfloat16),
            ctx_valid=torch.empty((1,), dtype=torch.int32),
            ctx_position_ids=torch.empty((C,), dtype=torch.int32),
            ctx_cache_location=torch.empty((C, 2), dtype=torch.int32),
            cos_ctx=torch.empty((C, HD // 2), dtype=torch.float32),
            sin_ctx=torch.empty((C, HD // 2), dtype=torch.float32),
            done_out=torch.empty((1,), dtype=torch.int32),
            layout=layout,
            **wdict,
        )
        dst = out_dir / f"qwen36_dflash_ctx_prefill256_p{PAGES}.axmodel"
    elif args.mode == "draft1":
        B = 8
        layout, wdict = build_dflash2_metadata(L=L, H=H, KVH=KVH, HD=HD, V=V, PAGES=PAGES)
        compiled = dflash_draft_layers[4, 4].compile(
            torch.empty((B, H), dtype=torch.bfloat16),
            ctx_raw=torch.empty((B, H), dtype=torch.bfloat16),
            ctx_valid=torch.empty((1,), dtype=torch.int32),
            ctx_position_ids=torch.empty((B,), dtype=torch.int32),
            ctx_cache_location=torch.empty((B, 2), dtype=torch.int32),
            noise_position_ids=torch.empty((B,), dtype=torch.int32),
            indptr=torch.empty((2,), dtype=torch.int32),
            indices=torch.empty((PAGES,), dtype=torch.int32),
            valid_kv_len=torch.empty((1,), dtype=torch.int32),
            cos_ctx=torch.empty((B, HD // 2), dtype=torch.float32),
            sin_ctx=torch.empty((B, HD // 2), dtype=torch.float32),
            cos_noise=torch.empty((B, HD // 2), dtype=torch.float32),
            sin_noise=torch.empty((B, HD // 2), dtype=torch.float32),
            output=torch.empty((B, H), dtype=torch.bfloat16),
            draft_ids=torch.empty((B,), dtype=torch.int32),
            draft_topk_vals=torch.empty((B, 16), dtype=torch.float32),
            draft_topk_ids=torch.empty((B, 16), dtype=torch.int32),
            head_x=torch.empty((B, H), dtype=torch.bfloat16),
            layout=layout,
            **wdict,
        )
        dst = out_dir / f"qwen36_dflash2_draft_b8_p{PAGES}_v{V}.axmodel"
    else:
        S = {"draft2": 2, "draft4": 4, "draft8": 8}[args.mode]
        ROWS = S * 8
        layout, wdict = build_dflash2_metadata(L=L, H=H, KVH=KVH, HD=HD, V=V, PAGES=PAGES)
        fn = {2: dflash2_draft_2x8_layers, 4: dflash2_draft_4x8_layers, 8: dflash2_draft_8x8_layers}[S]
        compiled = fn[4, 4].compile(
            torch.empty((ROWS, H), dtype=torch.bfloat16),
            ctx_raw=torch.empty((ROWS, H), dtype=torch.bfloat16),
            ctx_valid=torch.empty((S,), dtype=torch.int32),
            ctx_position_ids=torch.empty((ROWS,), dtype=torch.int32),
            ctx_cache_location=torch.empty((ROWS, 2), dtype=torch.int32),
            noise_position_ids=torch.empty((ROWS,), dtype=torch.int32),
            indptr=torch.empty((S + 1,), dtype=torch.int32),
            indices=torch.empty((PAGES,), dtype=torch.int32),
            valid_kv_len=torch.empty((S,), dtype=torch.int32),
            cos_ctx=torch.empty((ROWS, HD // 2), dtype=torch.float32),
            sin_ctx=torch.empty((ROWS, HD // 2), dtype=torch.float32),
            cos_noise=torch.empty((ROWS, HD // 2), dtype=torch.float32),
            sin_noise=torch.empty((ROWS, HD // 2), dtype=torch.float32),
            output=torch.empty((ROWS, H), dtype=torch.bfloat16),
            draft_ids=torch.empty((ROWS,), dtype=torch.int32),
            draft_topk_vals=torch.empty((ROWS, 16), dtype=torch.float32),
            draft_topk_ids=torch.empty((ROWS, 16), dtype=torch.int32),
            head_x=torch.empty((ROWS, H), dtype=torch.bfloat16),
            layout=layout,
            **wdict,
        )
        dst = out_dir / f"qwen36_dflash2_draft_{S}x8_p{PAGES}_v{V}.axmodel"

    shutil.copy2(Path(compiled), dst)
    print(f"Built {dst} ({dst.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
