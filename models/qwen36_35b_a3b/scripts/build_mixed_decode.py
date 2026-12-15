#!/usr/bin/env python3
"""Compile 40-layer Qwen3.6-35B-A3B multi-concurrency batch-decode AXModel (256K FP8 split-KV, MAX_SLOTS=16)."""
import argparse, os, shutil, sys, time
from pathlib import Path

os.environ['RUN_MODE'] = 'BRUN'

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from ax_kernels.models.weights import block_arguments
from kernels.mixed_batch_llama import batch_decode_qwen36_blocks


def meta_nvfp4(shape):
    k = shape[-1]
    w = torch.empty((*shape[:-1], k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    sc = torch.empty((*shape[:-1], k // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return w, sc


def build_256k_multislot_metadata(nb=10, max_slots=16, pages=1024):
    H, E, MOE_I = 2048, 256, 512
    KH, VH, KD, VD = 16, 32, 128, 128
    QH, KVH, HD = 16, 2, 256
    gdn_layers = nb * 3
    ctx_len = pages * 256

    state_pool = torch.empty((max_slots * gdn_layers, 1, VH, KD, VD), dtype=torch.float32)
    q_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    k_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, KH * KD), dtype=torch.bfloat16)
    v_conv_pool = torch.empty((max_slots * gdn_layers, 1, 3, VH * VD), dtype=torch.bfloat16)

    def make_gdn():
        wq, wqs = meta_nvfp4((nb, KH * KD, H))
        wk, wks = meta_nvfp4((nb, KH * KD, H))
        wv, wvs = meta_nvfp4((nb, VH * VD, H))
        wz, wzs = meta_nvfp4((nb, VH * VD, H))
        wa, was = meta_nvfp4((nb, VH, H))
        wb, wbs = meta_nvfp4((nb, VH, H))
        wo, wos = meta_nvfp4((nb, H, VH * VD))
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_q_scale=wqs, w_q_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_q_conv=torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_k=wk, w_k_scale=wks, w_k_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_k_conv=torch.zeros((nb, KH * KD, 1, 4), dtype=torch.bfloat16),
            w_v=wv, w_v_scale=wvs, w_v_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_v_conv=torch.zeros((nb, VH * VD, 1, 4), dtype=torch.bfloat16),
            w_z=wz, w_z_scale=wzs, w_z_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_a=wa, w_a_scale=was, w_a_scale2=torch.ones((nb, 1), dtype=torch.float32),
            w_b=wb, w_b_scale=wbs, w_b_scale2=torch.ones((nb, 1), dtype=torch.float32),
            a_log=torch.zeros((nb, VH), dtype=torch.float32),
            dt_bias=torch.zeros((nb, VH), dtype=torch.bfloat16),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            w_o=wo, w_o_scale=wos, w_o_scale2=torch.ones((nb, 1), dtype=torch.float32),
        )

    cos_sin_cache = torch.empty((ctx_len, 64), dtype=torch.float32)

    def make_gqa():
        wq, wqs = meta_nvfp4((nb, QH * 2 * HD, H))
        wk, wks = meta_nvfp4((nb, KVH * HD, H))
        wv, wvs = meta_nvfp4((nb, KVH * HD, H))
        wo, wos = meta_nvfp4((nb, H, QH * HD))
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_scale_q=wqs, w_scale2_q=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_q=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_q=torch.ones((nb, HD), dtype=torch.float32),
            w_k=wk, w_scale_k=wks, w_scale2_k=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_k=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_k=torch.ones((nb, HD), dtype=torch.bfloat16),
            w_v=wv, w_scale_v=wvs, w_scale2_v=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_v=torch.zeros((nb, 1), dtype=torch.float32),
            w_o=wo, w_scale_o=wos, w_scale2_o=torch.ones((nb, 1), dtype=torch.float32),
            w_zeropoint_o=torch.zeros((nb, 1), dtype=torch.float32),
            cos_sin_cache=cos_sin_cache,
        )

    def make_moe():
        wg, wgs = meta_nvfp4((nb, E, MOE_I * 2, H))
        wd, wds = meta_nvfp4((nb, E, H, MOE_I))
        sg, sgs = meta_nvfp4((nb, MOE_I, H))
        su, sus = meta_nvfp4((nb, MOE_I, H))
        sd, sds = meta_nvfp4((nb, H, MOE_I))
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_route=torch.zeros((nb, E, H), dtype=torch.bfloat16),
            w_scale_route=torch.ones((nb, E, 1), dtype=torch.float32),
            w_scale2_route=torch.ones((nb, 1), dtype=torch.float32),
            shared_expert_gate=torch.zeros((nb, 1, H), dtype=torch.bfloat16),
            w_shared_expert_mlp_gate=sg, w_scale_shared_expert_mlp_gate=sgs,
            w_scale2_shared_expert_mlp_gate=torch.ones((nb, 1), dtype=torch.float32),
            w_shared_expert_mlp_up=su, w_scale_shared_expert_mlp_up=sus,
            w_scale2_shared_expert_mlp_up=torch.ones((nb, 1), dtype=torch.float32),
            w_shared_expert_mlp_down=sd, w_scale_shared_expert_mlp_down=sds,
            w_scale2_shared_expert_mlp_down=torch.ones((nb, 1), dtype=torch.float32),
            w_gate=wg, w_scale_gate=wgs, w_scale2_gate=torch.ones((nb, E, 2), dtype=torch.float32),
            w_down=wd, w_scale_down=wds, w_scale2_down=torch.ones((nb, E), dtype=torch.float32),
        )

    gdn_banks = [make_gdn() for _ in range(3)]
    gqa_bank = make_gqa()
    moe_banks = [make_moe() for _ in range(4)]

    layers = []
    for bi in range(nb):
        for phase in range(4):
            mlp_i = {k: v[bi] for k, v in moe_banks[phase].items()}
            if phase < 3:
                ord_gdn = bi * 3 + phase
                attn_i = {k: v[bi] for k, v in gdn_banks[phase].items()}
                attn_i['state_in'] = state_pool[ord_gdn]
                attn_i['q_conv_state_in'] = q_conv_pool[ord_gdn]
                attn_i['k_conv_state_in'] = k_conv_pool[ord_gdn]
                attn_i['v_conv_state_in'] = v_conv_pool[ord_gdn]
                layers.append((None, attn_i, mlp_i))
            else:
                attn_i = {k: (v if k == 'cos_sin_cache' else v[bi]) for k, v in gqa_bank.items()}
                layers.append((None, attn_i, mlp_i))

    layout, bank_tensors = block_arguments(layers, 'moe', layers_per_block=4)
    bank_tensors['b0_attn_state_in'] = state_pool
    bank_tensors['b0_attn_q_conv_state_in'] = q_conv_pool
    bank_tensors['b0_attn_k_conv_state_in'] = k_conv_pool
    bank_tensors['b0_attn_v_conv_state_in'] = v_conv_pool
    for j in range(nb):
        bank_tensors[f'b3_kv{j}'] = torch.empty((pages, 2, 256, KVH, HD), dtype=torch.uint8).view(torch.float8_e4m3fn)
    return layout, bank_tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=int, default=8, choices=[8, 16])
    ap.add_argument('--max-slots', type=int, default=16)
    ap.add_argument('--pages', type=int, default=1024)
    ap.add_argument('--out', default=f'{ROOT}/out')
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ax.init(chip_num=1)

    B, NB, H = args.rows, 10, 2048
    t0 = time.time()
    layout, bank_tensors = build_256k_multislot_metadata(nb=NB, max_slots=args.max_slots, pages=args.pages)
    print(f'Prepared {len(bank_tensors)} banks (NB={NB}, B={B}, MAX_SLOTS={args.max_slots}, PAGES={args.pages}) in {time.time()-t0:.1f}s', flush=True)

    t1 = time.time()
    compiled = batch_decode_qwen36_blocks[4, 4].compile(
        torch.zeros((B, H), dtype=torch.bfloat16),
        position_ids=torch.zeros((3, B), dtype=torch.int32),
        request_count=torch.tensor([B], dtype=torch.int32),
        mamba_slots=torch.arange(B, dtype=torch.int32),
        indptr=torch.arange(B + 1, dtype=torch.int32),
        indices=torch.arange(args.pages, dtype=torch.int32),
        valid_kv_len=torch.ones((B,), dtype=torch.int32),
        cache_location=torch.zeros((B, 2), dtype=torch.int32),
        output=torch.zeros((B, H), dtype=torch.bfloat16),
        layout=layout,
        **bank_tensors,
    )
    dst = out_dir / f'qwen36_batch_decode_b{B}_s{args.max_slots}_256k_fp8kv.axmodel'
    shutil.copy2(str(compiled), dst)
    print(f'Compiled {dst} ({dst.stat().st_size:,} B) in {time.time()-t1:.1f}s', flush=True)


if __name__ == '__main__':
    main()
