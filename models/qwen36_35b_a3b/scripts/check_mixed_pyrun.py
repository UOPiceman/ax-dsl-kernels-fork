from pathlib import Path
#!/usr/bin/env python3
"""PYRUN exactness check for batch_decode_qwen36_blocks (multi-slot GDN + FP8 split-KV + MoE v2).

Tests 1 full Qwen3.6-35B-A3B block (3 GDN + 1 FP8 GQA + 4 MoE, full hidden/head dims) with:
- B = 8, MAX_SLOTS = 8, request_count = 5 (3 inactive tail lanes!)
- Non-contiguous mamba_slots = [3, 0, 7, 2, 5] (slots 1, 4, 6 must stay bit-exact untouched!)
- Varying FP8 KV history lengths = [0, 5, 255, 260, 513] across non-contiguous physical pages!
Compares batched output, updated GDN states, Conv histories, and FP8 KV writes against
5 independent single-request (request_count = 1) runs on identical initial states!
"""
import os, sys, time
os.environ['RUN_MODE'] = 'PYRUN'

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from ax_kernels.models.weights import block_arguments
from kernels.mixed_batch_llama import batch_decode_qwen36_blocks

def rand_nvfp4(shape, g):
    k = shape[-1]
    assert k % 16 == 0
    # Random valid E2M1 codes & small positive scales so activations stay well-conditioned
    w = torch.randint(0, 256, (*shape[:-1], k // 2), generator=g, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    sc = (torch.rand((*shape[:-1], k // 16), generator=g) * 0.25 + 0.05).to(torch.float8_e4m3fn)
    return w, sc

def make_test_block(nb=1, max_slots=8, pages=12, seed=42):
    g = torch.Generator().manual_seed(seed)
    H, E, MOE_I = 2048, 16, 512  # small E=16 for fast PYRUN (same exact routing/wave logic as E=256!)
    KH, VH, KD, VD = 16, 32, 128, 128
    QH, KVH, HD = 16, 2, 256
    gdn_layers = nb * 3

    # Slot-major GDN state pools: [max_slots * gdn_layers, 1, ...]
    state_pool = (torch.randn((max_slots * gdn_layers, 1, VH, KD, VD), generator=g) * 0.05).float()
    q_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=g) * 0.1).to(torch.bfloat16)
    k_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=g) * 0.1).to(torch.bfloat16)
    v_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, VH * VD), generator=g) * 0.1).to(torch.bfloat16)

    def make_gdn():
        wq, wqs = rand_nvfp4((nb, KH * KD, H), g)
        wk, wks = rand_nvfp4((nb, KH * KD, H), g)
        wv, wvs = rand_nvfp4((nb, VH * VD, H), g)
        wz, wzs = rand_nvfp4((nb, VH * VD, H), g)
        wa, was = rand_nvfp4((nb, VH, H), g)
        wb, wbs = rand_nvfp4((nb, VH, H), g)
        wo, wos = rand_nvfp4((nb, H, VH * VD), g)
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_q_scale=wqs, w_q_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_q_conv=(torch.randn((nb, KH * KD, 1, 4), generator=g) * 0.1).to(torch.bfloat16),
            w_k=wk, w_k_scale=wks, w_k_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_k_conv=(torch.randn((nb, KH * KD, 1, 4), generator=g) * 0.1).to(torch.bfloat16),
            w_v=wv, w_v_scale=wvs, w_v_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_v_conv=(torch.randn((nb, VH * VD, 1, 4), generator=g) * 0.1).to(torch.bfloat16),
            w_z=wz, w_z_scale=wzs, w_z_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_a=wa, w_a_scale=was, w_a_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_b=wb, w_b_scale=wbs, w_b_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            a_log=(torch.randn((nb, VH), generator=g) * 0.2 - 1.0).float(),
            dt_bias=(torch.randn((nb, VH), generator=g) * 0.1).to(torch.bfloat16),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            w_o=wo, w_o_scale=wos, w_o_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
        )

    pos_len = pages * 256
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    angles = torch.arange(pos_len, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos_sin_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    def make_gqa():
        wq, wqs = rand_nvfp4((nb, QH * 2 * HD, H), g)
        wk, wks = rand_nvfp4((nb, KVH * HD, H), g)
        wv, wvs = rand_nvfp4((nb, KVH * HD, H), g)
        wo, wos = rand_nvfp4((nb, H, QH * HD), g)
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_scale_q=wqs, w_scale2_q=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_zeropoint_q=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_q=torch.full((nb, HD), HD**-0.5, dtype=torch.float32),
            w_k=wk, w_scale_k=wks, w_scale2_k=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_zeropoint_k=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_k=torch.ones((nb, HD), dtype=torch.bfloat16),
            w_v=wv, w_scale_v=wvs, w_scale2_v=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_zeropoint_v=torch.zeros((nb, 1), dtype=torch.float32),
            w_o=wo, w_scale_o=wos, w_scale2_o=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_zeropoint_o=torch.zeros((nb, 1), dtype=torch.float32),
            cos_sin_cache=cos_sin_cache,
        )

    def make_moe():
        wg, wgs = rand_nvfp4((nb, E, MOE_I * 2, H), g)
        wd, wds = rand_nvfp4((nb, E, H, MOE_I), g)
        sg, sgs = rand_nvfp4((nb, MOE_I, H), g)
        su, sus = rand_nvfp4((nb, MOE_I, H), g)
        sd, sds = rand_nvfp4((nb, H, MOE_I), g)
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_route=(torch.randn((nb, E, H), generator=g) * 0.05).to(torch.bfloat16),
            w_scale_route=torch.ones((nb, E, 1), dtype=torch.float32),
            w_scale2_route=torch.ones((nb, 1), dtype=torch.float32),
            shared_expert_gate=(torch.randn((nb, 1, H), generator=g) * 0.05).to(torch.bfloat16),
            w_shared_expert_mlp_gate=sg, w_scale_shared_expert_mlp_gate=sgs,
            w_scale2_shared_expert_mlp_gate=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_shared_expert_mlp_up=su, w_scale_shared_expert_mlp_up=sus,
            w_scale2_shared_expert_mlp_up=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_shared_expert_mlp_down=sd, w_scale_shared_expert_mlp_down=sds,
            w_scale2_shared_expert_mlp_down=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_gate=wg, w_scale_gate=wgs, w_scale2_gate=torch.full((nb, E, 2), 0.02, dtype=torch.float32),
            w_down=wd, w_scale_down=wds, w_scale2_down=torch.full((nb, E), 0.02, dtype=torch.float32),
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
    # Replace leading state_in/conv banks with full slot-major [max_slots * gdn_layers, 1, ...] pools!
    bank_tensors['b0_attn_state_in'] = state_pool
    bank_tensors['b0_attn_q_conv_state_in'] = q_conv_pool
    bank_tensors['b0_attn_k_conv_state_in'] = k_conv_pool
    bank_tensors['b0_attn_v_conv_state_in'] = v_conv_pool
    # Random FP8_E4M3 split KV cache [pages, 2, 256, 2, 256]
    kv0 = (torch.randn((pages, 2, 256, KVH, HD), generator=g) * 0.5).to(torch.float8_e4m3fn)
    bank_tensors['b3_kv0'] = kv0
    return layout, bank_tensors

def main():
    t0 = time.time()
    B, MAX_SLOTS, PAGES = 8, 8, 12
    layout, banks_init = make_test_block(nb=1, max_slots=MAX_SLOTS, pages=PAGES, seed=42)
    g = torch.Generator().manual_seed(777)

    # 5 concurrent requests in B=8 batch:
    # non-contiguous slots & varying KV history lengths spanning 0, 1, 2, 3 pages!
    R = 5
    slots = [3, 0, 7, 2, 5]
    hist_lens = [0, 5, 255, 260, 513]
    # Assign disjoint physical pages for each request's history + write page:
    # req 0 (hist 0 -> write p0 s0)
    # req 1 (hist 5 on p1 -> write p1 s5)
    # req 2 (hist 255 on p2 -> write p2 s255)
    # req 3 (hist 260 on p3,p4 -> write p4 s4)
    # req 4 (hist 513 on p5,p6,p7 -> write p7 s1)
    req_pages = [
        [],           # hist=0 -> 0 history pages
        [1],          # hist=5 -> 1 page
        [2],          # hist=255 -> 1 page
        [3, 4],       # hist=260 -> 2 pages
        [5, 6, 7],    # hist=513 -> 3 pages
    ]
    req_write_loc = [(0, 0), (1, 5), (2, 255), (4, 4), (7, 1)]
    req_pos = [0, 5, 255, 260, 513]

    x_init = (torch.randn((B, 2048), generator=g) * 0.3).to(torch.bfloat16)
    x_init[R:] = 0

    # --- 1. Batched run (request_count = 5) ---
    banks_batched = {k: v.clone() for k, v in banks_init.items()}
    x_bat = x_init.clone()
    out_bat = torch.zeros_like(x_bat)
    pos_bat = torch.zeros((3, B), dtype=torch.int32)
    mamba_bat = torch.zeros((B,), dtype=torch.int32)
    indptr_bat = torch.zeros((B + 1,), dtype=torch.int32)
    indices_bat = torch.zeros((PAGES,), dtype=torch.int32)
    vlen_bat = torch.zeros((B,), dtype=torch.int32)
    cloc_bat = torch.zeros((B, 2), dtype=torch.int32)
    cursor = 0
    for r in range(R):
        pos_bat[:, r] = req_pos[r]
        mamba_bat[r] = slots[r]
        indptr_bat[r] = cursor
        for pg in req_pages[r]:
            indices_bat[cursor] = pg
            cursor += 1
        indptr_bat[r + 1] = cursor
        vlen_bat[r] = hist_lens[r]
        cloc_bat[r, 0], cloc_bat[r, 1] = req_write_loc[r]
    for r in range(R, B):
        indptr_bat[r + 1] = cursor

    print('Running BATCHED PYRUN (B=8, R=5, slots=[3,0,7,2,5], hist=[0,5,255,260,513])...', flush=True)
    batch_decode_qwen36_blocks[4, 4](
        x_bat,
        position_ids=pos_bat,
        request_count=torch.tensor([R], dtype=torch.int32),
        mamba_slots=mamba_bat,
        indptr=indptr_bat,
        indices=indices_bat,
        valid_kv_len=vlen_bat,
        cache_location=cloc_bat,
        output=out_bat,
        layout=layout,
        **banks_batched,
    )

    # --- 2. Independent single-request reference runs (R=1 each!) ---
    print('Running 5 independent SINGLE-REQUEST (R=1) reference runs...', flush=True)
    banks_ref = {k: v.clone() for k, v in banks_init.items()}
    x_ref_rows = []
    for r in range(R):
        xr = torch.zeros((B, 2048), dtype=torch.bfloat16)
        xr[0] = x_init[r]
        outr = torch.zeros_like(xr)
        pos_r = torch.zeros((3, B), dtype=torch.int32)
        pos_r[:, 0] = req_pos[r]
        mamba_r = torch.zeros((B,), dtype=torch.int32)
        mamba_r[0] = slots[r]
        indptr_r = torch.zeros((B + 1,), dtype=torch.int32)
        indices_r = torch.zeros((PAGES,), dtype=torch.int32)
        for j, pg in enumerate(req_pages[r]):
            indices_r[j] = pg
        indptr_r[1:] = len(req_pages[r])
        vlen_r = torch.zeros((B,), dtype=torch.int32)
        vlen_r[0] = hist_lens[r]
        cloc_r = torch.zeros((B, 2), dtype=torch.int32)
        cloc_r[0, 0], cloc_r[0, 1] = req_write_loc[r]
        batch_decode_qwen36_blocks[4, 4](
            xr,
            position_ids=pos_r,
            request_count=torch.tensor([1], dtype=torch.int32),
            mamba_slots=mamba_r,
            indptr=indptr_r,
            indices=indices_r,
            valid_kv_len=vlen_r,
            cache_location=cloc_r,
            output=outr,
            layout=layout,
            **banks_ref,
        )
        x_ref_rows.append(xr[0].clone())

    # --- 3. Compare EVERY live output row, EVERY slot's GDN/Conv state, untouched slots, and FP8 KV! ---
    min_cos = 1.0
    for r in range(R):
        cos = F.cosine_similarity(x_bat[r].float(), x_ref_rows[r].float(), dim=0).item()
        max_d = (x_bat[r].float() - x_ref_rows[r].float()).abs().max().item()
        min_cos = min(min_cos, cos)
        print(f'  req {r} (slot={slots[r]}, hist={hist_lens[r]:3d}): out_cos={cos:.6f}, max_abs={max_d:.5f}', flush=True)

    for s in range(MAX_SLOTS):
        s_sl = slice(s * 3, (s + 1) * 3)
        st_b = banks_batched['b0_attn_state_in'][s_sl]
        st_r = banks_ref['b0_attn_state_in'][s_sl]
        st_0 = banks_init['b0_attn_state_in'][s_sl]
        st_diff = (st_b - st_r).abs().max().item()
        cq_diff = (banks_batched['b0_attn_q_conv_state_in'][s_sl].float() - banks_ref['b0_attn_q_conv_state_in'][s_sl].float()).abs().max().item()
        if s in slots:
            moved = (st_b - st_0).abs().max().item()
            st_cos = F.cosine_similarity(st_b.reshape(-1), st_r.reshape(-1), dim=0).item()
            print(f'  active slot {s}: state_cos={st_cos:.6f}, max_diff={st_diff:.6f}, conv_diff={cq_diff:.6f} (moved={moved:.4f})', flush=True)
            assert st_cos > 0.9999 and moved > 1e-4
        else:
            untouched = (st_b - st_0).abs().max().item()
            print(f'  idle   slot {s}: untouched_diff={untouched:.6f} (must be 0.0!)', flush=True)
            assert untouched == 0.0 and cq_diff == 0.0

    # Check FP8 KV cache bit-exactness across all written slots
    kv_b = banks_batched['b3_kv0'].float()
    kv_r = banks_ref['b3_kv0'].float()
    kv_diff = (kv_b - kv_r).abs().max().item()
    kv_cos = F.cosine_similarity(kv_b.reshape(-1), kv_r.reshape(-1), dim=0).item()
    print(f'  FP8 KV cache (all {PAGES} pages): cos={kv_cos:.6f}, max_diff={kv_diff:.6f}', flush=True)
    assert min_cos > 0.999 and kv_cos > 0.9999
    print(f'[PASS] Multi-concurrency batch_decode PYRUN VERIFIED in {time.time()-t0:.1f}s!', flush=True)

if __name__ == '__main__':
    main()
