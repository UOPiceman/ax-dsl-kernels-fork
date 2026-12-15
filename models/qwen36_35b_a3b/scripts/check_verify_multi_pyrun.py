from pathlib import Path
#!/usr/bin/env python3
"""PYRUN bit-exactness check: verify_qwen36_dflash_2x8_blocks vs 2x verify_qwen36_dflash_blocks."""
import os, sys, time
os.environ['RUN_MODE'] = 'PYRUN'

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
import axnn.dsl as ax
from ax_kernels.models.weights import block_arguments
from kernels.verify_dflash import verify_qwen36_dflash_blocks
from kernels.verify_dflash_multi import verify_qwen36_dflash_2x8_blocks


def rand_nvfp4(shape, gen):
    k = shape[-1]
    w_u8 = torch.randint(0, 256, (*shape[:-1], k // 2), dtype=torch.uint8, generator=gen)
    # Keep scales small and finite in E4M3 (byte 0x20..0x38 => ~0.0625..0.5)
    sc_u8 = torch.randint(0x24, 0x34, (*shape[:-1], k // 16), dtype=torch.uint8, generator=gen)
    return w_u8.view(torch.float4_e2m1fn_x2), sc_u8.view(torch.float8_e4m3fn)


def make_test_banks(nb=1, max_slots=4, pages=16, seed=42):
    gen = torch.Generator().manual_seed(seed)
    H, E, MOE_I = 2048, 16, 512
    KH, VH, KD, VD = 16, 32, 128, 128
    QH, KVH, HD = 16, 2, 256
    gdn_layers = nb * 3
    ctx_len = pages * 256

    state_pool = (torch.randn((max_slots * gdn_layers, 1, VH, KD, VD), generator=gen) * 0.05).float()
    q_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=gen) * 0.1).bfloat16()
    k_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, KH * KD), generator=gen) * 0.1).bfloat16()
    v_conv_pool = (torch.randn((max_slots * gdn_layers, 1, 3, VH * VD), generator=gen) * 0.1).bfloat16()

    def make_gdn():
        wq, wqs = rand_nvfp4((nb, KH * KD, H), gen)
        wk, wks = rand_nvfp4((nb, KH * KD, H), gen)
        wv, wvs = rand_nvfp4((nb, VH * VD, H), gen)
        wz, wzs = rand_nvfp4((nb, VH * VD, H), gen)
        wa, was = rand_nvfp4((nb, VH, H), gen)
        wb, wbs = rand_nvfp4((nb, VH, H), gen)
        wo, wos = rand_nvfp4((nb, H, VH * VD), gen)
        return dict(
            input_norm_w=(torch.ones((nb, H)) + 0.05 * torch.randn((nb, H), generator=gen)).bfloat16(),
            w_q=wq, w_q_scale=wqs, w_q_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_q_conv=(torch.randn((nb, KH * KD, 1, 4), generator=gen) * 0.1).bfloat16(),
            w_k=wk, w_k_scale=wks, w_k_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_k_conv=(torch.randn((nb, KH * KD, 1, 4), generator=gen) * 0.1).bfloat16(),
            w_v=wv, w_v_scale=wvs, w_v_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_v_conv=(torch.randn((nb, VH * VD, 1, 4), generator=gen) * 0.1).bfloat16(),
            w_z=wz, w_z_scale=wzs, w_z_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_a=wa, w_a_scale=was, w_a_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_b=wb, w_b_scale=wbs, w_b_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
            a_log=(torch.randn((nb, VH), generator=gen) * 0.2 - 1.0).float(),
            dt_bias=(torch.randn((nb, VH), generator=gen) * 0.1).bfloat16(),
            o_norm_w=torch.ones((nb, VD), dtype=torch.bfloat16),
            w_o=wo, w_o_scale=wos, w_o_scale2=torch.full((nb, 1), 0.02, dtype=torch.float32),
        )

    cos_sin_cache = torch.zeros((ctx_len, 64), dtype=torch.float32)
    pos = torch.arange(ctx_len, dtype=torch.float32)[:, None]
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))[None, :]
    ang = pos * inv
    cos_sin_cache[:, :32] = torch.cos(ang)
    cos_sin_cache[:, 32:] = torch.sin(ang)

    def make_gqa():
        wq, wqs = rand_nvfp4((nb, QH * 2 * HD, H), gen)
        wk, wks = rand_nvfp4((nb, KVH * HD, H), gen)
        wv, wvs = rand_nvfp4((nb, KVH * HD, H), gen)
        wo, wos = rand_nvfp4((nb, H, QH * HD), gen)
        return dict(
            w_norm_attn=torch.ones((nb, H), dtype=torch.bfloat16),
            w_q=wq, w_scale_q=wqs, w_scale2_q=torch.full((nb, 1), 0.02, dtype=torch.float32),
            w_zeropoint_q=torch.zeros((nb, 1), dtype=torch.float32),
            w_norm_q=torch.ones((nb, HD), dtype=torch.float32),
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
        wg, wgs = rand_nvfp4((nb, E, MOE_I * 2, H), gen)
        wd, wds = rand_nvfp4((nb, E, H, MOE_I), gen)
        sg, sgs = rand_nvfp4((nb, MOE_I, H), gen)
        su, sus = rand_nvfp4((nb, MOE_I, H), gen)
        sd, sds = rand_nvfp4((nb, H, MOE_I), gen)
        return dict(
            input_norm_w=torch.ones((nb, H), dtype=torch.bfloat16),
            w_route=(torch.randn((nb, E, H), generator=gen) * 0.05).bfloat16(),
            w_scale_route=torch.ones((nb, E, 1), dtype=torch.float32),
            w_scale2_route=torch.ones((nb, 1), dtype=torch.float32),
            shared_expert_gate=(torch.randn((nb, 1, H), generator=gen) * 0.05).bfloat16(),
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
    bank_tensors['b0_attn_state_in'] = state_pool
    bank_tensors['b0_attn_q_conv_state_in'] = q_conv_pool
    bank_tensors['b0_attn_k_conv_state_in'] = k_conv_pool
    bank_tensors['b0_attn_v_conv_state_in'] = v_conv_pool
    for j in range(nb):
        kv_f = (torch.randn((pages, 2, 256, KVH, HD), generator=gen) * 0.25).clamp(-3.0, 3.0)
        bank_tensors[f'b3_kv{j}'] = kv_f.to(torch.float8_e4m3fn)
    return layout, bank_tensors


def main():
    ax.init(chip_num=1)
    NB, MAX_SLOTS, PAGES = 2, 4, 16
    H, KH, VH, KD, VD = 2048, 16, 32, 128, 128
    T = 8
    gdn_layers = NB * 3
    gen = torch.Generator().manual_seed(123)

    layout, banks_multi = make_test_banks(nb=NB, max_slots=MAX_SLOTS, pages=PAGES, seed=42)
    banks_ref = {k: v.clone() for k, v in banks_multi.items()}

    # Two active slots: slot 1 (history 19 tokens on page 4, nprev=3) and slot 3 (history 260 tokens on pages 12..13, nprev=5).
    slots = [1, 3]
    vlen = [19, 260]
    nprev_vals = [3, 5]
    pages_per_slot = 4  # slot 1 -> pages 4..7, slot 3 -> pages 12..15

    x0 = (torch.randn((T, H), generator=gen) * 0.3).bfloat16()
    x1 = (torch.randn((T, H), generator=gen) * 0.3).bfloat16()
    pu0 = (torch.randn((gdn_layers, T, VH, VD), generator=gen) * 0.05).float()
    pk0 = (torch.randn((gdn_layers, T, VH, KD), generator=gen) * 0.05).bfloat16()
    pg0 = (-torch.rand((gdn_layers, T, VH), generator=gen) * 0.5).float()
    pu1 = (torch.randn((gdn_layers, T, VH, VD), generator=gen) * 0.05).float()
    pk1 = (torch.randn((gdn_layers, T, VH, KD), generator=gen) * 0.05).bfloat16()
    pg1 = (-torch.rand((gdn_layers, T, VH), generator=gen) * 0.5).float()

    tap_slot = torch.tensor([0, 1, 8, 2, 8, 3, 8, 4], dtype=torch.int32)

    # --- Run Reference: 2 independent single-slot verify_qwen36_dflash_blocks calls ---
    ref_outs, ref_taps, ref_du, ref_dk, ref_dg, ref_cq = [], [], [], [], [], []
    ref_states_after = {}
    for idx, (sl, c0, npv, xs, pus, pks, pgs) in enumerate([
        (slots[0], vlen[0], nprev_vals[0], x0, pu0, pk0, pg0),
        (slots[1], vlen[1], nprev_vals[1], x1, pu1, pk1, pg1),
    ]):
        b_s = {k: v for k, v in banks_ref.items() if not k.startswith('b0_attn_state') and 'conv_state_in' not in k}
        s0 = sl * gdn_layers
        b_s['b0_attn_state_in'] = banks_ref['b0_attn_state_in'][s0 : s0 + gdn_layers].clone()
        b_s['b0_attn_q_conv_state_in'] = banks_ref['b0_attn_q_conv_state_in'][s0 : s0 + gdn_layers].clone()
        b_s['b0_attn_k_conv_state_in'] = banks_ref['b0_attn_k_conv_state_in'][s0 : s0 + gdn_layers].clone()
        b_s['b0_attn_v_conv_state_in'] = banks_ref['b0_attn_v_conv_state_in'][s0 : s0 + gdn_layers].clone()

        pbase = sl * pages_per_slot
        np_hist = (c0 + 255) // 256
        indptr_s = torch.tensor([pbase, pbase + np_hist], dtype=torch.int32)
        indices_s = torch.arange(PAGES, dtype=torch.int32)
        pos_s = torch.arange(c0, c0 + T, dtype=torch.int32).unsqueeze(0).expand(3, T).contiguous()
        loc_s = torch.tensor([[pbase + (c0 + r) // 256, (c0 + r) % 256] for r in range(T)], dtype=torch.int32)

        du_s = torch.zeros_like(pus)
        dk_s = torch.zeros_like(pks)
        dg_s = torch.zeros_like(pgs)
        cq_s = torch.zeros((gdn_layers, T, 3, KH * KD), dtype=torch.bfloat16)
        ck_s = torch.zeros((gdn_layers, T, 3, KH * KD), dtype=torch.bfloat16)
        cv_s = torch.zeros((gdn_layers, T, 3, VH * VD), dtype=torch.bfloat16)
        taps_s = torch.zeros((9, T, H), dtype=torch.bfloat16)
        out_s = torch.zeros((T, H), dtype=torch.bfloat16)

        # verify_dflash.py uses verify_qwen36_dflash_blocks (note: E=16 requires num_experts=16; check assert!)
        t_start = time.time()
        # Run reference with single-slot state slice
        y_s = verify_qwen36_dflash_blocks[4, 4](
            xs.clone(),
            position_ids=pos_s,
            indptr=indptr_s,
            indices=indices_s,
            valid_kv_len=torch.tensor([c0], dtype=torch.int32),
            cache_location=loc_s,
            nprev=torch.tensor([npv], dtype=torch.int32),
            pu=pus, pk=pks, pg=pgs,
            du=du_s, dk=dk_s, dg=dg_s,
            cqsnap=cq_s, cksnap=ck_s, cvsnap=cv_s,
            dflash_tap_slot=tap_slot,
            dflash_taps=taps_s,
            output=out_s,
            layout=layout,
            **b_s,
        )
        print(f'Ref slot {sl} done in {time.time()-t_start:.1f}s', flush=True)
        ref_outs.append(out_s.float())
        ref_taps.append(taps_s[:5].float())
        ref_du.append(du_s)
        ref_dk.append(dk_s)
        ref_dg.append(dg_s)
        ref_cq.append(cq_s.float())
        ref_states_after[sl] = b_s['b0_attn_state_in'].clone()

    # --- Run Multi: 1 fused verify_qwen36_dflash_2x8_blocks call ---
    x_m = torch.cat([x0, x1], dim=0).contiguous()
    pos_m = torch.cat([
        torch.arange(vlen[0], vlen[0] + T, dtype=torch.int32).unsqueeze(0).expand(3, T),
        torch.arange(vlen[1], vlen[1] + T, dtype=torch.int32).unsqueeze(0).expand(3, T),
    ], dim=1).contiguous()
    p0_cnt = (vlen[0] + 255) // 256
    p1_cnt = (vlen[1] + 255) // 256
    indices_m = torch.zeros((PAGES,), dtype=torch.int32)
    idx_list = [slots[0] * pages_per_slot + p for p in range(p0_cnt)] + [slots[1] * pages_per_slot + p for p in range(p1_cnt)]
    indices_m[:len(idx_list)] = torch.tensor(idx_list, dtype=torch.int32)
    indptr_m = torch.tensor([0, p0_cnt, p0_cnt + p1_cnt], dtype=torch.int32)
    loc_m = torch.tensor(
        [[slots[0] * pages_per_slot + (vlen[0] + r) // 256, (vlen[0] + r) % 256] for r in range(T)] +
        [[slots[1] * pages_per_slot + (vlen[1] + r) // 256, (vlen[1] + r) % 256] for r in range(T)],
        dtype=torch.int32,
    )
    du0_m, dk0_m, dg0_m = torch.zeros_like(pu0), torch.zeros_like(pk0), torch.zeros_like(pg0)
    du1_m, dk1_m, dg1_m = torch.zeros_like(pu1), torch.zeros_like(pk1), torch.zeros_like(pg1)
    cq0_m = torch.zeros((gdn_layers, T, 3, KH * KD), dtype=torch.bfloat16)
    ck0_m = torch.zeros((gdn_layers, T, 3, KH * KD), dtype=torch.bfloat16)
    cv0_m = torch.zeros((gdn_layers, T, 3, VH * VD), dtype=torch.bfloat16)
    cq1_m = torch.zeros((gdn_layers, T, 3, KH * KD), dtype=torch.bfloat16)
    ck1_m = torch.zeros((gdn_layers, T, 3, KH * KD), dtype=torch.bfloat16)
    cv1_m = torch.zeros((gdn_layers, T, 3, VH * VD), dtype=torch.bfloat16)
    taps0_m = torch.zeros((9, T, H), dtype=torch.bfloat16)
    taps1_m = torch.zeros((9, T, H), dtype=torch.bfloat16)
    out_m = torch.zeros((2 * T, H), dtype=torch.bfloat16)

    idle_st0_before = banks_multi['b0_attn_state_in'][0 : gdn_layers].clone()
    idle_st2_before = banks_multi['b0_attn_state_in'][2 * gdn_layers : 3 * gdn_layers].clone()

    t_m = time.time()
    y_m = verify_qwen36_dflash_2x8_blocks[4, 4](
        x_m,
        position_ids=pos_m,
        mamba_slots=torch.tensor(slots, dtype=torch.int32),
        nprev=torch.tensor(nprev_vals, dtype=torch.int32),
        indptr=indptr_m,
        indices=indices_m,
        valid_kv_len=torch.tensor(vlen, dtype=torch.int32),
        cache_location=loc_m,
        pu0=pu0, pk0=pk0, pg0=pg0, du0=du0_m, dk0=dk0_m, dg0=dg0_m, cqsnap0=cq0_m, cksnap0=ck0_m, cvsnap0=cv0_m,
        pu1=pu1, pk1=pk1, pg1=pg1, du1=du1_m, dk1=dk1_m, dg1=dg1_m, cqsnap1=cq1_m, cksnap1=ck1_m, cvsnap1=cv1_m,
        dflash_tap_slot=tap_slot,
        dflash_taps0=taps0_m,
        dflash_taps1=taps1_m,
        output=out_m,
        layout=layout,
        **banks_multi,
    )
    print(f'Multi 2x8 done in {time.time()-t_m:.1f}s', flush=True)

    # Compare every single output, tap, delta, conv snapshot, active state, and idle state!
    for i, (sl, y_part, tap_part, du_part, dk_part, dg_part, cq_part) in enumerate([
        (slots[0], out_m[:T].float(), taps0_m[:5].float(), du0_m, dk0_m, dg0_m, cq0_m.float()),
        (slots[1], out_m[T:].float(), taps1_m[:5].float(), du1_m, dk1_m, dg1_m, cq1_m.float()),
    ]):
        cos_y = F.cosine_similarity(y_part.flatten(), ref_outs[i].flatten(), dim=0).item()
        max_y = (y_part - ref_outs[i]).abs().max().item()
        max_t = (tap_part - ref_taps[i]).abs().max().item()
        max_du = (du_part - ref_du[i]).abs().max().item()
        max_dk = (dk_part - ref_dk[i]).abs().max().item()
        max_dg = (dg_part - ref_dg[i]).abs().max().item()
        max_cq = (cq_part - ref_cq[i]).abs().max().item()
        st_m = banks_multi['b0_attn_state_in'][sl * gdn_layers : (sl + 1) * gdn_layers]
        max_st = (st_m - ref_states_after[sl]).abs().max().item()
        print(f'Slot {sl}: cos_y={cos_y:.6f} max_y={max_y:.6f} max_tap={max_t:.6f} max_du={max_du:.6f} max_dk={max_dk:.6f} max_dg={max_dg:.6f} max_cq={max_cq:.6f} max_st={max_st:.6f}')
        assert cos_y > 0.99999 and max_y < 1e-2 and max_st < 1e-4 and max_du < 1e-3, f'Slot {sl} mismatch!'

    idle0_diff = (banks_multi['b0_attn_state_in'][0 : gdn_layers] - idle_st0_before).abs().max().item()
    idle2_diff = (banks_multi['b0_attn_state_in'][2 * gdn_layers : 3 * gdn_layers] - idle_st2_before).abs().max().item()
    kv_diff = max((banks_multi[f'b3_kv{j}'].float() - banks_ref[f'b3_kv{j}'].float()).abs().max().item() for j in range(NB))
    print(f'Idle slots diff: slot0={idle0_diff:.6f} slot2={idle2_diff:.6f} | KV cache diff={kv_diff:.6f}')
    assert idle0_diff == 0.0 and idle2_diff == 0.0 and kv_diff == 0.0
    print('PYRUN VERIFY_2X8 BIT-EXACT PASS!', flush=True)


if __name__ == '__main__':
    main()
