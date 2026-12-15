#!/usr/bin/env python3
"""1-Block CRUN verification for verify_qwen36_dflash_4x8_1blk (BF16 du/pu + in-kernel conv restore + valid_tokens) and gdn_apply_t8_bf16."""
import os, sys
from pathlib import Path
os.environ["RUN_MODE"] = "CRUN"

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import axnn.dsl as ax
from kernels.verify_dflash_1blk import verify_qwen36_dflash_4x8_1blk, gdn_apply_t8_bf16
from scripts.build_mixed_decode import build_256k_multislot_metadata

ax.init(chip_num=1)
torch.manual_seed(13)

# 1. CRUN verify gdn_apply_t8_bf16 vs exact PyTorch reference!
L_GDN, T, VH, KD, VD = 3, 8, 32, 128, 128
st_in = torch.randn((L_GDN, 1, VH, KD, VD), dtype=torch.float32) * 0.2
pu = (torch.randn((L_GDN, T, VH, VD)) * 0.1).to(torch.bfloat16)
pk = (torch.randn((L_GDN, T, VH, KD)) * 0.1).to(torch.bfloat16)
pg = -torch.rand((L_GDN, T, VH), dtype=torch.float32) * 0.05
st_out = torch.zeros_like(st_in)
nprev_app = torch.tensor([5], dtype=torch.int32)
gdn_apply_t8_bf16[4, 4](st_in, pu, pk, pg, nprev_app, st_out)

ref = st_in.clone()
for l in range(L_GDN):
    for p in range(5):
        ref[l, 0] = ref[l, 0] * torch.exp(pg[l, p]).view(VH, 1, 1) + pk[l, p].float().unsqueeze(-1) * pu[l, p].float().unsqueeze(-2)
diff_app = (st_out - ref).abs().max().item()
print(f"CRUN gdn_apply_t8_bf16 (nprev=5): max_diff={diff_app:.6f}", flush=True)
assert diff_app < 1e-4, f"gdn_apply_t8_bf16 FAILED: {diff_app}"

# 2. CRUN verify verify_qwen36_dflash_4x8_1blk (NB=1, MAX_SLOTS=4, PAGES=8) for step1 (nprev=0) + step2 (nprev=[3,5,1,0])!
NB, MAX_SLOTS, PAGES, S, H = 1, 4, 8, 4, 2048
ROWS = S * T
layout, banks = build_256k_multislot_metadata(nb=NB, max_slots=MAX_SLOTS, pages=PAGES)
# Fill weights with realistic bounded random values (avoid uninitialized NaN/Inf!)
for k, v in list(banks.items()):
    if v.dtype == torch.float4_e2m1fn_x2:
        banks[k] = torch.randint(0, 256, v.shape, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    elif v.dtype == torch.float8_e4m3fn:
        if k.startswith("b3_kv"):
            banks[k] = ((torch.rand(v.shape) - 0.5) * 0.2).to(torch.float8_e4m3fn)
        else:
            banks[k] = (torch.rand(v.shape) * 0.3 + 0.1).to(torch.float8_e4m3fn)
    elif "scale2" in k:
        banks[k] = torch.full(v.shape, 0.05, dtype=v.dtype)
    elif "norm" in k:
        banks[k] = torch.ones(v.shape, dtype=v.dtype)
    elif "a_log" in k:
        banks[k] = torch.full(v.shape, -3.0, dtype=v.dtype)
    elif "dt_bias" in k:
        banks[k] = torch.zeros(v.shape, dtype=v.dtype)
    elif "state_in" in k or "conv_state_in" in k:
        banks[k] = torch.zeros(v.shape, dtype=v.dtype)
    elif "cos_sin" in k:
        banks[k] = torch.randn(v.shape, dtype=v.dtype) * 0.5
    elif "zeropoint" in k:
        banks[k] = torch.zeros(v.shape, dtype=v.dtype)
    else:
        banks[k] = (torch.randn(v.shape) * 0.1).to(v.dtype)

paged_kv = banks.pop("b3_kv0")
# Keep track of idle slot 3 initial state
banks["b0_attn_state_in"][3 * 3 : 4 * 3] = 0.12345
banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3] = 0.25
st3_orig = banks["b0_attn_state_in"][3 * 3 : 4 * 3].clone()
cq3_orig = banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3].clone()

slot_kw = {}
for s in range(S):
    slot_kw[f"pu{s}"] = torch.zeros((3 * NB, T, VH, VD), dtype=torch.bfloat16)
    slot_kw[f"pk{s}"] = torch.zeros((3 * NB, T, VH, KD), dtype=torch.bfloat16)
    slot_kw[f"pg{s}"] = torch.zeros((3 * NB, T, VH), dtype=torch.float32)
    slot_kw[f"du{s}"] = torch.zeros((3 * NB, T, VH, VD), dtype=torch.bfloat16)
    slot_kw[f"dk{s}"] = torch.zeros((3 * NB, T, VH, KD), dtype=torch.bfloat16)
    slot_kw[f"dg{s}"] = torch.zeros((3 * NB, T, VH), dtype=torch.float32)
    slot_kw[f"cqsnap{s}"] = torch.zeros((3 * NB, T, 3, 2048), dtype=torch.bfloat16)
    slot_kw[f"cksnap{s}"] = torch.zeros((3 * NB, T, 3, 2048), dtype=torch.bfloat16)
    slot_kw[f"cvsnap{s}"] = torch.zeros((3 * NB, T, 3, 4096), dtype=torch.bfloat16)
    slot_kw[f"dflash_taps{s}"] = torch.zeros((9, T, H), dtype=torch.bfloat16)

x1 = (torch.randn((ROWS, H)) * 0.3).to(torch.bfloat16)
x1[24:] = 0
out1 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
pos1 = torch.arange(ROWS, dtype=torch.int32).unsqueeze(0).expand(3, ROWS).contiguous()
cloc = torch.zeros((ROWS, 2), dtype=torch.int32)
for s in range(S):
    for r in range(T):
        cloc[s * T + r, 0] = s if s < 3 else (PAGES - 1)
        cloc[s * T + r, 1] = (10 + r) if s < 3 else 0

verify_qwen36_dflash_4x8_1blk[4, 4](
    x1, block_index=torch.tensor([0], dtype=torch.int32), paged_kv_cache=paged_kv,
    position_ids=pos1, mamba_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    nprev=torch.tensor([0, 0, 0, 0], dtype=torch.int32), valid_tokens=torch.tensor([24], dtype=torch.int32),
    indptr=torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32), indices=torch.tensor([0, 1, 2, 0, 0, 0, 0, 0], dtype=torch.int32),
    valid_kv_len=torch.tensor([10, 10, 10, 0], dtype=torch.int32), cache_location=cloc,
    dflash_tap_slot=torch.tensor([0, 8, 8, 1], dtype=torch.int32),
    output=out1, layout=layout, **slot_kw, **banks,
)
assert not torch.isnan(out1).any() and not torch.isinf(out1).any(), "Step 1 NaN/Inf!"
assert (banks["b0_attn_state_in"][3 * 3 : 4 * 3] - st3_orig).abs().max().item() == 0.0, "Slot 3 state clobbered on step 1!"
assert (banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3] - cq3_orig).abs().max().item() == 0.0, "Slot 3 conv clobbered on step 1!"
print("STEP 1 (nprev=[0,0,0,0], valid_tokens=24) PASS! out1_max=", out1[:24].float().abs().max().item(), flush=True)

# Step 2: swap du->pu and run with nprev=[3, 5, 1, 0] (in-kernel conv restore from Step 1 snaps!)
for s in range(S):
    slot_kw[f"pu{s}"], slot_kw[f"du{s}"] = slot_kw[f"du{s}"], torch.zeros_like(slot_kw[f"du{s}"])
    slot_kw[f"pk{s}"], slot_kw[f"dk{s}"] = slot_kw[f"dk{s}"], torch.zeros_like(slot_kw[f"dk{s}"])
    slot_kw[f"pg{s}"], slot_kw[f"dg{s}"] = slot_kw[f"dg{s}"], torch.zeros_like(slot_kw[f"dg{s}"])
snap0_row2 = slot_kw["cqsnap0"][:, 2].clone()  # expected restored conv for slot 0 (nprev=3 -> row 2)

out2 = torch.zeros((ROWS, H), dtype=torch.bfloat16)
verify_qwen36_dflash_4x8_1blk[4, 4](
    x1, block_index=torch.tensor([0], dtype=torch.int32), paged_kv_cache=paged_kv,
    position_ids=pos1, mamba_slots=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    nprev=torch.tensor([3, 5, 1, 0], dtype=torch.int32), valid_tokens=torch.tensor([24], dtype=torch.int32),
    indptr=torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32), indices=torch.tensor([0, 1, 2, 0, 0, 0, 0, 0], dtype=torch.int32),
    valid_kv_len=torch.tensor([13, 15, 11, 0], dtype=torch.int32), cache_location=cloc,
    dflash_tap_slot=torch.tensor([0, 8, 8, 1], dtype=torch.int32),
    output=out2, layout=layout, **slot_kw, **banks,
)
assert not torch.isnan(out2).any() and not torch.isinf(out2).any(), "Step 2 NaN/Inf!"
conv0_diff = (banks["b0_attn_q_conv_state_in"][0:3, 0] - snap0_row2).abs().max().item()
st3_diff = (banks["b0_attn_state_in"][3 * 3 : 4 * 3] - st3_orig).abs().max().item()
cq3_diff = (banks["b0_attn_q_conv_state_in"][3 * 3 : 4 * 3] - cq3_orig).abs().max().item()
print(f"STEP 2 (nprev=[3,5,1,0]) PASS! out2_max={out2[:24].float().abs().max().item():.4f} conv0_restore_diff={conv0_diff:.6f} slot3_st_diff={st3_diff:.6f} slot3_cq_diff={cq3_diff:.6f}", flush=True)
assert conv0_diff == 0.0 and st3_diff == 0.0 and cq3_diff == 0.0
print("ALL_VERIFY_4X8_1BLK_CRUN_PASSED", flush=True)
