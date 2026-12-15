# Qwen3.6-35B-A3B NVFP4 Multi-Concurrency + DFlash2 Kernels

AX8860 (4-core NPU) AXDSL kernels for Qwen3.6-35B-A3B (NVFP4, 256K FP8 Split-KV)
with multi-concurrency batch decode, ragged mixed-step prefill, and fused DFlash2
speculative decoding. Used by `llama.cpp` adapters `qwen35_moe_sgl` and `dflash`.

- **Model**: 40 layers (30 GDN + 10 GQA), hidden 2048, 256 experts top-8 + 1 shared expert,
  context up to 262,144 tokens (1024 KV pages x 256 cells, FP8 E4M3 Split-KV), up to 16 slots.
- **Weight sharing**: All custom multi-batch, verify, and mixed-step kernels share the exact
  184 NVFP4 runtime weight banks zero-copy with `sgl35_decode` and `prefill.*`.
- **Isolation**: Built purely under `models/qwen36_35b_a3b/` without modifying `ax-kernels`.

## Directory Layout

- `kernels/`: AXDSL kernel definitions (`mixed_batch_llama.py`, `mixed_step_llama.py`,
  `verify_dflash*.py`, `dflash_draft*.py`, `moe_v2_hw_safe.py`, `flash_attn_fp8.py`,
  `gdn_verify.py`, `lm_head_online.py`, `lm_head_verify.py`, `mlp_dflash2.py`).
- `scripts/`: Build scripts (`build_*.py`) and PYRUN/CRUN verification scripts (`check_*.py`).
- `build.sh`: Top-level build entrypoint for all custom multi-concurrency + DFlash2 kernels.
- `manifest.json` & `kernels.md5`: Delivered 30-kernel manifest and checksums (`.axmodel`
  binaries are not committed to this repository).

## Custom Kernel Roles

| role | kernel file | builder |
|---|---|---|
| `decode.batch` | `qwen36_batch_decode_b8_s16_256k_fp8kv.axmodel` | `scripts/build_mixed_decode.py` |
| `decode.verify.batch` | `qwen36_verify_dflash_2x8_s16_256k_fp8kv.axmodel` | `scripts/build_verify_dflash_multi.py --slots 2` |
| `decode.verify.batch4` | `qwen36_verify_dflash_4x8_1blk_fp32_s16_256k_fp8kv.axmodel` | `scripts/build_verify_1blk.py --mode 4x8_fp32` |
| `mixed.step.t128` | `qwen36_mixed_step_t128_1blk_s16_256k_fp8kv.axmodel` | `scripts/build_mixed_step.py --rows 128` |
| `mixed.step` | `qwen36_mixed_step_t256_1blk_s16_256k_fp8kv.axmodel` | `scripts/build_mixed_step.py --rows 256` |
| `dflash.draft` | `qwen36_dflash2_draft_b8_p512_v248320.axmodel` | `scripts/build_dflash_draft_multi.py --slots 1` |
| `dflash.draft4` | `qwen36_dflash2_draft_4x8_p512_v248320.axmodel` | `scripts/build_dflash_draft_multi.py --slots 4` |

See `kernels.md5` for the full 30-kernel bundle including base `sgl35_*`, `lm_head*`, and
`dflash.{fc,fc_prefill,ctx_prefill}` kernels.

## Build & Verify

Activate your `axnn` / `npu-codebase` build environment (`npu_dev` and `PYTHONPATH` including
`ax-kernels` and `axnn`), then run:

```sh
./build.sh              # builds all custom kernels into ./out
```

PYRUN / CRUN verification examples:

```sh
python3 scripts/check_mixed_pyrun.py
python3 scripts/check_verify_multi_pyrun.py
python3 scripts/check_dflash_draft_multi_pyrun.py
python3 scripts/check_mixed_step_crun.py
python3 scripts/check_verify_1blk_crun.py
python3 scripts/check_moe_valid_tokens_crun.py
```
