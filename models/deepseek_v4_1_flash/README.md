# DeepSeek-V4.1-Flash (4×AX8860 TP4+EP4 + DSpark)

AXDSL kernel adaptation, multi-chip collective extensions, and `llama.cpp` manifest tooling for
**DeepSeek-V4.1-Flash** (40-layer CSA2/SWA/CED/mHC MoE + 3-layer DSpark speculative drafter).

## Kernel Reuse vs Extension Boundary

`npu-codebase/ax-kernels/ax_kernels/` is strictly **read-only (0 modifications)**:

- **Reused unmodified (`ax_kernels.deepseek_v4_1_flash_c4`)**:
  `attention` (6 CSA2/SWA modes + fused post-mHC + transactional verify), `moe` (router + TP4 shared + 96 local MXFP4 experts + fused post-mHC), `finish_residual`, `workload`, `cache`, `weights`.
- **Reused unmodified (`ax_kernels.deepseek_v4_1_flash`)**:
  `dsv41_embed_prefill_chip`, `dsv41_engram_prefill_chip`, `dsv41_decoder_kv_project_prefill_chip` (CED L19→L20), `dsv41_dspark_seed_chip`, `dsv41_dspark_heads_chip`, `dsv41_logits_chip`.
- **Ported / extended in this directory (`ax-dsl-kernels`)**:
  - `kernels/collectives_c4.py`: Route-K in-graph 4-chip dual-ring NeuLink AllGather & deterministic `0→1→2→3` AllReduce (adapted from `kimi_k3/collectives.py`).
  - `kernels/dspark_c4.py`: 4-chip DSpark draft head with vocab-sharded argmax, confidence early truncation, and transactional SWA/carry partial-accept rollback.
  - `tools/make_manifest.py` & `tools/verify_checkpoint_mapping.py`: Format-1 `manifest.json` generator (`world=1` single-chip and `world=4` TP4+EP4) and real checkpoint verifier.

## Verification (No Full-Model Compilation Required)

```bash
PYTHONPATH=../npu-codebase/ax-kernels:. ../npu-codebase/.venv/bin/python -m pytest -q models/deepseek_v4_1_flash/tests/test_dsv41_correctness.py
../npu-codebase/.venv/bin/python models/deepseek_v4_1_flash/tools/verify_checkpoint_mapping.py --checkpoint /mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash
```
