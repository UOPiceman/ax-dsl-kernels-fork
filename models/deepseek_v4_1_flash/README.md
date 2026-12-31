# DeepSeek-V4.1-Flash (4×AX8860 TP4+EP4 + DSpark)

AXDSL kernel adaptation, Native NVFP4 mega-kernels, Superchunk DDR-accumulate MoE Prefill
(`T=4096`, `T=8192`, `T=16384 HYB(256+128)`), and AOT compilation tooling for
**DeepSeek-V4.1-Flash** (40-layer CSA2/SWA/CED/mHC MoE + 3-layer DSpark speculative drafter).

## Kernel Reuse vs Extension Boundary

`npu-codebase/ax-kernels/ax_kernels/` is strictly **read-only (0 modifications)**:

- **Reused unmodified (`ax_kernels.deepseek_v4_1_flash_c4`)**:
  `attention`, `moe`, `exchange`, `layer`, `workload`, `cache`, and `weights`.
- **Isolated extensions in `models/deepseek_v4_1_flash/`**:
  - `kernels/mega_nvfp4/`: Native NVFP4-G16 (`FP8_E4M3`, `scale2=1/64`) Verify (`B=2/4/8/16`, V4/V8)
    and Prefill (`T=1024` Attn, `T=2048` MoE) NeuLink mega-kernels with capacity-independent `U32[2]`
    KV descriptors, native TENG `ax.dsl.nonzero` compaction, and selective parallel FP NMC guard.
  - `kernels/moe_prefill_v2_opt.py`: DDR-accumulate EP4 MoE Prefill (`T=4096`, `T=8192`) storing
    `partial_ddr[T+1, 5120]` in DDR with a trailing discard sink row (`swap_bytes=0`).
  - `kernels/moe_prefill_v2_t16384.py`: `T=16384 HYB(256+128)` weight-reusing two-loop EP4 MoE
    Prefill (256-lane main loop + 128-lane tail loop, 2D `flat` expand, and 1-BODY
    `ring_reduce_scatter_chunked` bounded to `<= 16 MiB` `DMA_LINE_BYTES`).
  - `kernels/indexer_coop.py` & `kernels/attention_prefill_v2_opt.py`: 4-core cooperative OCM
    publish and reindex indexers for 40-layer SP4 prefill.
  - `tools/compile_master_mega_aot.py` (+ `tools/mega_aot_specs.py`): Master AOT compiler with
    dual-sentinel `SET_IMM`/`SIG_IMM` patch-table extraction and flat `manifest.json` emission.

## AOT Compilation & Static Verification

Compile full or targeted Native NVFP4 mega-kernel catalogs (`v4_116`, `v8_b16_140`, `all_256`,
`moe_v2_t4096`, `moe_v2_t8192`, `moe_v2_t16384`, `moe_v2_all`, `all_268`):

```bash
# Full release catalog (268 templates: V4/V8 Verify + T=1024 Attn + T=2048/4096/8192/16384 MoE)
PYTHONPATH=../npu-codebase/axnn:../npu-codebase/ax-kernels:. \
  python3 models/deepseek_v4_1_flash/tools/compile_master_mega_aot.py \
  --mode all --catalog all_268 --out-dir ./output/mega_aot

# Superchunk MoE v2 kernels only (T=4096, T=8192, T=16384 HYB 256+128)
PYTHONPATH=../npu-codebase/axnn:../npu-codebase/ax-kernels:. \
  python3 models/deepseek_v4_1_flash/tools/compile_master_mega_aot.py \
  --mode all --catalog moe_v2_all --out-dir ./output/moe_v2_aot

# Syntax verification across all model Python modules
python3 -m py_compile $(find models/deepseek_v4_1_flash -name '*.py')
```
