# Babelfish-30B-A3B (`babelfish_30b_a3b`, AX8860, 4 cores)

AX8860 4-core DSL kernels for Timekettle Babelfish-30B-A3B (`Qwen3OmniMoeForConditionalGeneration`,
audio + text only, no vision tower). Every weight is a runtime input; compilation uses random
placeholder weights of the real shapes from `Babelfish-30B-A3B/config.json`.

## Model Geometry

- **Text tower (`moe_gqa`, manifest model `babelfish`)**:
  - 48 MoE layers (8 groups x 6 layers, no dense layer, no shared expert), `hidden_size=2048`
  - 32 Q heads / 4 KV heads, `head_dim=128`, QK-Norm, `rms_norm_eps=1e-6`
  - 128 experts, top-8, `moe_intermediate_size=768`, `norm_topk_prob=True`
  - Interleaved M-RoPE (`[24, 20, 20]`, `rope_theta=1000000`), `vocab_size=152064`
  - Per-layer paged BF16 KV pools (`g<i>_kv<j>`), sized at runtime from `-c`
- **Audio tower (`qwen3_asr`, role `audio.enc`)**:
  - 128 mel bins, 3x Conv2D (`downsample_hidden_size=480`), `conv_out` (no bias), `n_window=50`
  - 32 encoder layers, `d_model=1280`, 20 heads (`head_dim=64`), `ffn_dim=5120`, `output_dim=2048`
  - Fused 4-core kernel covering up to `n=8` chunks (800 mel frames -> 128 padded / 104 valid tokens)

## Roles & Artifacts

| Role | File | Adapter in `llama.cpp` |
|---|---|---|
| `prefill` | `babelfish_prefill4096.axmodel` | `ggml/src/ggml-axera/models/moe_gqa/moe_gqa.cpp` |
| `decode` | `babelfish_decode1.axmodel` | `ggml/src/ggml-axera/models/moe_gqa/moe_gqa.cpp` |
| `audio.enc` | `babelfish_audio_enc.axmodel` | `ggml/src/ggml-axera/models/qwen3_asr/qwen3_asr.cpp` |

## Build (Random Weights, No Real Checkpoint Required)

```bash
# Activate npu-codebase DSL environment
NPU_CODEBASE=<path-to-npu-codebase>
source "$NPU_CODEBASE/.venv/bin/activate"
source "$NPU_CODEBASE/script/npu_dev"
export PYTHONPATH="$NPU_CODEBASE/ax-kernels:$NPU_CODEBASE/sgl-kernel-axera/python:${PYTHONPATH:-}"

# Run from the ax-dsl-kernels repository root
python models/babelfish_30b_a3b/build_axmodels.py \
  models/babelfish_30b_a3b/output \
  --target all --compile-only

python models/babelfish_30b_a3b/make_manifest.py \
  models/babelfish_30b_a3b/output
```
