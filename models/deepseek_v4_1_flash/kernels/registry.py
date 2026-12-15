"""Kernel reuse & extension registry for DeepSeek-V4.1-Flash on 4xAX8860 + llama.cpp.

Rule: npu-codebase/ax-kernels/ax_kernels/ is NEVER modified.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KernelSpec:
    role: str
    source: str       # "reuse:c4" | "reuse:v41" | "ported:ax-dsl-kernels"
    module: str
    symbol: str
    purpose: str


KERNEL_INVENTORY: tuple[KernelSpec, ...] = (
    # --- Reused unmodified from npu-codebase/ax-kernels/ax_kernels/deepseek_v4_1_flash_c4 ---
    KernelSpec("attn_swa",      "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.attention", "attention",
               "Layers 0-1 SWA-128 attention + fused prev MoE post-mHC (SP4 token-sharded)"),
    KernelSpec("attn_full",     "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.attention", "attention",
               "Layers 2,8,14 ratio-2 compress + full Top-512 index + fused post-mHC"),
    KernelSpec("attn_reuse_r2", "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.attention", "attention",
               "Layers 3-7,9-13,15-19 reuse compressed KV & Top-512 + fused post-mHC"),
    KernelSpec("attn_publish",  "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.attention", "attention",
               "Layer 20 ratio-1 KV + Top-512 + publish 2048 candidate blocks (8-pos)"),
    KernelSpec("attn_reindex",  "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.attention", "attention",
               "Layers 24,28,32,36 rescore layer-20 candidate blocks + fresh Top-512"),
    KernelSpec("attn_reuse_r1", "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.attention", "attention",
               "Layers 21-23,25-27,29-31,33-35,37-39 reuse layer-20 KV & latest Top-512"),
    KernelSpec("moe_ep4",       "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.moe",       "moe",
               "Router (sqrtsoftplus) + shared TP4 + 96 local MXFP4 experts (EP4) + fused attn post-mHC"),
    KernelSpec("finish_res",    "reuse:c4",  "ax_kernels.deepseek_v4_1_flash_c4.common",    "finish_residual",
               "Final layer-39 4-stream post-mHC residual fold"),
    # --- Reused unmodified from npu-codebase/ax-kernels/ax_kernels/deepseek_v4_1_flash ---
    KernelSpec("embed",         "reuse:v41", "ax_kernels.deepseek_v4_1_flash.embedding",         "dsv41_embed_prefill_chip",
               "Token embedding + 4-stream mHC broadcast [1,0,0,0]"),
    KernelSpec("engram",        "reuse:v41", "ax_kernels.deepseek_v4_1_flash.engram",            "dsv41_engram_prefill_chip",
               "Layers 1,14 optional Engram retrieval-augmented residual update"),
    KernelSpec("ced_kv_proj",   "reuse:v41", "ax_kernels.deepseek_v4_1_flash.source_projection", "dsv41_decoder_kv_project_prefill_chip",
               "Upstream CED L19->L20 reference (superseded by fixed ced_project_c4)"),
    KernelSpec("lm_head",       "reuse:v41", "ax_kernels.deepseek_v4_1_flash.output",            "dsv41_logits_chip",
               "Final RMSNorm + vocab-sharded FP32 logits projection"),
    KernelSpec("dspark_seed",   "reuse:v41", "ax_kernels.deepseek_v4_1_flash.dspark",            "dsv41_dspark_seed_chip",
               "Fuse layer 37/38/39 attention taps -> DSpark conditioning hidden"),
    KernelSpec("dspark_heads",  "reuse:v41", "ax_kernels.deepseek_v4_1_flash.dspark",            "dsv41_dspark_heads_chip",
               "DSpark base + Markov logits + 5 prefix confidence scores"),
    # --- Ported & optimized in ax-dsl-kernels/models/deepseek_v4_1_flash ---
    KernelSpec("c4_dual_ring_ag", "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.collectives_c4", "dual_ring_all_gather_bf16",
               "Route-K in-graph 4-chip dual-ring NeuLink AllGather (zero-transpose rank-major)"),
    KernelSpec("c4_dual_ring_ar", "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.collectives_c4", "dual_ring_all_reduce_sum_bf16",
               "Route-K in-graph 4-chip dual-ring NeuLink AllReduce (deterministic 0->1->2->3)"),
    KernelSpec("dspark_draft_c4", "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.dspark_c4",      "dspark_draft_step_c4",
               "4-chip DSpark 3-layer EP4 draft + on-chip vocab-sharded argmax & confidence cutoff"),
    KernelSpec("attn_opt_c4",     "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.attention_opt",  "attention_opt",
               "Optimized c4 attention: all-8-layer WqB prefetch + sharded verify/prefill index + DSpark L37-39 tap"),
    KernelSpec("moe_opt_c4",      "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.moe_opt",        "moe_opt",
               "Cached c4 EP4 MoE wrapper (enable_cache=True, rows in {4,8} with valid mask)"),
    KernelSpec("ced_proj_c4",     "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.ced_project_c4", "dsv41_ced_kv_project_c4",
               "Fixed c4-native CED L19->L20 KV/Index projection (fixes upstream SHARED_OCM load bug)"),
    KernelSpec("c4_dual_ring_rs", "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.collectives_c4", "dual_ring_reduce_scatter_sum_bf16",
               "Route-K 4-chip Latin-square NeuLink ReduceScatter (4x less post-MoE C2C bytes for DP4)"),
    KernelSpec("engram_opt_c4",   "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.engram_c4_opt",  "dsv41_engram_c4_oc4_opt",
               "OC-4 core-sharded Engram WKV projection + signed-sqrt gate (3.96x speedup, 1x DDR read)"),
    KernelSpec("weights_native",  "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.weights_native", "bind_attn_native",
               "Native checkpoint-precision binder: MXFP8 dense + BF16/FP32 router/vec/sink + zero-mmap NVFP4->MXFP4"),
    KernelSpec("lm_head_opt_c4",  "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.lm_head_opt",      "dsv41_final_mhc_lm_head_c4",
               "Fused final mHC collapse + RMSNorm + TP4 BF16/MXFP8 LM-Head with optional on-chip Top-1 (72.4% MBU)"),
    KernelSpec("engram_fused_c4",       "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.engram_c4_opt",  "dsv41_engram_tp4_fused_neulink",
               "Route-K 1-launch fused 4-chip TP4+OC-4 Engram with in-graph NeuLink FP32 stats AllReduce"),
    KernelSpec("coarse_indexer_64k_c4", "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.attention_opt",  "dsv41_coarse_to_fine_indexer_64k_c4",
               "S4a: 4-core two-stage coarse-to-fine 64K indexer (1024 pages -> 256 pages -> Top-512)"),
    KernelSpec("dspark_fused_step_c4",  "ported:ax-dsl-kernels", "models.deepseek_v4_1_flash.kernels.dspark_c4",      "dsv41_dspark_fused_step_c4",
               "S1: 1-launch fused DSpark seed + RMSNorm + TP4 draft head + on-chip Top-2 for Tree-DSpark"),
)


def summary_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for spec in KERNEL_INVENTORY:
        counts[spec.source] = counts.get(spec.source, 0) + 1
    return counts
