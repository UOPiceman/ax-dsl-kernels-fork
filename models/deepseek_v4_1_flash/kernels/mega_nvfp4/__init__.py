"""Native NVFP4-G16 (E4M3, scale2=1/64) Mega-Kernels for DeepSeek-V4.1-Flash C4.

All kernels are isolated under ``models/deepseek_v4_1_flash/kernels/mega_nvfp4/`` with:
- Automatic Native NVFP4 ``weight_scale2 = 1/64`` dispatch for ``FP8_E4M3`` scales.
- Native BF16 ``hc`` (``hc_scale=None``) and auto-cast FP32 -> BF16 attention ``sink``.
- Native TENG ``ax.dsl.nonzero`` MoE routing compaction (requires ``axnn`` with full-row nonzero WDMA headroom fix).
- Capacity-independent ``U32[2]`` KV tensor descriptors across all 6 Verify & 7 Prefill archetypes.
"""

from .common_nvfp4 import (
    NVFP4_GLOBAL_SCALE2,
    NVFP4_GROUP_SIZE,
    finish_residual,
    install_deterministic_nmc_guard,
    install_selective_nmc_guard,
    linear,
    scale2_of,
    scale_group_of,
)
from .mega_kernels_nvfp4 import (
    csa_full_attn_mega_prefill,
    csa_full_moe_fused_verify,
    csa_publish_attn_mega_prefill,
    csa_publish_moe_mega_verify,
    csa_reindex_attn_mega_prefill,
    csa_reindex_moe_mega_verify,
    csa_reuse_attn_mega_prefill,
    csa_reuse_moe_mega_verify,
    moe_mega_prefill,
    swa_attn_mega_prefill,
    swa_moe_mega_verify,
)
from .moe_nvfp4 import ffn_prepare_verify, moe_experts_prefill, moe_experts_verify

__all__ = [
    "NVFP4_GLOBAL_SCALE2",
    "NVFP4_GROUP_SIZE",
    "csa_full_attn_mega_prefill",
    "csa_full_moe_fused_verify",
    "csa_publish_attn_mega_prefill",
    "csa_publish_moe_mega_verify",
    "csa_reindex_attn_mega_prefill",
    "csa_reindex_moe_mega_verify",
    "csa_reuse_attn_mega_prefill",
    "csa_reuse_moe_mega_verify",
    "ffn_prepare_verify",
    "finish_residual",
    "install_deterministic_nmc_guard",
    "install_selective_nmc_guard",
    "linear",
    "moe_experts_prefill",
    "moe_experts_verify",
    "moe_mega_prefill",
    "scale2_of",
    "scale_group_of",
    "swa_attn_mega_prefill",
    "swa_moe_mega_verify",
]
