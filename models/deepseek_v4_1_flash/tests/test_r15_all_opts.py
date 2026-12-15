"""Round 15 unit tests: S0, S1 Tree-DSpark, S2 Hot-Expert Replication, S3 Expert-Parallel MoE, S4a Coarse Indexer, 4-thread loader."""
from __future__ import annotations

from pathlib import Path
import torch

from ax_kernels.deepseek_v4_1_flash_c4.weights import Checkpoint
from models.deepseek_v4_1_flash.kernels.attention_opt import coarse_to_fine_indexer_reference
from models.deepseek_v4_1_flash.kernels.dspark_c4 import build_binary_draft_tree, verify_draft_tree_exact
from models.deepseek_v4_1_flash.kernels.moe_opt import MOE_VERIFY_LENGTHS_OPT
from models.deepseek_v4_1_flash.kernels.weights_native import (
    build_hot_expert_replication_plan,
    load_rank_weights_parallel,
)

MODEL_DIR = Path("/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash")


def test_r15_s1_tree_dspark_lossless_verification():
    assert 12 in MOE_VERIFY_LENGTHS_OPT
    tree = build_binary_draft_tree(100, [(101, 102), (201, 202), (301, 302), (401, 402)], max_nodes=8)
    assert len(tree.token_ids) == 8
    assert tree.causal_mask.shape == (8, 8)
    assert bool(tree.causal_mask[5, 0]) and bool(tree.causal_mask[5, 2]) and not bool(tree.causal_mask[5, 1])

    target = [0] * 8
    target[0] = 102
    target[2] = 301
    target[5] = 999
    nodes, toks = verify_draft_tree_exact(tree, target)
    assert nodes == [0, 2, 5]
    assert toks == [100, 102, 301, 999]


def test_r15_s2_hot_expert_replication_plan():
    # Zipf-skewed routing across 384 experts where rank 0 has most hot experts
    torch.manual_seed(0)
    counts = torch.ones(384) * 5.0
    counts[:16] = 120.0  # 16 hot experts all sitting on rank 0 -> severe straggler
    plan = build_hot_expert_replication_plan(counts, n_hot=16, world=4)
    assert len(plan["hot_expert_ids"]) == 16
    assert plan["max_load_reduction_pct"] > 50.0
    assert plan["extra_cmm_gib_per_chip"] <= 12.0


def test_r15_s4a_coarse_to_fine_64k_indexer_recall():
    torch.manual_seed(7)
    # Structured clustered pages (realistic semantic locality in LLM KV cache)
    n_pages, page_size, dim = 256, 64, 128
    page_centers = torch.randn(n_pages, 1, dim)
    fine_k = (page_centers + 0.15 * torch.randn(n_pages, page_size, dim)).bfloat16()
    q_base = torch.randn(1, dim)
    q_idx = (q_base + 0.15 * torch.randn(4, dim)).bfloat16()
    _, g_tok, recall = coarse_to_fine_indexer_reference(q_idx, fine_k, page_size=page_size, keep_pages=64, top_k=512)
    assert g_tok.shape == (4, 512)
    assert recall > 0.95, f"Expected >0.95 recall on clustered pages, got {recall:.4f}"


def test_r15_parallel_zero_mmap_loader():
    if not MODEL_DIR.exists():
        return
    ckpt = Checkpoint(MODEL_DIR)
    names = ["norm.weight", "layers.0.ffn_norm.weight", "layers.1.engram.q_weight", "layers.1.engram.k_weight"]
    par = load_rank_weights_parallel(ckpt, names, max_workers=4)
    seq = load_rank_weights_parallel(ckpt, names, max_workers=1)
    for n in names:
        assert torch.equal(par[n], seq[n])
