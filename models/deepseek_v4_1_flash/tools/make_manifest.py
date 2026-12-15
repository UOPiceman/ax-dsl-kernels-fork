#!/usr/bin/env python3
"""Generate ggml-axera manifest.json for DeepSeek-V4.1-Flash (world=1 single-chip or world=4 TP4+EP4).

Produces format-1 manifest compatible with llama.cpp ggml-axera/core/manifest.cpp without requiring
pre-compiled .axmodel binaries at design/validation stage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_CONFIG = Path("/mnt/AI-data/deepseek-ai/DeepSeek-V4.1-Flash/config.json")


def build_manifest(
    config_path: Path = DEFAULT_CONFIG,
    *,
    world: int = 4,
    comm: str = "neulink_in_graph",
    context: int = 65536,
    enable_dspark: bool = True,
    enable_ced: bool = True,
) -> dict:
    cfg = json.loads(config_path.read_text())
    tc = cfg["text_config"]
    D = tc["hidden_size"]            # 5120
    L = tc["num_hidden_layers"]      # 40
    S = tc["hc_mult"]                # 4
    E = tc["n_routed_experts"]       # 384
    V = tc["vocab_size"]             # 129280
    assert E % world == 0 and V % world == 0

    local_experts = E // world
    dspark_local_experts = tc["dspark_n_routed_experts"] // world

    def io(name: str, shape: list[int], dtype_name: str, elem_bytes: int) -> dict:
        n = 1
        for x in shape:
            n *= x
        dtype_id = {"bf16": 9, "fp32": 10, "fp8": 11, "u8": 8, "i32": 4}[dtype_name]
        return {"name": name, "dtype": dtype_id, "dtype_name": dtype_name, "shape": shape, "bytes": n * elem_bytes}

    # Verify T=4 (DSpark) and Prefill T=2048 kernel roles matching deepseek_v4_1_flash_c4
    t_ver = 4
    t_pre = 2048
    local_ver = max(1, t_ver // world)
    local_pre = t_pre // world

    kernels = {}
    for mode in ("swa", "full", "reuse_r2", "publish", "reindex", "reuse_r1"):
        kernels[f"attn_{mode}_pre"] = {
            "file": f"dsv41_attn_{mode}_pre_w{world}.axmodel",
            "in": [
                io("residual", [t_pre, S, D], "bf16", 2),
                io("incoming_pre", [t_pre, S], "fp32", 4),
                io("positions", [t_pre], "i32", 4),
            ],
            "out": [
                io("partial", [local_pre, D], "bf16", 2),
                io("next_pre", [t_pre, S], "fp32", 4),
                io("post", [t_pre, S], "fp32", 4),
                io("comb", [t_pre, S, S], "fp32", 4),
            ],
        }
        kernels[f"attn_{mode}_ver4"] = {
            "file": f"dsv41_attn_{mode}_ver4_w{world}.axmodel",
            "in": [
                io("residual", [t_ver, S, D], "bf16", 2),
                io("incoming_pre", [t_ver, S], "fp32", 4),
                io("positions", [t_ver], "i32", 4),
            ],
            "out": [
                io("partial", [local_ver, D], "bf16", 2),
                io("next_pre", [t_ver, S], "fp32", 4),
                io("post", [t_ver, S], "fp32", 4),
                io("comb", [t_ver, S, S], "fp32", 4),
            ],
        }

    kernels["moe_pre"] = {
        "file": f"dsv41_moe_pre_w{world}.axmodel",
        "in": [
            io("residual", [t_pre, S, D], "bf16", 2),
            io("prev_branch", [world, 8, t_pre // (world * 8), D], "bf16", 2),
            io("incoming_pre", [t_pre, S], "fp32", 4),
        ],
        "out": [
            io("partial", [t_pre, D], "bf16", 2),
            io("next_pre", [t_pre, S], "fp32", 4),
            io("post", [t_pre, S], "fp32", 4),
            io("comb", [t_pre, S, S], "fp32", 4),
        ],
    }
    kernels["moe_ver4"] = {
        "file": f"dsv41_moe_ver4_w{world}.axmodel",
        "in": [
            io("residual", [t_ver, S, D], "bf16", 2),
            io("prev_branch", [t_ver, D], "bf16", 2),
            io("incoming_pre", [t_ver, S], "fp32", 4),
        ],
        "out": [
            io("partial", [t_ver, D], "bf16", 2),
            io("next_pre", [t_ver, S], "fp32", 4),
            io("post", [t_ver, S], "fp32", 4),
            io("comb", [t_ver, S, S], "fp32", 4),
        ],
    }
    for batch_t in (8, 16, 20, 24, 32, 40):
        kernels[f"moe_batch{batch_t}"] = {
            "file": f"dsv41_moe_batch{batch_t}_w{world}.axmodel",
            "in": [
                io("residual", [batch_t, S, D], "bf16", 2),
                io("prev_branch", [batch_t, D], "bf16", 2),
                io("incoming_pre", [batch_t, S], "fp32", 4),
                io("valid", [batch_t], "u8", 1),
            ],
            "out": [
                io("partial", [batch_t, D], "bf16", 2),
                io("next_pre", [batch_t, S], "fp32", 4),
                io("post", [batch_t, S], "fp32", 4),
                io("comb", [batch_t, S, S], "fp32", 4),
            ],
        }
    kernels["finish_res"] = {
        "file": f"dsv41_finish_res_w{world}.axmodel",
        "in": [io("branch", [t_ver, D], "bf16", 2), io("residual", [t_ver, S, D], "bf16", 2)],
        "out": [io("result", [t_ver, S, D], "bf16", 2)],
    }
    kernels["lm_head"] = {
        "file": f"dsv41_lm_head_w{world}.axmodel",
        "in": [io("hidden", [t_ver, D], "bf16", 2)],
        "out": [io("logits", [t_ver, V // world], "fp32", 4)],
    }

    if enable_ced:
        kernels["ced_kv_proj"] = {
            "file": f"dsv41_ced_kv_proj_w{world}.axmodel",
            "in": [io("enc_hidden", [t_pre, D], "bf16", 2)],
            "out": [io("kv_l20", [t_pre, 256], "u8", 1), io("idx_l20", [t_pre, 64], "u8", 1)],
        }

    if enable_dspark:
        B = tc["dspark_block_size"]  # 5
        kernels["dspark.seed"] = {
            "file": f"dsv41_dspark_seed_w{world}.axmodel",
            "in": [io("target_taps", [B, 3 * D], "bf16", 2)],
            "out": [io("seed_out", [B, D], "bf16", 2)],
        }
        kernels["dspark.draft"] = {
            "file": f"dsv41_dspark_draft_w{world}.axmodel",
            "in": [io("noise_emb", [B, D], "bf16", 2), io("seed_in", [B, D], "bf16", 2)],
            "out": [
                io("base_logits", [B, V // world], "fp32", 4),
                io("markov_logits", [B, V // world], "fp32", 4),
                io("confidence", [B - 1], "fp32", 4),
                io("draft_ids", [B], "i32", 4),
            ],
        }

    return {
        "format": 1,
        "model": "deepseek_v4_1_flash",
        "context": context,
        "cores": 4,
        "phases": 1,
        "multichip": {
            "world": world,
            "tp": world,
            "ep": world,
            "dp_attn": world,
            "max_concurrency": 8,
            "dp4_slots_per_chip": 2 if world == 4 else 8,
            "reduce_scatter": world > 1,
            "comm": "none" if world == 1 else comm,
            "rank_dirs": [] if world == 1 else [f"rank_{r}" for r in range(world)],
        },
        "model_config": {
            "hidden_size": D,
            "num_hidden_layers": L,
            "hc_mult": S,
            "hc_sinkhorn_iters": tc["hc_sinkhorn_iters"],
            "hc_eps": tc["hc_eps"],
            "rms_norm_eps": tc["rms_norm_eps"],
            "num_attention_heads": tc["num_attention_heads"],
            "head_dim": tc["head_dim"],
            "qk_rope_head_dim": tc["qk_rope_head_dim"],
            "q_lora_rank": tc["q_lora_rank"],
            "o_lora_rank": tc["o_lora_rank"],
            "o_groups": tc["o_groups"],
            "sliding_window": tc["sliding_window"],
            "index_n_heads": tc["index_n_heads"],
            "index_head_dim": tc["index_head_dim"],
            "index_topk": tc["index_topk"],
            "kv_source_layer_ids": tc["kv_source_layer_ids"],
            "index_source_layer_ids": tc["index_source_layer_ids"],
            "candidate_source_layer_id": tc["candidate_source_layer_id"],
            "candidate_topk_blocks": tc["candidate_topk_blocks"],
            "candidate_block_size": tc["candidate_block_size"],
            "n_routed_experts": E,
            "local_routed_experts": local_experts,
            "num_experts_per_tok": tc["num_experts_per_tok"],
            "moe_intermediate_size": tc["moe_intermediate_size"],
            "routed_scaling_factor": tc["routed_scaling_factor"],
            "swiglu_limit": tc["swiglu_limit"],
            "engram_layer_ids": tc["engram_layer_ids"],
            "ced_enabled": enable_ced,
            "ced_replay_rows": 2560,
            "dspark_enabled": enable_dspark,
            "dspark_layers": tc["num_nextn_predict_layers"],
            "dspark_block_size": tc["dspark_block_size"],
            "dspark_target_layer_ids": tc["dspark_target_layer_ids"],
            "dspark_local_experts": dspark_local_experts,
            "dspark_topk": tc["dspark_num_experts_per_tok"],
            "dspark_noise_token_id": tc["dspark_noise_token_id"],
            "vocab_size": V,
        },
        "params": {},
        "kernels": kernels,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--world", type=int, default=4, choices=(1, 4))
    ap.add_argument("--comm", type=str, default="neulink_in_graph")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    m = build_manifest(args.config, world=args.world, comm=args.comm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(m, indent=2) + "\n")
    print(f"Wrote {args.out} (world={args.world}, comm={m['multichip']['comm']}, kernels={len(m['kernels'])})")


if __name__ == "__main__":
    main()
