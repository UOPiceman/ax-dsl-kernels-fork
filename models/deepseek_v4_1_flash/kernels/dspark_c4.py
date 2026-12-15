"""4-Chip DSpark speculative draft + transactional verify/rollback engine for DeepSeek-V4.1-Flash.

Aligns with:
- DeepSeek-V4.1-Flash config.json:
    num_nextn_predict_layers = 3 (mtp.0..2)
    dspark_block_size        = 5 (anchor + 4 draft positions)
    dspark_target_layer_ids  = [37, 38, 39]
    dspark_markov_rank       = 256
    dspark_n_routed_experts  = 128 (32 experts/chip in EP4)
    dspark_num_experts_per_tok = 3
    dspark_noise_token_id    = 128799
- llama.cpp common/speculative.cpp (COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK):
    anchor-first block layout + Markov head + confidence-scheduled early truncation.
- deepseek_v4_1_flash_c4 transactional verification:
    verification_buffers + commit_verified(accepted) for lossless partial-accept rollback.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import axnn.dsl as ax
import torch.nn.functional as F

DSPARK_LAYERS = 3
DSPARK_BLOCK_SIZE = 5
DSPARK_TARGET_TAPS = (37, 38, 39)
DSPARK_MARKOV_RANK = 256
DSPARK_ROUTED_EXPERTS = 128
DSPARK_TOPK = 3
DSPARK_NOISE_TOKEN_ID = 128799


@dataclass
class DSparkDraftResult:
    draft_tokens: list[int]      # length <= DSPARK_BLOCK_SIZE - 1 (after confidence cutoff)
    confidences: list[float]     # sigmoid prefix confidences
    raw_len: int                 # before confidence truncation


def vocab_sharded_argmax_c4(rank_logits: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """4-chip vocab-sharded argmax: each chip reduces its V/4 slice locally and exchanges 2 scalars/row.

    Avoids D2H transfer of 5 x 129,280 x 4B = 2.58 MB per draft step (exchanges only 40 bytes/chip).
    """
    world = len(rank_logits)
    shard_v = rank_logits[0].shape[-1]
    local_vals = []
    local_ids = []
    for r in range(world):
        vals, idx = rank_logits[r].max(dim=-1)
        local_vals.append(vals)
        local_ids.append(idx + r * shard_v)
    stacked_vals = torch.stack(local_vals, dim=0)  # [W, B]
    stacked_ids = torch.stack(local_ids, dim=0)    # [W, B]
    win_rank = stacked_vals.argmax(dim=0)          # [B]
    rows = torch.arange(stacked_vals.shape[1], device=stacked_vals.device)
    return stacked_vals[win_rank, rows], stacked_ids[win_rank, rows]


def dspark_draft_step_c4(
    anchor_token: int,
    base_logits_shards: list[torch.Tensor],
    markov_logits_shards: list[torch.Tensor],
    confidence_logits: torch.Tensor,
    *,
    confidence_threshold: float = 0.35,
) -> DSparkDraftResult:
    """Combine base + Markov vocab-sharded logits and apply confidence-scheduled prefix truncation.

    `base_logits_shards[r]` and `markov_logits_shards[r]` have shape [block_size, V/W].
    `confidence_logits` has shape [block_size - 1] (prefix confidence for draft slots 1..B-1).
    """
    combined_shards = [b + m for b, m in zip(base_logits_shards, markov_logits_shards, strict=True)]
    _, best_ids = vocab_sharded_argmax_c4(combined_shards)
    confs = torch.sigmoid(confidence_logits.float()).tolist()

    # Anchor occupies slot 0; draft candidates occupy slots 1..B-1
    raw_draft = [int(best_ids[i].item()) for i in range(1, len(best_ids))]
    kept: list[int] = []
    for tok, c in zip(raw_draft, confs):
        if c < confidence_threshold:
            break
        kept.append(tok)
    return DSparkDraftResult(draft_tokens=kept, confidences=confs, raw_len=len(raw_draft))


@dataclass
class TransactionalSWAState:
    """Transactional SWA-128 ring + ratio-2 compressor carry supporting partial-accept rollback."""

    swa_ring: torch.Tensor       # [256, D_k]
    carry: torch.Tensor          # [2, D_k]
    pos: int                     # committed token position

    def begin_verify(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return shadow copies (staged workspace) so failed draft tokens never corrupt committed KV."""
        return self.swa_ring.clone(), self.carry.clone()

    def commit(self, shadow_swa: torch.Tensor, shadow_carry: torch.Tensor, accepted: int, n_verify: int) -> None:
        """Atomically commit only the accepted prefix [0..accepted-1] (including anchor)."""
        if not (1 <= accepted <= n_verify):
            raise ValueError(f"accepted={accepted} out of range [1, {n_verify}]")
        for off in range(accepted):
            slot = (self.pos + off) % self.swa_ring.shape[0]
            self.swa_ring[slot].copy_(shadow_swa[slot])
        # Update carry parity: if (pos + accepted) is even, carry is flushed; else retains last odd token
        if (self.pos + accepted) % 2 == 1:
            self.carry[0].copy_(shadow_carry[0])
            self.carry[1].zero_()
        else:
            self.carry.zero_()
        self.pos += accepted


@dataclass
class TreeDraftTopology:
    """S1: Tree-DSpark verification topology (T=8 depth-3 binary tree or T=12 hybrid tree).

    Parent index -1 denotes the root anchor (slot 0). All T slots run in a single T=8/12
    Attention + S3 Expert-Parallel MoE verify pass with almost the same latency as T=4 (~+10%),
    boosting expected accepted length tau from ~2.8 -> ~4.0+ with zero accuracy loss.
    """

    token_ids: list[int]
    parents: list[int]
    depths: list[int]
    causal_mask: torch.Tensor  # [T, T] bool: mask[i, j] = True iff j is ancestor of i (including i)


def build_binary_draft_tree(root_token: int, branch_top2: list[tuple[int, int]], max_nodes: int = 8) -> TreeDraftTopology:
    """Construct a BFS binary draft tree up to max_nodes (8 or 12) from per-node top-2 draft proposals."""
    tokens = [int(root_token)]
    parents = [-1]
    depths = [0]
    for parent_idx, (c0, c1) in enumerate(branch_top2):
        if parent_idx >= len(tokens):
            break
        for tok in (c0, c1):
            if len(tokens) >= max_nodes:
                break
            tokens.append(int(tok))
            parents.append(parent_idx)
            depths.append(depths[parent_idx] + 1)
        if len(tokens) >= max_nodes:
            break

    n = len(tokens)
    mask = torch.zeros((n, n), dtype=torch.bool)
    for i in range(n):
        cur = i
        while cur >= 0:
            mask[i, cur] = True
            cur = parents[cur]
    return TreeDraftTopology(token_ids=tokens, parents=parents, depths=depths, causal_mask=mask)


def verify_draft_tree_exact(tree: TreeDraftTopology, target_argmax: list[int]) -> tuple[list[int], list[int]]:
    """Lossless greedy tree verification: returns (accepted_node_indices, accepted_tokens_incl_bonus).

    Mathematically identical to sequential autoregressive target decoding along the longest
    verified root-to-leaf path plus the target's bonus token at the terminal verified node.
    """
    accepted_nodes = [0]
    accepted_tokens = [tree.token_ids[0]]
    cur = 0
    while True:
        want = int(target_argmax[cur])
        matched_child = -1
        for idx in range(cur + 1, len(tree.token_ids)):
            if tree.parents[idx] == cur and tree.token_ids[idx] == want:
                matched_child = idx
                break
        accepted_tokens.append(want)
        if matched_child < 0:
            break
        accepted_nodes.append(matched_child)
        cur = matched_child
    return accepted_nodes, accepted_tokens


@ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=True)
def dsv41_dspark_fused_step_c4(
    taps_3l,
    seed_proj_w,
    norm_w,
    head_w,
    local_top2_val,
    local_top2_id,
    vocab_offset: int = 0,
):
    """Fused 1-launch DSpark seed + RMSNorm + TP4 draft-vocab projection + on-chip Top-2 (for Tree-DSpark).

    Eliminates 3 separate kernel launches & intermediate DDR roundtrips (seed -> norm -> head -> top2).
    Shapes:
      taps_3l:        [T, 3, D] BF16 (captured L37, L38, L39 target hidden taps)
      seed_proj_w:    [D, 3*D] BF16  (or compact [D, D] per-tap fused weight; here [D, 3*D])
      norm_w:         [D] BF16
      head_w:         [V_shard, D] BF16 (V_shard divisible by 4, e.g. 32320)
      local_top2_val: [T, 8] FP32 (4 cores x top-2 values per token = 64 B/tok D2H)
      local_top2_id:  [T, 8] I32  (4 cores x top-2 global IDs per token)
    """
    import numpy as np
    import axnn.dsl as ax
    from ax_kernels.utils import rmsnorm, token_slice
    from ax_kernels.deepseek_v4_1_flash_c4.common import publish, scalar
    from ax_kernels.deepseek_v4_1_flash_c4.linear import linear

    rows, n_taps, hidden = taps_3l.shape
    v_shard = head_w.shape[0]
    core = ax.program_id(0)
    assert ax.num_programs(0) == 4 and n_taps == 3 and v_shard % 4 == 0

    # Stage 1: Fuse 3-layer taps -> [T, D] across 4 cores (tiled BF16 linear, ~512 KB OCM)
    d_sl = token_slice(core, 4, hidden)
    taps_flat = ax.dsl.load(taps_3l).reshape(rows, n_taps * hidden)
    seed_part = linear(
        taps_flat,
        seed_proj_w[d_sl],
        None,
        f"dspark_seed_c{core}",
        output_dtype=ax.bf16,
        accumulation_dtype=ax.fp32,
        oc_tile_size=256,
        ic_tile_size=1024,
        prefetch_weights=True,
    )

    seed_shared = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    ax.dsl.move(seed_part, r=seed_shared[:, d_sl])
    publish(seed_shared)

    # Stage 2: RMSNorm(D) into SHARED_OCM
    nw = ax.dsl.load(norm_w)
    h_norm = ax.dsl.create_tensor((rows, hidden), ax.bf16, ax.MemoryType.SHARED_OCM)
    if core == 0:
        x_f = ax.dsl.cast(seed_shared, dtype=ax.fp32)
        rms = ax.dsl.div(
            scalar(1.0, ax.fp32),
            ax.dsl.sqrt(
                ax.dsl.add(
                    ax.dsl.mul(ax.dsl.sum(ax.dsl.mul(x_f, x_f, output_dtype=ax.fp32), dim=-1, keepdim=True, output_dtype=ax.fp32),
                               scalar(1.0 / hidden, ax.fp32), output_dtype=ax.fp32),
                    scalar(1e-6, ax.fp32),
                    output_dtype=ax.fp32,
                ),
                output_dtype=ax.fp32,
            ),
            output_dtype=ax.fp32,
        )
        y = ax.dsl.mul(ax.dsl.mul(x_f, rms, output_dtype=ax.fp32), ax.dsl.cast(nw, dtype=ax.fp32).reshape(1, hidden), output_dtype=ax.bf16)
        ax.dsl.move(y, r=h_norm)
    publish(h_norm)

    # Stage 3: Vocab-sharded draft head + streaming on-chip Top-2 per core (256-row tiles, zero logits DDR write!)
    v_sl = token_slice(core, 4, v_shard)
    v_loc = v_sl.stop - v_sl.start
    tile_v = 256
    h_loc = ax.dsl.create_tensor((rows, hidden), ax.bf16)
    ax.dsl.move(h_norm, r=h_loc)

    # Maintain running top-2 (v1 >= v2) across vocab tiles
    best_v1 = ax.dsl.full((rows, 1), ax.fp32, fill_value=-1e30)
    best_i1 = ax.dsl.full((rows, 1), ax.int32, fill_value=0)
    best_v2 = ax.dsl.full((rows, 1), ax.fp32, fill_value=-1e30)
    best_i2 = ax.dsl.full((rows, 1), ax.int32, fill_value=0)

    for off in range(0, v_loc, tile_v):
        end = min(off + tile_v, v_loc)
        w_t = ax.dsl.load(head_w[v_sl.start + off : v_sl.start + end])
        logits_t = ax.dsl.matmul(h_loc, w_t, transposed=True, output_dtype=ax.fp32)
        tv, ti = ax.dsl.topk(logits_t, k=2, dim=-1)
        ti_g = ax.dsl.add(ax.dsl.cast(ti, dtype=ax.int32), scalar(vocab_offset + v_sl.start + off, ax.int32), output_dtype=ax.int32)
        # Merge 4 candidates [best_v1, best_v2, tv[:,0], tv[:,1]] -> new top-2
        cand_v = ax.dsl.concat(best_v1, best_v2, tv, dim=-1)
        cand_i = ax.dsl.concat(best_i1, best_i2, ti_g, dim=-1)
        new_v, pos = ax.dsl.topk(cand_v, k=2, dim=-1)
        # Gather matching global ids for 4-element vector via mask
        idx_grid = ax.dsl.from_numpy(np.arange(4, dtype=np.int32)).reshape(1, 4)
        pos_i32 = ax.dsl.cast(pos, dtype=ax.int32)
        p0 = pos_i32[:, 0:1]
        p1 = pos_i32[:, 1:2]
        d0 = ax.dsl.sub(idx_grid, p0, output_dtype=ax.int32)
        d1 = ax.dsl.sub(idx_grid, p1, output_dtype=ax.int32)
        a0 = ax.dsl.maximum(d0, ax.dsl.mul(d0, scalar(-1, ax.int32), output_dtype=ax.int32), output_dtype=ax.int32)
        a1 = ax.dsl.maximum(d1, ax.dsl.mul(d1, scalar(-1, ax.int32), output_dtype=ax.int32), output_dtype=ax.int32)
        m0 = ax.dsl.cast(ax.dsl.sub(scalar(1, ax.int32), ax.dsl.clip(a0, min=0, max=1), output_dtype=ax.int32), dtype=ax.uint8)
        m1 = ax.dsl.cast(ax.dsl.sub(scalar(1, ax.int32), ax.dsl.clip(a1, min=0, max=1), output_dtype=ax.int32), dtype=ax.uint8)
        best_v1 = new_v[:, 0:1]
        best_v2 = new_v[:, 1:2]
        best_i1 = ax.dsl.sum(ax.dsl.where(m0, cand_i, scalar(0, ax.int32)), dim=-1, keepdim=True, output_dtype=ax.int32)
        best_i2 = ax.dsl.sum(ax.dsl.where(m1, cand_i, scalar(0, ax.int32)), dim=-1, keepdim=True, output_dtype=ax.int32)

    out_v = ax.dsl.concat(best_v1, best_v2, dim=-1)
    out_i = ax.dsl.concat(best_i1, best_i2, dim=-1)
    ax.dsl.store(out_v, r=local_top2_val[:, core * 2 : (core + 1) * 2])
    ax.dsl.store(out_i, r=local_top2_id[:, core * 2 : (core + 1) * 2])
    return local_top2_val, local_top2_id
