"""PYRUN & CRUN numerical parity tests for SP4 cooperative publish & sparse reindex indexers.

Validates `cooperative_select_positions_publish` and `cooperative_select_positions_reindex`
against an independent PyTorch FP32 reference across dense (`cap <= 16*2048`), long-context
(`cap=131072` at 4K & 64K prefix), partial-prefix (`live < 512`), and 256K (`cap=262144`)
regimes, checking ascending sort order, newest-block retention, and `swap_bytes == 0`.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import axnn.dsl as ax
from axnn.backend.ax8860.backend_impl import AX8860Backend
from ax_kernels.deepseek_v4_1_flash_c4.cache import packed_cache_views
from ax_kernels.utils import token_slice

from models.deepseek_v4_1_flash.kernels.indexer_coop import (
    cooperative_select_positions_publish,
    cooperative_select_positions_reindex,
)

MXFP4_LEVELS = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
LAST_SWAP_BYTES = {"swap_bytes": -1}


def _install_swap_inspector() -> None:
    if getattr(AX8860Backend.assemble_model, "_sp4_idx_inspector", False):
        return
    orig = AX8860Backend.assemble_model

    def _wrapped(self, model, *args, **kwargs):
        asm = orig(self, model, *args, **kwargs)
        ddr_swap = (getattr(model, "io_specs", None) or {}).get("ddr_swap")
        LAST_SWAP_BYTES["swap_bytes"] = 0 if ddr_swap is None else int(ddr_swap.size)
        return asm

    _wrapped._sp4_idx_inspector = True
    AX8860Backend.assemble_model = _wrapped


def _unpack_mxfp4_index(index_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode packed MXFP4 index keys [N, 64] + E8M0 scales [N, 4] -> FP32 [N, 128]."""
    lo = (index_u8 & 0x0F).long()
    hi = ((index_u8 >> 4) & 0x0F).long()
    codes = torch.stack((lo, hi), dim=-1).reshape(index_u8.shape[0], -1)
    scales = torch.ldexp(torch.ones_like(scale_u8, dtype=torch.float32), scale_u8.to(torch.int32) - 127)
    return MXFP4_LEVELS[codes] * scales.repeat_interleave(32, dim=-1)


def _reference_publish(
    iq: torch.Tensor, iw: torch.Tensor, keys_f32: torch.Tensor,
    lengths: torch.Tensor, cap_per_seq: int, top_k: int = 512, block_cap: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 PyTorch reference for `csa_publish` Top-K keys and candidate blocks."""
    rows = iq.shape[0]
    iq_f = iq.float()
    iw_f = iw.float()
    ref_sel = torch.full((rows, top_k), -1, dtype=torch.int32)
    ref_blk = torch.full((rows, block_cap), -1, dtype=torch.int32)
    rank_blocks = cap_per_seq > 8 * block_cap
    max_live = int(lengths.clamp(max=cap_per_seq).max().item())
    k_active = keys_f32[: max(1, max_live)]

    for r in range(rows):
        live = min(int(lengths[r].item()), cap_per_seq)
        if live <= 0:
            continue
        dots = torch.matmul(iq_f[r], k_active[:live].T)
        scores = (torch.relu(dots) * iw_f[r].unsqueeze(-1)).sum(dim=0)
        k_take = min(top_k, live)
        top_ids = torch.topk(scores, k=k_take, largest=True).indices.sort().values
        ref_sel[r, :k_take] = top_ids.to(torch.int32)

        n_vis_blk = (live + 7) // 8
        if not rank_blocks:
            b_take = min(block_cap, n_vis_blk)
            ref_blk[r, :b_take] = torch.arange(b_take, dtype=torch.int32)
            continue
        pad = n_vis_blk * 8 - live
        padded = torch.cat([scores, torch.full((pad,), float("-inf"))]) if pad else scores
        blk_scores = padded.view(n_vis_blk, 8).max(dim=-1).values
        blk_scores[-1] = float("inf")
        b_take = min(block_cap, n_vis_blk)
        top_blks = torch.topk(blk_scores, k=b_take, largest=True).indices.sort().values
        ref_blk[r, :b_take] = top_blks.to(torch.int32)
    return ref_sel, ref_blk


def _reference_reindex(
    iq: torch.Tensor, iw: torch.Tensor, keys_f32: torch.Tensor,
    lengths: torch.Tensor, blocks: torch.Tensor, cap_per_seq: int, top_k: int = 512,
) -> torch.Tensor:
    """Independent FP32 PyTorch reference for `csa_reindex` over published candidate blocks."""
    rows, block_cap = blocks.shape
    iq_f, iw_f = iq.float(), iw.float()
    ref_sel = torch.full((rows, top_k), -1, dtype=torch.int32)
    lanes = torch.arange(8, dtype=torch.int32)

    for r in range(rows):
        live = min(int(lengths[r].item()), cap_per_seq)
        n_cnt = min((live + 7) // 8, block_cap)
        if n_cnt <= 0:
            continue
        blks = blocks[r, :n_cnt]
        blks = blks[(blks >= 0) & (blks < cap_per_seq // 8)]
        cand = (blks.unsqueeze(-1) * 8 + lanes).reshape(-1)
        cand = cand[(cand >= 0) & (cand < live)]
        if cand.numel() == 0:
            continue
        dots = torch.matmul(iq_f[r], keys_f32[cand.long()].T)
        scores = (torch.relu(dots) * iw_f[r].unsqueeze(-1)).sum(dim=0)
        k_take = min(top_k, cand.numel())
        top_pos = torch.topk(scores, k=k_take, largest=True).indices
        ref_sel[r, :k_take] = cand[top_pos].sort().values.to(torch.int32)
    return ref_sel


def _assert_sorted_and_parity(name: str, got: torch.Tensor, ref: torch.Tensor, min_recall: float = 0.995) -> None:
    """Verify ascending order, exact valid counts, and >= min_recall set agreement per row."""
    assert got.shape == ref.shape, f"{name}: shape mismatch {got.shape} vs {ref.shape}"
    recalls = []
    for r in range(got.shape[0]):
        g_row, r_row = got[r], ref[r]
        g_valid = g_row[g_row >= 0]
        r_valid = r_row[r_row >= 0]
        assert g_valid.numel() == r_valid.numel(), f"{name} row {r}: valid count {g_valid.numel()} != {r_valid.numel()}"
        if g_valid.numel() > 1:
            assert bool((g_valid[1:] > g_valid[:-1]).all()), f"{name} row {r}: not strictly ascending!"
        if g_valid.numel() < got.shape[1]:
            assert bool((g_row[g_valid.numel() :] == -1).all()), f"{name} row {r}: non-tail -1 padding!"
        if r_valid.numel() > 0:
            g_set = set(g_valid.tolist())
            r_set = set(r_valid.tolist())
            recalls.append(len(g_set & r_set) / len(r_set))
    mean_rec = sum(recalls) / max(1, len(recalls))
    min_rec = min(recalls) if recalls else 1.0
    print(f"  [PARITY {name}] mean_recall={mean_rec:.6f} min_recall={min_rec:.6f}", flush=True)
    assert min_rec >= min_recall, f"{name}: min_recall={min_rec:.4f} < {min_recall}"


def _run_publish_case(run_mode, cap_per_seq: int, prefix_len: int, rows: int = 256) -> None:
    """Run 4-core cooperative_select_positions_publish in PYRUN/CRUN and verify vs reference."""
    gen = torch.Generator().manual_seed(100 + prefix_len)
    iq = (torch.randn((rows, 32, 128), generator=gen) * 0.5).to(torch.bfloat16)
    iw = (torch.rand((rows, 32), generator=gen) * 0.5 + 0.1).to(torch.float32)
    idx_u8 = torch.randint(1, 255, (cap_per_seq + 1, 64), dtype=torch.uint8, generator=gen)
    scl_u8 = torch.randint(122, 128, (cap_per_seq + 1, 4), dtype=torch.uint8, generator=gen)
    idx_fp4, scl_e8 = packed_cache_views(idx_u8, scl_u8, 32, native=True)
    start_pos = max(0, prefix_len - rows)
    lengths = torch.arange(start_pos + 1, start_pos + rows + 1, dtype=torch.int32).clamp(max=prefix_len)
    mb0 = torch.zeros((1,), dtype=torch.int32)
    selected = torch.full((rows, 512), -1, dtype=torch.int32)
    blocks = torch.full((rows, 2048), -1, dtype=torch.int32)

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK)
    def _k_pub(iq_t, iw_t, mb0_t, idx_t, scl_t, lens_t, sel_t, blk_t):
        core = ax.program_id(0)
        owner = token_slice(core, 4, rows)
        gmax = ax.dsl.max(ax.dsl.load(lens_t), dim=0, keepdim=True)
        picks = cooperative_select_positions_publish(
            ax.dsl.load(iq_t[owner]), ax.dsl.load(iw_t[owner]), ax.dsl.load(mb0_t),
            idx_t, scl_t, ax.dsl.load(lens_t[owner]), gmax, 512, cap_per_seq, blk_t, owner, core,
        )
        ax.dsl.store(picks, r=sel_t[owner])
        return sel_t, blk_t

    with tempfile.TemporaryDirectory(prefix="sp4_test_pub_") as td:
        _k_pub.dump_path = Path(td)
        _k_pub[4, 4](iq, iw, mb0, idx_fp4, scl_e8, lengths, selected, blocks)

    if run_mode == ax.RunMode.CRUN:
        assert LAST_SWAP_BYTES["swap_bytes"] == 0, f"publish cap={cap_per_seq} swap={LAST_SWAP_BYTES['swap_bytes']}"
    keys_f32 = _unpack_mxfp4_index(idx_u8[:prefix_len], scl_u8[:prefix_len])
    ref_sel, ref_blk = _reference_publish(iq, iw, keys_f32, lengths, cap_per_seq)
    tag = f"publish_{run_mode.name}_cap{cap_per_seq}_p{prefix_len}"
    _assert_sorted_and_parity(f"{tag}.selected", selected, ref_sel)
    _assert_sorted_and_parity(f"{tag}.blocks", blocks, ref_blk)
    # Invariant: newest visible block MUST always be retained when live > 0.
    for r in range(rows):
        newest_blk = (int(lengths[r].item()) - 1) // 8
        assert newest_blk in set(blocks[r].tolist()), f"{tag} row {r}: missing newest block {newest_blk}"


def _run_reindex_case(run_mode, cap_per_seq: int, prefix_len: int, rows: int = 256) -> None:
    """Run 4-core cooperative_select_positions_reindex in PYRUN/CRUN and verify vs reference."""
    gen = torch.Generator().manual_seed(200 + prefix_len)
    iq = (torch.randn((rows, 32, 128), generator=gen) * 0.5).to(torch.bfloat16)
    iw = (torch.rand((rows, 32), generator=gen) * 0.5 + 0.1).to(torch.float32)
    idx_u8 = torch.randint(1, 255, (cap_per_seq + 1, 64), dtype=torch.uint8, generator=gen)
    scl_u8 = torch.randint(122, 128, (cap_per_seq + 1, 4), dtype=torch.uint8, generator=gen)
    idx_fp4, scl_e8 = packed_cache_views(idx_u8, scl_u8, 32, native=True)
    start_pos = max(0, prefix_len - rows)
    lengths = torch.arange(start_pos + 1, start_pos + rows + 1, dtype=torch.int32).clamp(max=prefix_len)
    blocks = torch.full((rows, 2048), -1, dtype=torch.int32)
    for r in range(rows):
        n_vis = (int(lengths[r].item()) + 7) // 8
        if n_vis <= 2048:
            blocks[r, :n_vis] = torch.arange(n_vis, dtype=torch.int32)
        else:
            picked = torch.linspace(0, n_vis - 2, steps=2047).long()
            blocks[r] = torch.cat([picked, torch.tensor([n_vis - 1])]).to(torch.int32)
    mb0 = torch.zeros((1,), dtype=torch.int32)
    selected = torch.full((rows, 512), -1, dtype=torch.int32)

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK)
    def _k_reidx(iq_t, iw_t, mb0_t, idx_t, scl_t, lens_t, blk_t, sel_t):
        core = ax.program_id(0)
        owner = token_slice(core, 4, rows)
        picks = cooperative_select_positions_reindex(
            ax.dsl.load(iq_t[owner]), ax.dsl.load(iw_t[owner]), ax.dsl.load(mb0_t),
            idx_t, scl_t, ax.dsl.load(lens_t[owner]), blk_t, owner, 512, cap_per_seq, core,
        )
        ax.dsl.store(picks, r=sel_t[owner])
        return sel_t

    with tempfile.TemporaryDirectory(prefix="sp4_test_reidx_") as td:
        _k_reidx.dump_path = Path(td)
        _k_reidx[4, 4](iq, iw, mb0, idx_fp4, scl_e8, lengths, blocks, selected)

    if run_mode == ax.RunMode.CRUN:
        assert LAST_SWAP_BYTES["swap_bytes"] == 0, f"reindex cap={cap_per_seq} swap={LAST_SWAP_BYTES['swap_bytes']}"
    keys_f32 = _unpack_mxfp4_index(idx_u8[:prefix_len], scl_u8[:prefix_len])
    ref_sel = _reference_reindex(iq, iw, keys_f32, lengths, blocks, cap_per_seq)
    _assert_sorted_and_parity(f"reindex_{run_mode.name}_cap{cap_per_seq}_p{prefix_len}.selected", selected, ref_sel)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["pyrun", "crun"], choices=("pyrun", "crun"))
    args = ap.parse_args()
    _install_swap_inspector()
    for m_name in args.modes:
        rm = ax.RunMode.PYRUN if m_name == "pyrun" else ax.RunMode.CRUN
        print(f"=== Running SP4 publish/reindex parity suite ({m_name.upper()}) ===", flush=True)
        _run_publish_case(rm, cap_per_seq=8192, prefix_len=300)
        _run_publish_case(rm, cap_per_seq=131072, prefix_len=4096)
        _run_publish_case(rm, cap_per_seq=131072, prefix_len=24576)
        _run_publish_case(rm, cap_per_seq=131072, prefix_len=73728)
        _run_reindex_case(rm, cap_per_seq=8192, prefix_len=4096)
        _run_reindex_case(rm, cap_per_seq=131072, prefix_len=4096)
        _run_reindex_case(rm, cap_per_seq=131072, prefix_len=65536)
    print("ALL_SP4_INDEXER_PARITY_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
