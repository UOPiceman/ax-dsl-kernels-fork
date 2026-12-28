#!/usr/bin/env python3
"""P2 Single-Layer Full Fusion + Exact T=1/T=5/T=6 AOT Compiler for DeepSeek-V4.1-Flash (4xAX8860).

Compiles the 212-model P2+P3-2 NeuLink overlay (56-site dual-buffer SET_IMM templates + patch tables
and exact T=1/5/6/20/40 heads/projections):
  1. Single-Layer Full Fusion (`Attn + NL(even) + MoE + NL(odd)`):
     T in {1, 6, 8, 16, 32, 64} x 7 modes (swa_L00, full_L02, carry_full_L02, reuse_L03,
     publish_L20, reuse_L21, reindex_L32) x 4 ranks = 168 models.
  2. Exact T=5 Single-Layer Fused 3L DSpark MTP (`mtp_layer_fused_t5_r0..3`): 4 models.
  3. Exact 5-Row Batched Single-Layer Fused 3L DSpark MTP (`C=4 T=20`, `C=8 T=40`):
     `mtp_batched_layer_fused_t20_r0..3` (4) + `mtp_batched8_layer_fused_t40_r0..3` (4)
     + `mtp_head_{mxfp8,fused_bf16}_t{20,40}` (4) = 12 models.
  4. Exact T=1 & T=6 standalone `neulink_add_{even,odd}` (36 patch sites): 16 models.
  5. Exact T=1 & T=6 `lm_head_fused_mxfp8_r0..3` (8), `dspark_main_proj_t{1,6}` (2),
     and T=5 `mtp_head_mxfp8_t5` (1) + `mtp_head_fused_bf16_t5` (1) = 12 models.

Zero modifications to upstream `npu-codebase`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_NPU_ROOT = Path(os.environ.get("NPU_CODEBASE_DIR", str(_REPO_ROOT.parent / "npu-codebase")))
for _p in (str(_NPU_ROOT / "axnn"), str(_NPU_ROOT / "ax-kernels"), str(_REPO_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import axnn.dsl as ax
from axnn.backend.base import MemoryType
from axnn.dsl.dtype import signal_dtype
from axnn.dsl.util import DslTensor

from models.deepseek_v4_1_flash.kernels.dspark_mtp_opt import dspark_main_proj_c4
from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import (
    ALL_SIG_NAMES,
    make_layer_fused,
    make_mtp_batched_layer_fused,
    make_mtp_layer_fused,
    make_standalone_neulink_add,
)
from models.deepseek_v4_1_flash.kernels.weights_native import pack_shared_gate_up_fp8
from models.deepseek_v4_1_flash.tools import compile_neulink_fused_aot as cfa

ATTN_MODES_ALL = (
    (0, "swa_L00", False),
    (2, "full_L02", False),
    (2, "full_L02", True),
    (3, "reuse_L03", False),
    (20, "publish_L20", False),
    (21, "reuse_L21", False),
    (32, "reindex_L32", False),
)


def install_multibody_neulink_hook() -> None:
    """Out-of-tree compiler hook supporting multiple unconditional top-level NeuLink BODY blocks.

    Enforces strict 4-core <-> 2-subchannel mid-graph barriers (all CORE0..3 partial stores before
    NeuLink entry, all CORE0..3 partial loads after both subchannels' Round-2 signal_wait exits)
    and assigns dedicated generation_block=None global sync registers to compute <-> NeuLink edges.
    """
    from axnn.backend import base as _base
    from axnn.backend.ax8860 import assembler as _asm_mod
    from axnn.backend.ax8860 import backend_types as _bt
    from axnn.backend.ax8860 import program_transformation as _pt_mod
    from axnn.backend.ax8860 import spec as _spec

    if getattr(_pt_mod.transform, "_p2_multibody_hook", False):
        return

    _orig_transform = _pt_mod.transform
    _orig_multicore_dep_analysis = _asm_mod.multicore_dep_analysis

    def _hoist_compute_deps_per_block(mcg) -> None:
        if _base.NPUCore.NEULINK not in mcg.progs:
            return
        nl_prog = mcg.progs[_base.NPUCore.NEULINK]
        first_task_by_sc_blk = {}
        for pid, proc in enumerate(nl_prog.procs):
            for t in proc.tasks:
                if (pid, t.block) not in first_task_by_sc_blk:
                    first_task_by_sc_blk[(pid, t.block)] = t
            for t in proc.tasks:
                entry = first_task_by_sc_blk[(pid, t.block)]
                if t is entry:
                    continue
                to_move = [
                    (dc, dl) for (dc, dl) in t.extra_deps if _base.NPUCore(dc) != _base.NPUCore.NEULINK
                ]
                if not to_move:
                    continue
                existing = set(entry.extra_deps)
                for dc, dl in to_move:
                    mcg.task_del_dep(_base.NPUCore.NEULINK, t.label, _base.NPUCore(dc), dl)
                    if (dc, dl) not in existing:
                        mcg.task_add_dep(_base.NPUCore.NEULINK, entry.label, None, _base.NPUCore(dc), dl, None)
                        existing.add((dc, dl))
            for t in proc.tasks:
                entry = first_task_by_sc_blk[(pid, t.block)]
                if t is entry:
                    continue
                leftover = [
                    (dc, dl) for (dc, dl) in t.extra_deps if _base.NPUCore(dc) != _base.NPUCore.NEULINK
                ]
                assert not leftover, f"Leftover compute->NeuLink deps on {t.label}: {leftover}"

    def _enforce_midgraph_neulink_barriers(mcg, block_topo_index) -> None:
        if _base.NPUCore.NEULINK not in mcg.progs:
            return
        nl_prog = mcg.progs[_base.NPUCore.NEULINK]
        first_by_sc_blk = {}
        last_by_sc_blk = {}
        for pid, proc in enumerate(nl_prog.procs):
            for t in proc.tasks:
                if (pid, t.block) not in first_by_sc_blk:
                    first_by_sc_blk[(pid, t.block)] = t
                last_by_sc_blk[(pid, t.block)] = t

        nl_blocks = {blk for (_, blk) in first_by_sc_blk}
        if len(nl_blocks) < 2:
            return

        mid_blk = min(nl_blocks, key=lambda b: block_topo_index[b])
        for nl_blk in sorted(nl_blocks, key=lambda b: block_topo_index[b]):
            prefixes = set()
            for pid in range(len(nl_prog.procs)):
                for nl_t in nl_prog.procs[pid].tasks:
                    if nl_t.block != nl_blk:
                        continue
                    for dc, dl in nl_t.extra_deps:
                        if _base.NPUCore(dc) != _base.NPUCore.NEULINK and dl.startswith("st:"):
                            m_pre = re.match(r"^(st:[A-Za-z0-9_]+?)\d", dl)
                            if m_pre:
                                prefixes.add(m_pre.group(1))
            assert prefixes, f"Could not infer store prefix for NeuLink block {nl_blk}"
            for core, prog in mcg.progs.items():
                if core == _base.NPUCore.NEULINK:
                    continue
                matched_stores = [
                    t for proc in prog.procs for t in proc.tasks
                    if t.block == nl_blk and any(t.label.startswith(p) for p in prefixes)
                ]
                assert matched_stores, f"Expected stores matching {prefixes} on {core.name} in {nl_blk}"
                for pid in range(len(nl_prog.procs)):
                    entry = first_by_sc_blk.get((pid, nl_blk))
                    if entry is None:
                        continue
                    existing = set(entry.extra_deps)
                    for st_t in matched_stores:
                        if (core.value, st_t.label) not in existing:
                            mcg.task_add_dep(_base.NPUCore.NEULINK, entry.label, None, core, st_t.label, None)
                            existing.add((core.value, st_t.label))

        mid_exits = [
            last_by_sc_blk[(pid, mid_blk)]
            for pid in range(len(nl_prog.procs))
            if (pid, mid_blk) in last_by_sc_blk
        ]
        assert len(mid_exits) == 2, f"Expected 2 subchannel exits for {mid_blk}, got {len(mid_exits)}"
        exit_labels = {t.label for t in mid_exits}

        consumers = set()
        for core, prog in mcg.progs.items():
            if core == _base.NPUCore.NEULINK:
                continue
            for proc in prog.procs:
                for t in proc.tasks:
                    if t.block != mid_blk:
                        continue
                    if "ld:partial_attn" in t.label:
                        consumers.add((core, t.label))
                    for dc, dl in list(t.extra_deps):
                        if (
                            _base.NPUCore(dc) == _base.NPUCore.NEULINK
                            and mcg.tasks[_base.NPUCore.NEULINK][dl].block == mid_blk
                        ):
                            consumers.add((core, t.label))
                            if dl not in exit_labels:
                                mcg.task_del_dep(core, t.label, _base.NPUCore.NEULINK, dl)

        assert consumers, f"Expected at least one CORE0..3 consumer of partial_attn in {mid_blk}"
        for core, clabel in consumers:
            ctask = mcg.tasks[core][clabel]
            existing = set(ctask.extra_deps)
            for ex_t in mid_exits:
                if (_base.NPUCore.NEULINK.value, ex_t.label) not in existing:
                    mcg.task_add_dep(core, clabel, None, _base.NPUCore.NEULINK, ex_t.label, None)
                    existing.add((_base.NPUCore.NEULINK.value, ex_t.label))

    def _patched_transform(mcg, opt, block_graphs, relative_addr_spaces):
        if _base.NPUCore.NEULINK in mcg.progs:
            has_multi = any(
                bg is not None and (len(bg.blocks) != 1 or not bg.has_only_body_blocks())
                for core, bg in block_graphs.items()
                if core != _base.NPUCore.NEULINK
            )
            if has_multi:
                communication_blocks = {
                    task.block
                    for proc in mcg.progs[_base.NPUCore.NEULINK].procs
                    for task in proc.tasks
                }
                for comm_block in communication_blocks:
                    for core, program in mcg.progs.items():
                        if core == _base.NPUCore.NEULINK or not any(proc.tasks for proc in program.procs):
                            continue
                        bg = block_graphs.get(core)
                        if bg is None:
                            raise NotImplementedError(f"Missing BlockGraph for {core}")
                        is_root_body = any(
                            b.name == comm_block and b.block_type == _base.BlockType.BODY for b in bg.roots
                        )
                        if not is_root_body:
                            raise NotImplementedError(
                                f"NeuLink block {comm_block!r} is not an unconditional top-level BODY on {core.name}"
                            )
                res = _pt_mod.TransformRes()
                _pt_mod.insert_core_wait_tasks(mcg)
                if opt.export_program:
                    _pt_mod.export_program(mcg, dump_dir=opt.export_dir, name="program")

                for bg in block_graphs.values():
                    _pt_mod.update_block_control_tensor_addrs(bg, relative_addr_spaces)
                block_names = [b.name for b in next(iter(block_graphs.values())).get_blocks()]
                for core, bg in block_graphs.items():
                    assert [b.name for b in bg.get_blocks()] == block_names, f"BlockGraph differs on [{core.name}]"
                res.block_topo_index = {bname: idx for idx, bname in enumerate(block_names)}

                for core in mcg.progs:
                    if core == _base.NPUCore.NEULINK:
                        continue
                    bg = block_graphs[core]
                    for proc in mcg.progs[core].procs:
                        for task in proc.tasks:
                            assert task.block in bg.blocks
                        proc.tasks.sort(key=lambda t: res.block_topo_index[t.block])

                if len(mcg.progs) > 1:
                    _enforce_midgraph_neulink_barriers(mcg, res.block_topo_index)
                    _pt_mod.eliminate_useless_global_dep(mcg)
                    prelim = _pt_mod.estimation.multicore_task_estimation(mcg)
                    if opt.enable_global_producer_sync_merge:
                        _pt_mod.merge_global_producer_sync(mcg, prelim, opt.producer_sync_merge_threshold)
                    if opt.enable_global_consumer_sync_merge:
                        _pt_mod.merge_global_consumer_sync(mcg, prelim)
                    _pt_mod.transform_non_relay_task_global_dep(mcg)
                _hoist_compute_deps_per_block(mcg)
                return res
        res = _orig_transform(mcg, opt, block_graphs, relative_addr_spaces)
        _hoist_compute_deps_per_block(mcg)
        return res

    def _patched_multicore_dep_analysis(mcg, runtime_data_spec, external_label_mapping=None, print_sync_table=False):
        sync_info, global_reg_base = _orig_multicore_dep_analysis(
            mcg, runtime_data_spec, external_label_mapping=external_label_mapping, print_sync_table=print_sync_table
        )
        if _base.NPUCore.NEULINK not in mcg.progs:
            return sync_info, global_reg_base
        compute_blocks = {
            task.block
            for core, prog in mcg.progs.items()
            if core != _base.NPUCore.NEULINK
            for proc in prog.procs
            for task in proc.tasks
        }
        if len(compute_blocks) <= 1:
            return sync_info, global_reg_base
        next_reg = global_reg_base
        for core, prog in mcg.progs.items():
            for proc in prog.procs:
                for task in proc.tasks:
                    consumers = mcg.global_p2c[core].get(task.label, [])
                    if not consumers:
                        continue
                    involves_nl = (core == _base.NPUCore.NEULINK) or any(
                        c_core == _base.NPUCore.NEULINK for c_core, _ in consumers
                    )
                    if not involves_nl:
                        continue
                    new_syncs = []
                    for s in sync_info[core][task.label].global_sync:
                        assert next_reg < _spec.USER_SIGNAL_BASE
                        new_syncs.append(
                            _bt.SyncInfo(
                                _bt.SyncGroup.GLOBAL, next_reg, 1,
                                addr_base=s.addr_base, generation_block=None, updater=s.updater,
                            )
                        )
                        next_reg += 1
                    sync_info[core][task.label].global_sync = new_syncs
        return sync_info, next_reg

    _patched_transform._p2_multibody_hook = True
    _pt_mod.transform = _patched_transform
    _asm_mod.multicore_dep_analysis = _patched_multicore_dep_analysis


def _make_mtp_kwargs(rows: int, rank: int) -> dict:
    hidden = 5120
    sw1 = cfa._make_mxfp8((576, hidden))
    sw3 = cfa._make_mxfp8((576, hidden))
    rs_w, rs_s = pack_shared_gate_up_fp8(sw1, sw3)
    sd_w, sd_s = cfa._make_mxfp8((hidden, 576))
    ref_m = cfa.make_moe_call_kwargs(rows, rank=rank, with_signals=True)
    wqa, sqa = cfa._make_mxfp8((1280, hidden))
    wqb, sqb = cfa._make_mxfp8((8192, 1280))
    wkv, skv = cfa._make_mxfp8((512, hidden))
    woa, soa = cfa._make_mxfp8((2048, 4096))
    wob, sob = cfa._make_mxfp8((hidden, 2048))
    return {
        "residual": torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_branch": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "mid_residual": torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        "mid_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "mid_post": torch.zeros((rows, 4), dtype=torch.float32),
        "mid_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "partial_attn": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "residual_out": torch.zeros((rows, 4, hidden), dtype=torch.bfloat16),
        "next_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "post": torch.zeros((rows, 4), dtype=torch.float32),
        "comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "partial_moe": torch.zeros((rows, hidden), dtype=torch.bfloat16),
        "cos": torch.ones((rows, 32), dtype=torch.float32),
        "sin": torch.zeros((rows, 32), dtype=torch.float32),
        "window_kv": torch.zeros((128, 512), dtype=torch.bfloat16),
        "window_valid": torch.ones((128,), dtype=torch.uint8),
        "a_hc": torch.zeros((24, 4 * hidden), dtype=torch.bfloat16),
        "a_base": torch.zeros((24,), dtype=torch.float32),
        "a_gain": torch.zeros((3,), dtype=torch.float32),
        "a_norm": torch.ones((hidden,), dtype=torch.bfloat16),
        "wqa": wqa, "sqa": sqa, "nq": torch.ones((1280,), dtype=torch.bfloat16),
        "wqb": wqb, "sqb": sqb, "wkv": wkv, "skv": skv, "nkv": torch.ones((512,), dtype=torch.bfloat16),
        "woa": woa, "soa": soa, "wob": wob, "sob": sob, "sink": torch.zeros((16,), dtype=torch.float32),
        "valid": torch.ones((rows,), dtype=torch.uint8),
        "m_hc": torch.zeros((24, 4 * hidden), dtype=torch.bfloat16),
        "m_base": torch.zeros((24,), dtype=torch.float32),
        "m_gain": torch.zeros((3,), dtype=torch.float32),
        "m_norm": torch.ones((hidden,), dtype=torch.bfloat16),
        "router_shared_gate_up": rs_w, "router_shared_scale": rs_s,
        "bias": torch.zeros((128,), dtype=torch.float32),
        "shared_down": sd_w, "shared_down_scale": sd_s,
        "expert_gate_up": ref_m["expert_gate_up"][:32].contiguous(),
        "expert_gate_up_scale": ref_m["expert_gate_up_scale"][:32].contiguous(),
        "expert_down": ref_m["expert_down"][:32].contiguous(),
        "expert_down_scale": ref_m["expert_down_scale"][:32].contiguous(),
        "rank": rank,
        "router_bf16": torch.zeros((128, hidden), dtype=torch.bfloat16),
        **cfa.make_signal_descriptors(),
        "chip_id": rank,
    }


def _extract_patch_table(asm_orig, backend, rank: int, tmp_dir: Path, tmpl_path: Path, patch_table_path: Path) -> int:
    directory = asm_orig.neulink_assembled_model.address_directory
    addrs_sent = cfa._build_addresses_for_directory(directory, sentinel=True, rank=rank)
    addrs_ref = cfa._build_addresses_for_directory(directory, sentinel=False, rank=rank)

    sent_path = tmp_dir / "sent.axmodel"
    asm_sent = cfa._clone_assembled_for_bind(asm_orig)
    cfa._finalize_and_wrap_axmodel(asm_sent, backend, addrs_sent, sent_path)
    sent_bytes = sent_path.read_bytes()

    asm_tmpl = cfa._clone_assembled_for_bind(asm_orig)
    cfa._finalize_and_wrap_axmodel(asm_tmpl, backend, addrs_ref, tmpl_path)
    tmpl_bytes = tmpl_path.read_bytes()
    assert len(sent_bytes) == len(tmpl_bytes)

    patch_lines = []
    for entry in directory.entries:
        if entry == directory.system_entry:
            continue
        for col in range(directory.count(entry)):
            peer = col if entry.is_symmetric else directory.local_rank
            key = (entry.name, peer)
            sval, rval = addrs_sent[key], addrs_ref[key]
            gpr_lo = (entry.index + col) * 2
            for hi, (sv, rv) in enumerate(
                ((sval & 0xFFFFFFFF, rval & 0xFFFFFFFF), ((sval >> 32) & 0xFFFFFFFF, (rval >> 32) & 0xFFFFFFFF))
            ):
                for off in cfa._find_all_subbytes(sent_bytes, struct.pack("<I", sv)):
                    if struct.unpack_from("<I", tmpl_bytes, off)[0] == rv:
                        patch_lines.append(f"{off} 0x{rv:08x} # {entry.name} peer={peer} gpr={gpr_lo + hi} hi={hi}")
    patch_table_path.write_text("\n".join(patch_lines) + "\n")
    return len(patch_lines)


def _make_entry(task: dict, tmpl_path: Path) -> dict:
    raw = tmpl_path.read_bytes()
    entry = {
        "filename": task["filename"],
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if task.get("neulink_fused", False):
        entry["neulink_fused"] = True
        entry["neulink_parity"] = task.get("parity", "both")
        entry["neulink_sym_slot"] = task.get("sym_slot", "both")
        entry["patch_table"] = f"{task['filename']}.patch_table.txt"
    return entry


def compile_one(task: dict) -> dict:
    t0 = time.perf_counter()
    cfa._patch_dynamic_ld_compat()
    cfa.patch_cmodel_so()
    install_multibody_neulink_hook()

    kind = task["kind"]
    rows = int(task["rows"])
    rank = int(task.get("rank", 0))
    filename = task["filename"]
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl_path = out_dir / filename
    patch_table_path = out_dir / f"{filename}.patch_table.txt"

    if tmpl_path.exists() and tmpl_path.stat().st_size > 1000:
        if not task.get("neulink_fused", False) or (
            patch_table_path.exists() and patch_table_path.stat().st_size > 100
        ):
            return {
                "filename": filename,
                "logical_key": task["logical_key"],
                "entry": _make_entry(task, tmpl_path),
                "elapsed_s": 0.0,
                "skipped": True,
            }

    tmp_root = os.environ.get("TMPDIR") or None
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"p2_{kind}_T{rows}_r{rank}_") as tmp_s:
        tmp_dir = Path(tmp_s)
        ax.init(chip_num=4, rank_id=rank)
        if kind == "layer_fused":
            layer = int(task["layer"])
            carry = bool(task["carry"])
            akw = cfa.make_attn_call_kwargs(rows, layer=layer, carry=carry, rank=rank, with_signals=True)
            mkw = cfa.make_moe_call_kwargs(rows, rank=rank, with_signals=True)
            kw = {
                "residual": akw["residual"], "incoming_pre": akw["incoming_pre"],
                "prev_branch": akw["prev_branch"], "prev_post": akw["prev_post"], "prev_comb": akw["prev_comb"],
                "mid_residual": akw["residual_out"].clone(), "mid_pre": akw["next_pre"].clone(),
                "mid_post": akw["post"].clone(), "mid_comb": akw["comb"].clone(),
                "partial_attn": akw["partial"].clone(),
                "residual_out": mkw["residual_out"], "next_pre": mkw["next_pre"],
                "post": mkw["post"], "comb": mkw["comb"], "partial_moe": mkw["partial"],
                "positions": akw["positions"], "cos": akw["cos"], "sin": akw["sin"],
                "swa_base": akw["swa_base"], "swa_write_dest": akw["swa_write_dest"],
                "main_base": akw["main_base"], "pair_a_idx": akw["pair_a_idx"],
                "pair_b_idx": akw["pair_b_idx"], "main_write_dest": akw["main_write_dest"],
                "ccos": akw["ccos"], "csin": akw["csin"],
                "a_hc": akw["hc"], "a_hc_scale": akw["hc_scale"], "a_base": akw["base"],
                "a_gain": akw["gain"], "a_norm": akw["norm"],
                "wqa": akw["wqa"], "sqa": akw["sqa"], "nq": akw["nq"],
                "wqb": akw["wqb"], "sqb": akw["sqb"], "wkv": akw["wkv"], "skv": akw["skv"], "nkv": akw["nkv"],
                "woa": akw["woa"], "soa": akw["soa"], "wob": akw["wob"], "sob": akw["sob"], "sink": akw["sink"],
                "wc": akw["wc"], "sc": akw["sc"], "wg": akw["wg"], "sg": akw["sg"], "nc": akw["nc"],
                "wk": akw["wk"], "sk": akw["sk"], "nk": akw["nk"],
                "wi": akw["wi"], "si": akw["si"], "wh": akw["wh"], "sh": akw["sh"],
                "swa": akw["swa"], "swa_scale": akw["swa_scale"],
                "main": akw["main"], "main_scale": akw["main_scale"],
                "index": akw["index"], "index_scale": akw["index_scale"],
                "selected": akw["selected"], "blocks": akw["blocks"],
                "mode": akw["mode"], "ratio": akw["ratio"],
                "cap_per_seq": akw["cap_per_seq"], "valid_lengths": akw["valid_lengths"],
                "valid": mkw["valid"],
                "m_hc": mkw["hc"], "m_hc_scale": mkw["hc_scale"], "m_base": mkw["base"],
                "m_gain": mkw["gain"], "m_norm": mkw["norm"],
                "router_shared_gate_up": mkw["router_shared_gate_up"],
                "router_shared_scale": mkw["router_shared_scale"],
                "bias": mkw["bias"], "shared_down": mkw["shared_down"], "shared_down_scale": mkw["shared_down_scale"],
                "expert_gate_up": mkw["expert_gate_up"], "expert_gate_up_scale": mkw["expert_gate_up_scale"],
                "expert_down": mkw["expert_down"], "expert_down_scale": mkw["expert_down_scale"],
                "rank": mkw.get("rank", rank), "tmp_x": mkw.get("tmp_x"), "router_bf16": mkw.get("router_bf16"),
                **cfa.make_signal_descriptors(),
                "chip_id": rank,
            }
            if carry:
                kw["carry_pool"] = akw["carry_pool"]
                kw["verify_carry"] = akw["verify_carry"]
            kernel = make_layer_fused(ax.RunMode.BRUN, tmp_dir / "dump", with_carry=carry)
            kernel[4, 4]
            asm_orig, backend = kernel._compile_neulink_brun((), kw)
            metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
            assert metrics["addr_mode"] == 0 and metrics["peak_gprs_used"] <= 128
            sites = _extract_patch_table(asm_orig, backend, rank, tmp_dir, tmpl_path, patch_table_path)
            assert sites == 56, f"{filename}: got {sites} sites != 56"
        elif kind == "mtp_layer_fused":
            kw = _make_mtp_kwargs(rows, rank)
            kernel = make_mtp_layer_fused(ax.RunMode.BRUN, tmp_dir / "dump")
            kernel[4, 4]
            asm_orig, backend = kernel._compile_neulink_brun((), kw)
            metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
            assert metrics["addr_mode"] == 0 and metrics["peak_gprs_used"] <= 128
            sites = _extract_patch_table(asm_orig, backend, rank, tmp_dir, tmpl_path, patch_table_path)
            assert sites == 56, f"{filename}: got {sites} sites != 56"
        elif kind == "mtp_batched_layer_fused":
            n_seqs = int(task["n_seqs"])
            kw = _make_mtp_kwargs(rows, rank)
            kw["window_kv"] = torch.zeros((n_seqs, 128, 512), dtype=torch.bfloat16)
            kw["window_valid"] = torch.ones((n_seqs, 128), dtype=torch.uint8)
            kernel = make_mtp_batched_layer_fused(ax.RunMode.BRUN, tmp_dir / "dump")
            kernel[4, 4]
            asm_orig, backend = kernel._compile_neulink_brun((), kw)
            metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=True)
            assert metrics["addr_mode"] == 0 and metrics["peak_gprs_used"] <= 128
            sites = _extract_patch_table(asm_orig, backend, rank, tmp_dir, tmpl_path, patch_table_path)
            assert sites == 56, f"{filename}: got {sites} sites != 56"
        elif kind == "neulink_add":
            parity = task["parity"]
            kernel = make_standalone_neulink_add(ax.RunMode.BRUN, tmp_dir / "dump", parity=parity)
            buf = torch.zeros((rows, 5120), dtype=torch.bfloat16)
            sigs = [DslTensor(name=name, shape=(1,), dtype=signal_dtype, memory_type=MemoryType.SIGNAL) for name in ALL_SIG_NAMES]
            li = torch.arange(16, dtype=torch.int32).reshape(1, -1)
            lo = torch.zeros_like(li)
            kernel[1]
            asm_orig, backend = kernel._compile_neulink_brun((buf, *sigs, rank, li, lo), {})
            metrics = cfa.inspect_neulink_metrics(asm_orig, check_barrier=False)
            assert metrics["addr_mode"] == 0 and metrics["peak_gprs_used"] <= 128
            sites = _extract_patch_table(asm_orig, backend, rank, tmp_dir, tmpl_path, patch_table_path)
            assert sites == 36, f"{filename}: got {sites} sites != 36"
        elif kind == "lm_head_mxfp8":
            kernel = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=tmp_dir / "dump")(
                dsv41_final_mhc_lm_head_c4.func
            )
            kernel[4, 4]
            hw, hs = cfa._make_mxfp8((32320, 5120))
            kw = {
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "norm_weight": torch.ones((5120,), dtype=torch.bfloat16),
                "head_weight": hw, "head_scale": hs, "out_logits": None,
                "local_max_val": torch.zeros((rows, 4), dtype=torch.float32),
                "local_argmax": torch.zeros((rows, 4), dtype=torch.int32),
                "vocab_offset": rank * 32320,
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
            }
            kernel._prepare_context((), kw, chip_id=0)
            kernel._compile_graph()
            kernel.dump_compiled_axmodel(tmpl_path)
        elif kind == "mtp_head":
            use_mxfp8 = bool(task["mxfp8"])
            kernel = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=tmp_dir / "dump")(
                dsv41_final_mhc_lm_head_c4.func
            )
            kernel[4, 4]
            hw, hs = cfa._make_mxfp8((32320, 5120)) if use_mxfp8 else (torch.zeros((32320, 5120), dtype=torch.bfloat16), None)
            kw = {
                "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
                "norm_weight": torch.ones((5120,), dtype=torch.bfloat16),
                "head_weight": hw, "head_scale": hs,
                "out_logits": torch.zeros((rows, 32320), dtype=torch.bfloat16),
                "local_max_val": None, "local_argmax": None, "vocab_offset": 0,
                "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
                "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
                "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
            }
            kernel._prepare_context((), kw, chip_id=0)
            kernel._compile_graph()
            kernel.dump_compiled_axmodel(tmpl_path)
        elif kind == "main_proj":
            kernel = ax.builder(run_mode=ax.RunMode.BRUN, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=tmp_dir / "dump")(
                dspark_main_proj_c4.func
            )
            kernel[4, 4]
            wp, sp = cfa._make_mxfp8((5120, 15360))
            kw = {
                "tap0": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "tap1": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "tap2": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
                "w_proj": wp, "s_proj": sp,
                "norm_w": torch.ones((5120,), dtype=torch.bfloat16),
                "out_main_x": torch.zeros((rows, 5120), dtype=torch.bfloat16),
            }
            kernel._prepare_context((), kw, chip_id=0)
            kernel._compile_graph()
            kernel.dump_compiled_axmodel(tmpl_path)
        else:
            raise ValueError(f"Unknown task kind: {kind}")

    return {
        "filename": filename,
        "logical_key": task["logical_key"],
        "entry": _make_entry(task, tmpl_path),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "skipped": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile P2 single-layer fused AOT overlay for DeepSeek-V4.1-Flash.")
    parser.add_argument("--out", required=True, help="Output directory for P2 overlay .axmodels and manifest entries.")
    parser.add_argument("--base-manifest", default=None, help="Optional base P1.1b manifest JSON to merge into.")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel compiler worker processes.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict] = []
    for rows in (1, 6, 8, 16, 32, 64):
        for layer, mtag, carry in ATTN_MODES_ALL:
            for rank in range(4):
                kname = f"layer_fused_carry_r{rank}" if carry else f"layer_fused_r{rank}"
                fn = f"layer_fused_{'carry_' if carry else ''}{mtag}_t{rows}_r{rank}.axmodel"
                lkey = f"k={kname}|prec=native|T={rows}|mode={mtag}|ctx=4096|slab=256"
                tasks.append({
                    "kind": "layer_fused", "rows": rows, "layer": layer, "carry": carry, "rank": rank,
                    "filename": fn, "logical_key": lkey, "out_dir": str(out_dir),
                    "neulink_fused": True, "parity": "both", "sym_slot": "both",
                })
    for rank in range(4):
        tasks.append({
            "kind": "mtp_layer_fused", "rows": 5, "rank": rank,
            "filename": f"mtp_layer_fused_t5_r{rank}.axmodel",
            "logical_key": f"k=mtp_layer_fused_r{rank}|prec=native|T=5",
            "out_dir": str(out_dir),
            "neulink_fused": True, "parity": "both", "sym_slot": "both",
        })
    for rows in (1, 6):
        for parity in ("even", "odd"):
            for rank in range(4):
                tasks.append({
                    "kind": "neulink_add", "rows": rows, "rank": rank, "parity": parity,
                    "filename": f"neulink_add_{parity}_t{rows}_r{rank}.axmodel",
                    "logical_key": f"k=neulink_add_{parity}_r{rank}|prec=bf16|T={rows}",
                    "out_dir": str(out_dir),
                    "neulink_fused": True, "parity": parity, "sym_slot": "attn" if parity == "even" else "moe",
                })
    for rows in (1, 6):
        for rank in range(4):
            tasks.append({
                "kind": "lm_head_mxfp8", "rows": rows, "rank": rank,
                "filename": f"lm_head_fused_mxfp8_t{rows}_r{rank}.axmodel",
                "logical_key": f"k=lm_head_fused_mxfp8_r{rank}|prec=mxfp8|T={rows}",
                "out_dir": str(out_dir), "neulink_fused": False,
            })
        tasks.append({
            "kind": "main_proj", "rows": rows, "rank": 0,
            "filename": f"dspark_main_proj_t{rows}.axmodel",
            "logical_key": f"k=dspark_main_proj|prec=native|T={rows}",
            "out_dir": str(out_dir), "neulink_fused": False,
        })
    for n_seqs, rows, ftag, ltag in (
        (4, 20, "mtp_batched_layer_fused_t20", "mtp_batched_layer_fused"),
        (8, 40, "mtp_batched8_layer_fused_t40", "mtp_batched8_layer_fused"),
    ):
        for rank in range(4):
            tasks.append({
                "kind": "mtp_batched_layer_fused", "n_seqs": n_seqs, "rows": rows, "rank": rank,
                "filename": f"{ftag}_r{rank}.axmodel",
                "logical_key": f"k={ltag}_r{rank}|prec=native|T={rows}",
                "out_dir": str(out_dir),
                "neulink_fused": True, "parity": "both", "sym_slot": "both",
            })
    for rows in (5, 20, 40):
        for mxfp8, tag, ktag in ((True, "mxfp8", "mtp_head_mxfp8"), (False, "fused_bf16", "mtp_head_fused")):
            tasks.append({
                "kind": "mtp_head", "rows": rows, "rank": 0, "mxfp8": mxfp8,
                "filename": f"mtp_head_{tag}_t{rows}.axmodel",
                "logical_key": f"k={ktag}_r0|prec={'mxfp8' if mxfp8 else 'bf16'}|T={rows}",
                "out_dir": str(out_dir), "neulink_fused": False,
            })

    t_all = time.perf_counter()
    entries: dict[str, dict] = {}
    ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(compile_one, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            res = fut.result()
            entries[res["logical_key"]] = res["entry"]
            if t["kind"] == "mtp_head":
                for rr in range(1, 4):
                    entries[res["logical_key"].replace("_r0|", f"_r{rr}|")] = res["entry"]
            ok += 1
            if ok % 10 == 0 or ok == len(tasks):
                print(
                    f"[{ok}/{len(tasks)}] PASS {res['filename']} ({res['elapsed_s']}s, wall={time.perf_counter()-t_all:.0f}s)",
                    flush=True,
                )

    (out_dir / "p3_overlay_entries.json").write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    if args.base_manifest:
        base = json.loads(Path(args.base_manifest).read_text())
        base["entries"].update(entries)
        merged_path = out_dir / "aot_manifest_p3_fused_4k.json"
        merged_path.write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
        print(f"Merged manifest -> {merged_path} ({len(base['entries'])} entries)", flush=True)


if __name__ == "__main__":
    main()
