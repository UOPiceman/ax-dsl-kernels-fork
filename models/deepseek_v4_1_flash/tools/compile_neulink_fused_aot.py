#!/usr/bin/env python3
"""P1.1b Full 4K Fused NeuLink AOT Compiler + Zero-Python C++ SET_IMM Patcher Verifier.

Compiles 184 AX8860 NeuLink .axmodel templates + 36-site SET_IMM patch tables into
`<output_dir>/cache_aot_p1_fused_4k/`:
  1. Fused TP=4 `attention_batched_opt` (even, ctx=4096, slab=256, r0..r3):
     T in {8, 16, 32, 64} x 6 modes (swa_L00, full_L02, reuse_L03, publish_L20,
     reuse_L21, reindex_L32) x 4 ranks = 96 models.
  2. Fused TP=4 `attention_batched_opt_carry` (full_L02, even, ctx=4096, slab=256, r0..r3):
     T in {8, 16, 32, 64} x 4 ranks = 16 models.
  3. Fused EP=4 `moe_opt` (odd, r0..r3):
     T in {8, 16, 32, 64} x 4 ranks = 16 models.
  4. Standalone `neulink_add` (even & odd, r0..r3):
     T in {8, 16, 32, 64, 128, 256, 2048} x 2 parities x 4 ranks = 56 models.

Total: 184 models. Every model is compiled with `install_multiblock_trailing_neulink_hook()`
+ `_hoist_all_compute_deps_to_neulink_entry(mcg)` (`assert not leftover`), and verified
for `addr_mode == 0`, `peak_gprs <= 128`, 36 SET_IMM patch sites, and 100% C++
`patch_axmodel` byte-for-byte identity vs direct Python `bind_neulink_addresses`.

Zero modifications to upstream `npu-codebase`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_NPU_ROOT = Path(os.environ.get("NPU_CODEBASE_DIR", str(_REPO_ROOT.parent / "npu-codebase")))
BASE_DIR = Path(os.environ.get("AX_FUSED_OUT_DIR", str(_REPO_ROOT / "models/deepseek_v4_1_flash/output/neulink_fused_aot")))
STAGE1_DIR = Path(os.environ.get("AX_FUSED_STAGE_DIR", str(BASE_DIR / "stage")))
PATCH_AXMODEL_BIN = Path(os.environ.get("AX_PATCH_AXMODEL_BIN", str(STAGE1_DIR / "patch_axmodel")))
CMODEL_OUT_OF_TREE = Path(os.environ.get("AX_CMODEL_SO", str(STAGE1_DIR / "ax8860_cmodel.so")))
DEFAULT_TMPDIR = Path(os.environ.get("TMPDIR", tempfile.gettempdir()))

for _p in (
    str(Path(__file__).resolve().parent),
    str(_NPU_ROOT / "axnn"),
    str(_NPU_ROOT / "ax-kernels"),
    str(_REPO_ROOT),
):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

# Workaround for upstream flatbuffers 25.9.23 Builder.WriteVtable bug (missing objectSize in vtKey)
import flatbuffers.builder as _fb_builder_mod  # noqa: E402
from fix_dotneu_vtable import _fixed_WriteVtable as _fb_fixed_write_vtable  # noqa: E402
_fb_builder_mod.Builder.WriteVtable = _fb_fixed_write_vtable

import torch
import axnn.dsl as ax
from axnn.backend import BACKEND
from axnn.backend.ax8860.instructions import (
    AddType,
    InstructionNeulink,
    InstructionType,
    Instruction_fields_add_neulink,
)
from axnn.backend.base import GenOption, IOType, MemoryType, NPUCore
from axnn.dsl.device_npu.neulink import bind_neulink_addresses
from axnn.dsl.dtype import signal_dtype
from axnn.dsl.util import DslTensor

from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import (
    ALL_SIG_NAMES,
    CHIP_NUM,
    make_attn_tp4_fused,
    make_moe_ep4_fused,
    make_standalone_neulink_add,
)
from models.deepseek_v4_1_flash.tools.precompile_all_opt_axmodels import (
    _make_attn_weights,
    _make_moe_weights,
    _patch_dynamic_ld_compat,
)

ATTN_MODES = (
    (0, "swa_L00", False),
    (2, "full_L02", False),
    (2, "full_L02", True),
    (3, "reuse_L03", False),
    (20, "publish_L20", False),
    (21, "reuse_L21", False),
    (32, "reindex_L32", False),
)

FUSED_ROWS = (8, 16, 32, 64)
STANDALONE_ROWS = (8, 16, 32, 64, 128, 256, 2048)


def patch_cmodel_so() -> None:
    """Load the out-of-tree multi-chip ax8860_cmodel.so without modifying npu-codebase."""
    from axnn.backend.ax8860 import helper

    if CMODEL_OUT_OF_TREE.exists():
        helper.cmodel_so = CMODEL_OUT_OF_TREE
        helper.lib = helper.ffi.dlopen(str(CMODEL_OUT_OF_TREE))


def install_multiblock_trailing_neulink_hook() -> None:
    """Out-of-tree runtime hook (zero edits to `npu-codebase`) enabling AX8860 NeuLink fusion
    in the unconditional top-level trailing BODY of a multi-block compute kernel, plus
    hoisting ALL compute->NeuLink dependencies to the entry task of each NeuLink subchannel.
    """
    from axnn.backend import base as _base
    from axnn.backend.ax8860 import assembler as _asm_mod
    from axnn.backend.ax8860 import program_transformation as _pt_mod
    from axnn.backend.ax8860 import spec as _spec
    from axnn.backend.ax8860 import backend_types as _bt

    if getattr(_pt_mod.transform, "_p1_1b_multiblock_hook", False):
        return

    _orig_transform = _pt_mod.transform
    _orig_multicore_dep_analysis = _asm_mod.multicore_dep_analysis

    def _hoist_all_compute_deps_to_neulink_entry(mcg):
        if _base.NPUCore.NEULINK not in mcg.progs:
            return
        nl_prog = mcg.progs[_base.NPUCore.NEULINK]
        for proc in nl_prog.procs:
            if not proc.tasks:
                continue
            entry = proc.tasks[0]
            existing = set(entry.extra_deps)
            for t in proc.tasks[1:]:
                to_move = [
                    (dc, dl) for (dc, dl) in t.extra_deps if _base.NPUCore(dc) != _base.NPUCore.NEULINK
                ]
                for dc, dl in to_move:
                    mcg.task_del_dep(_base.NPUCore.NEULINK, t.label, _base.NPUCore(dc), dl)
                    if (dc, dl) not in existing:
                        mcg.task_add_dep(_base.NPUCore.NEULINK, entry.label, None, _base.NPUCore(dc), dl, None)
                        existing.add((dc, dl))
            # Hard compile-time invariant: zero compute->NeuLink deps remain after entry task!
            for t in proc.tasks[1:]:
                leftover = [
                    (dc, dl) for (dc, dl) in t.extra_deps if _base.NPUCore(dc) != _base.NPUCore.NEULINK
                ]
                assert not leftover, f"Leftover compute->NeuLink deps on {t.label}: {leftover}"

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
                    for core, program in mcg.progs.items()
                    if core == _base.NPUCore.NEULINK
                    for proc in program.procs
                    for task in proc.tasks
                }
                if len(communication_blocks) != 1:
                    raise NotImplementedError(
                        f"NeuLink communication tasks require one BODY, got {communication_blocks}"
                    )
                comm_block = next(iter(communication_blocks))
                for core, program in mcg.progs.items():
                    if core == _base.NPUCore.NEULINK or not any(proc.tasks for proc in program.procs):
                        continue
                    bg = block_graphs.get(core)
                    if bg is None:
                        raise NotImplementedError(f"Missing BlockGraph for {core}")
                    is_unconditional_root_body = any(
                        b.name == comm_block and b.block_type == _base.BlockType.BODY for b in bg.roots
                    )
                    if not is_unconditional_root_body:
                        raise NotImplementedError(
                            f"NeuLink block {comm_block!r} is not an unconditional top-level BODY on {core.name}"
                        )
                # Verify every compute <-> NeuLink edge stays strictly within `comm_block`.
                for proc in mcg.progs[_base.NPUCore.NEULINK].procs:
                    for nl_task in proc.tasks:
                        for dep_core_id, dep_label in nl_task.extra_deps:
                            dep_core = _base.NPUCore(dep_core_id)
                            if dep_core != _base.NPUCore.NEULINK:
                                dep_blk = mcg.tasks[dep_core][dep_label].block
                                if dep_blk != comm_block:
                                    raise NotImplementedError(
                                        f"NeuLink task {nl_task.label} depends on {dep_core.name}::{dep_label} "
                                        f"in block {dep_blk!r} != {comm_block!r}"
                                    )
                for core, program in mcg.progs.items():
                    if core == _base.NPUCore.NEULINK:
                        continue
                    for proc in program.procs:
                        for t in proc.tasks:
                            for dep_core_id, dep_label in t.extra_deps:
                                if _base.NPUCore(dep_core_id) == _base.NPUCore.NEULINK and t.block != comm_block:
                                    raise NotImplementedError(
                                        f"Compute task {core.name}::{t.label} in {t.block!r} depends on NeuLink"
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
                        for task in proc.tasks:
                            for dep_label in task.dependencies:
                                dep_task = mcg.tasks[core][dep_label]
                                assert dep_task.block == task.block

                if len(mcg.progs) > 1:
                    _pt_mod.eliminate_useless_global_dep(mcg)
                    preliminary_estimation = _pt_mod.estimation.multicore_task_estimation(mcg)
                    if opt.enable_global_producer_sync_merge:
                        _pt_mod.merge_global_producer_sync(
                            mcg, preliminary_estimation, opt.producer_sync_merge_threshold
                        )
                    if opt.enable_global_consumer_sync_merge:
                        _pt_mod.merge_global_consumer_sync(mcg, preliminary_estimation)
                    _pt_mod.transform_non_relay_task_global_dep(mcg)
                _hoist_all_compute_deps_to_neulink_entry(mcg)
                return res
        res = _orig_transform(mcg, opt, block_graphs, relative_addr_spaces)
        _hoist_all_compute_deps_to_neulink_entry(mcg)
        return res

    def _patched_multicore_dep_analysis(mcg, runtime_data_spec, external_label_mapping=None, print_sync_table=False):
        sync_info, global_reg_base = _orig_multicore_dep_analysis(
            mcg,
            runtime_data_spec,
            external_label_mapping=external_label_mapping,
            print_sync_table=print_sync_table,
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
            if core == _base.NPUCore.NEULINK:
                continue
            for proc in prog.procs:
                for task in proc.tasks:
                    consumers = mcg.global_p2c[core].get(task.label, [])
                    if not consumers:
                        continue
                    has_nl_consumer = any(c_core == _base.NPUCore.NEULINK for c_core, _ in consumers)
                    if not has_nl_consumer:
                        continue
                    has_compute_consumer = any(c_core != _base.NPUCore.NEULINK for c_core, _ in consumers)
                    if has_compute_consumer:
                        raise NotImplementedError(
                            f"Task {core.name}::{task.label} has both compute and NeuLink global consumers"
                        )
                    old_syncs = sync_info[core][task.label].global_sync
                    new_syncs = []
                    for s in old_syncs:
                        assert next_reg < _spec.USER_SIGNAL_BASE, (
                            f"Dedicated NeuLink handover global_sm reg {next_reg} >= {_spec.USER_SIGNAL_BASE}"
                        )
                        new_syncs.append(
                            _bt.SyncInfo(
                                _bt.SyncGroup.GLOBAL,
                                next_reg,
                                1,
                                addr_base=s.addr_base,
                                generation_block=None,
                                updater=s.updater,
                            )
                        )
                        next_reg += 1
                    sync_info[core][task.label].global_sync = new_syncs
        return sync_info, next_reg

    _patched_transform._p1_1b_multiblock_hook = True
    _pt_mod.transform = _patched_transform
    _asm_mod.multicore_dep_analysis = _patched_multicore_dep_analysis


def _make_mxfp8(shape, dev: str = "cpu", scale_byte: int = 120):
    w = torch.zeros(shape, dtype=torch.float8_e4m3fn, device=dev)
    s_shape = (*shape[:-1], shape[-1] // 32)
    s = torch.full(s_shape, scale_byte, dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu)
    return w, s


def make_attn_tp4_weights_native(layer: int, dev: str = "cpu") -> dict:
    """Native MXFP8 TP=4 Attention weights matching `compile_attn_tp4_all.py` & `dsv41_engine.cpp`."""
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer

    desc = describe_layer(layer)
    w = _make_attn_weights(layer, dev, prefill_2d=False, precision="native")
    w["sink"] = torch.zeros(16, dtype=torch.float32, device=dev)
    w["woa"], w["soa"] = _make_mxfp8((2048, 4096), dev)
    if desc.mode == "swa":
        w["wqb"], w["sqb"] = _make_mxfp8((8192, 1280), dev)
        w["wob"], w["sob"] = _make_mxfp8((5120, 2048), dev)
    else:
        w["wqb"], w["sqb"] = _make_mxfp8((4, 8192, 320), dev)
        w["wob"], w["sob"] = _make_mxfp8((4, 5120, 512), dev)
    return w


def make_signal_descriptors() -> dict[str, DslTensor]:
    return {
        name: DslTensor(name=name, shape=(1,), dtype=signal_dtype, memory_type=MemoryType.SIGNAL)
        for name in ALL_SIG_NAMES
    }


def make_attn_call_kwargs(
    rows: int,
    *,
    layer: int,
    carry: bool,
    rank: int,
    with_signals: bool = True,
) -> dict:
    """Exact kwargs for TP=4 `attention_batched_opt` / `_carry` matching `compile_attn_tp4_all.py` (4K)."""
    from ax_kernels.deepseek_v4_1_flash_c4.workload import describe_layer

    desc = describe_layer(layer)
    mode = desc.mode
    ratio = desc.ratio
    # Exact match to dsv41_kv_pool_capacity(context_len=4096, max_bucket=256, ratio):
    #   ratio=2 -> next_pow2((4096+256)/2) = 4096
    #   ratio=1 -> next_pow2((4096+256)/1) = 8192
    cap_per_seq = 4096 if ratio == 2 else 8192
    max_slots = 8
    swa_cap = max_slots * 256 + 1
    main_cap = max_slots * cap_per_seq + 1
    n_pairs = rows if (carry and ratio == 2) else max(1, rows // max(1, ratio))

    aw = make_attn_tp4_weights_native(layer, "cpu")
    kw = {
        **aw,
        "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
        "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "positions": torch.arange(rows, dtype=torch.int32),
        "cos": torch.ones((rows, 32), dtype=torch.float32),
        "sin": torch.zeros((rows, 32), dtype=torch.float32),
        "swa_base": torch.zeros((rows,), dtype=torch.int32),
        "swa_write_dest": torch.arange(rows, dtype=torch.int32),
        "main_base": torch.zeros((rows,), dtype=torch.int32),
        "pair_a_idx": torch.zeros((n_pairs,), dtype=torch.int32),
        "pair_b_idx": torch.zeros((n_pairs,), dtype=torch.int32),
        "main_write_dest": torch.zeros((n_pairs,), dtype=torch.int32),
        "ccos": torch.ones((n_pairs, 32), dtype=torch.float32),
        "csin": torch.zeros((n_pairs, 32), dtype=torch.float32),
        "swa": torch.zeros((swa_cap, 512), dtype=torch.float8_e4m3fn),
        "swa_scale": torch.full((swa_cap, 16), 120, dtype=torch.uint8),
        "main": torch.zeros((main_cap, 256), dtype=torch.uint8) if mode != "swa" else None,
        "main_scale": (
            torch.full((main_cap, 32), 120, dtype=torch.uint8).view(torch.float8_e4m3fn)
            if mode != "swa"
            else None
        ),
        "index": torch.zeros((main_cap, 64), dtype=torch.uint8) if mode != "swa" else None,
        "index_scale": torch.full((main_cap, 4), 120, dtype=torch.uint8) if mode != "swa" else None,
        "selected": torch.zeros((rows, 512), dtype=torch.int32) if mode != "swa" else None,
        "blocks": torch.zeros((rows, 2048), dtype=torch.int32) if mode in ("publish", "reindex") else None,
        "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
        "post": torch.empty((rows, 4), dtype=torch.float32),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
        "next_pre": torch.empty((rows, 4), dtype=torch.float32),
        "mode": mode,
        "ratio": ratio,
        "cap_per_seq": cap_per_seq,
        "valid_lengths": torch.ones((rows,), dtype=torch.int32) if mode != "swa" else None,
        "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
        "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
        "carry_pool": torch.zeros((max_slots, 2, 512), dtype=torch.float32) if (carry and mode == "full") else None,
        "verify_carry": torch.empty((rows, 2, 512), dtype=torch.float32) if (carry and mode == "full") else None,
        "opt_prefetch_proj": True,
        "opt_proj_slab": 256,
    }
    if with_signals:
        kw.update(make_signal_descriptors())
        kw["chip_id"] = rank
    return kw


def make_moe_call_kwargs(rows: int, *, rank: int, with_signals: bool = True) -> dict:
    """Exact kwargs for EP=4 `moe_opt` (native MXFP4 routed / MXFP8 shared / BF16 router)."""
    mw, _ = _make_moe_weights("cpu", n_hot=0, rows=rows, precision="native")
    kw = {
        **mw,
        "partial": torch.empty((rows, 5120), dtype=torch.bfloat16),
        "post": torch.empty((rows, 4), dtype=torch.float32),
        "comb": torch.empty((rows, 4, 4), dtype=torch.float32),
        "residual": torch.zeros((rows, 4, 5120), dtype=torch.bfloat16),
        "incoming_pre": torch.zeros((rows, 4), dtype=torch.float32),
        "valid": torch.ones((rows,), dtype=torch.uint8),
        "next_pre": torch.empty((rows, 4), dtype=torch.float32),
        "rank": rank,
        "prev_branch": torch.zeros((rows, 5120), dtype=torch.bfloat16),
        "prev_post": torch.zeros((rows, 4), dtype=torch.float32),
        "prev_comb": torch.zeros((rows, 4, 4), dtype=torch.float32),
        "residual_out": torch.empty((rows, 4, 5120), dtype=torch.bfloat16),
        "opt_k_prefetch_routed": False,
        "opt_tiled_mhc": False,
    }
    if rows >= 16:
        kw["tmp_x"] = torch.empty((rows, 5120), dtype=torch.bfloat16)
    if with_signals:
        kw.update(make_signal_descriptors())
        kw["chip_id"] = rank
    return kw


def inspect_neulink_metrics(assembled, *, check_barrier: bool) -> dict:
    """Extract NeuLink directory, GPR budget, subchannel entrypoints, and NPU->NeuLink barrier check."""
    nl = assembled.neulink_assembled_model
    d = nl.address_directory
    ch0 = nl.neulink_info[NPUCore.NEULINK].ch_infos[0]

    max_gpr = -1
    local_reset_syncs = 0
    remote_syncs = 0
    local_waits = 0
    for w in ch0.mcode:
        inst = InstructionNeulink(uint64=int(w))
        op = inst.fields.type
        if op == InstructionType.MV.value:
            max_gpr = max(max_gpr, inst.fields_move.gpr_idx_start + 1)
        elif op == InstructionType.SYNC.value:
            max_gpr = max(max_gpr, inst.fields_sync.addr_base_gpr_idx + 1)
            if inst.fields_sync.sync_type == 0:
                if inst.fields_sync.c2c_en == 0 and inst.fields_sync.value == 0:
                    local_reset_syncs += 1
                elif inst.fields_sync.c2c_en == 1:
                    remote_syncs += 1
            else:
                local_waits += 1
        elif op == InstructionType.ADD.value:
            max_gpr = max(max_gpr, inst.fields_add.gpr_x_idx, inst.fields_add.gpr_y_idx)
        elif op == InstructionType.LDM.value:
            max_gpr = max(max_gpr, inst.fields_loadm.base_gpr_idx + 1, inst.fields_loadm.gpr_idx_start)

    barrier_verified = {}
    if check_barrier:
        sys_gpr = d.system_entry.index * 2 if d.system_entry is not None else -1
        for sc, ep in sorted(ch0.ch_entrypoint.items()):
            off = ep.offset // 8
            words = ch0.mcode[off : off + ep.count]
            first_remote_idx = None
            sys_waits_before_remote = 0
            mv_before_remote = 0
            for idx, w in enumerate(words):
                inst = InstructionNeulink(uint64=int(w))
                op = inst.fields.type
                if op == InstructionType.SYNC.value and inst.fields_sync.sync_type == 0 and inst.fields_sync.c2c_en == 1:
                    first_remote_idx = idx
                    break
                if (
                    op == InstructionType.SYNC.value
                    and inst.fields_sync.sync_type == 1
                    and inst.fields_sync.addr_base_gpr_idx == sys_gpr
                ):
                    sys_waits_before_remote += 1
                if op == InstructionType.MV.value:
                    mv_before_remote += 1
            barrier_verified[int(sc)] = {
                "first_remote_sync_word_idx": first_remote_idx,
                "npu_sys_waits_before_first_remote_sync": sys_waits_before_remote,
                "anchor_mv_before_first_remote_sync": mv_before_remote,
            }

    sym_ddr = [e.name for e in d.entries if e.is_symmetric and e.memory_type == MemoryType.DDR]
    sym_sig = [e.name for e in d.entries if e.is_symmetric and e.memory_type == MemoryType.SIGNAL]

    return {
        "addr_mode": int(d.addr_mode),
        "directory_entries": int(d.entry_count),
        "resident_gprs": int(d.entry_count * 2),
        "max_gpr_idx_used": int(max_gpr),
        "peak_gprs_used": int(max_gpr + 1),
        "symmetric_ddr_buffers": sym_ddr,
        "symmetric_signals": sym_sig,
        "local_reset_sync_count": local_reset_syncs,
        "remote_sync_update_count": remote_syncs,
        "local_sync_wait_count": local_waits,
        "mcode_words_before_bind": int(len(ch0.mcode)),
        "subchannels": {
            int(sc): {"offset": int(ep.offset), "count": int(ep.count)}
            for sc, ep in sorted(ch0.ch_entrypoint.items())
        },
        "npu_to_neulink_barrier": barrier_verified,
    }


def _clone_assembled_for_bind(asm):
    """Lightweight clone of AssembledModel isolating only fields mutated by bind_neulink_addresses & wrap."""
    a = copy.copy(asm)
    a.addr_space_specs = {k: copy.copy(v) for k, v in asm.addr_space_specs.items()}
    if a.version == 0:
        a.npu_core_info = dict(asm.npu_core_info)
        c0 = copy.copy(asm.npu_core_info[NPUCore.CORE0])
        c0.io_specs = {k: copy.copy(v) for k, v in c0.io_specs.items()}
        c0.buffers = dict(c0.buffers)
        a.npu_core_info[NPUCore.CORE0] = c0
    else:
        a.common_io_specs = {k: copy.copy(v) for k, v in asm.common_io_specs.items()}
        a.common_buffers = dict(asm.common_buffers)
    if hasattr(asm, "distributed_info") and asm.distributed_info is not None:
        a.distributed_info = copy.deepcopy(asm.distributed_info)
    if getattr(asm, "neulink_assembled_model", None) is not None:
        nl = copy.copy(asm.neulink_assembled_model)
        nl.addr_space_specs = {k: copy.copy(v) for k, v in nl.addr_space_specs.items()}
        nl.runtime_data_spec = copy.copy(nl.runtime_data_spec)
        nl.runtime_data_spec.dma_bases_index = dict(nl.runtime_data_spec.dma_bases_index)
        nl.distributed_info = copy.deepcopy(nl.distributed_info)
        new_nl_info = {}
        for core_k, info_v in nl.neulink_info.items():
            iv = copy.copy(info_v)
            new_chs = []
            for ch in iv.ch_infos:
                c = copy.copy(ch)
                c.mcode = ch.mcode.copy()
                c.ch_entrypoint = dict(ch.ch_entrypoint)
                c.io_specs = dict(ch.io_specs)
                new_chs.append(c)
            iv.ch_infos = new_chs
            new_nl_info[core_k] = iv
        nl.neulink_info = new_nl_info
        a.neulink_assembled_model = nl
    return a


def _finalize_and_wrap_axmodel(assembled, backend, addresses: dict, out_path: Path) -> tuple[int, dict]:
    """Bind resident NeuLink addresses and wrap into .axmodel identically to _NeuLinkSession._load."""
    from axnn.yamain.neu_wrapper import wrap

    neulink = assembled.neulink_assembled_model
    signal_names = [
        entry.name
        for entry in neulink.address_directory.entries
        if entry.is_symmetric and entry.memory_type == MemoryType.SIGNAL
    ]
    bound_count = bind_neulink_addresses(assembled, addresses)
    for name in signal_names:
        assembled.io_specs[name].size = 4
        assembled.addr_space_specs[name].size = 4
        assembled.addr_space_specs[name].memory_type = MemoryType.DDR
        assembled.buffers[name] = bytes(4)
    for name, spec in assembled.io_specs.items():
        if name.endswith("_offset"):
            assembled.buffers[name] = bytes(spec.size)

    runtime_io = {
        name: {"type": spec.type.name, "size_bytes": int(spec.size)}
        for name, spec in sorted(assembled.io_specs.items())
        if name not in assembled.buffers and spec.type in (IOType.INPUT, IOType.OUTPUT)
    }
    wrap(backend.serialize(assembled, GenOption()), BACKEND.AX8860, out_path)
    return bound_count, runtime_io


def _build_addresses_for_directory(directory, *, sentinel: bool, rank: int) -> dict[tuple[str, int], int]:
    addrs = {}
    slot_seq = 0
    for entry in directory.entries:
        if entry == directory.system_entry:
            continue
        for col in range(directory.count(entry)):
            peer = col if entry.is_symmetric else directory.local_rank
            key = (entry.name, peer)
            if sentinel:
                lo32 = 0x5A00003C | ((slot_seq & 0xFFFF) << 8)
                hi32 = 0xA50000C3 | ((slot_seq & 0xFFFF) << 8)
                addrs[key] = (hi32 << 32) | lo32
            else:
                if entry.memory_type == MemoryType.DDR:
                    base_pa = 0x40_0000_0000 + peer * 0x1_0000_0000 + rank * 0x0010_0000 + slot_seq * 0x40000
                    addrs[key] = base_pa // 32
                elif entry.memory_type == MemoryType.SIGNAL:
                    sig_idx = ALL_SIG_NAMES.index(entry.name) if entry.name in ALL_SIG_NAMES else slot_seq
                    if peer == directory.local_rank:
                        addrs[key] = 128 + sig_idx
                    else:
                        addrs[key] = 0x48_0000_0000 + peer * 0x1_0000_0000 + (128 + sig_idx) * 4
            slot_seq += 1
    return addrs


def _find_all_subbytes(haystack: bytes, needle: bytes) -> list[int]:
    offsets = []
    start = 0
    while True:
        pos = haystack.find(needle, start)
        if pos == -1:
            break
        offsets.append(pos)
        start = pos + 1
    return offsets


def compile_and_verify_one(task: dict) -> dict:
    """Compile one fused/standalone NeuLink kernel, verify invariants + C++ SET_IMM byte-identity."""
    t0 = time.perf_counter()
    os.environ["TMPDIR"] = str(DEFAULT_TMPDIR)
    _patch_dynamic_ld_compat()
    patch_cmodel_so()
    install_multiblock_trailing_neulink_hook()

    kind = task["kind"]
    rows = int(task["rows"])
    rank = int(task["rank"])
    parity = task["parity"]
    filename = task["filename"]
    logical_key = task["logical_key"]
    sym_slot = task["sym_slot"]
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_rows = task.get("chunk_rows")

    tmpl_path = out_dir / filename
    patch_table_path = out_dir / f"{filename}.patch_table.txt"

    with tempfile.TemporaryDirectory(dir=str(DEFAULT_TMPDIR), prefix=f"p1_1b_{kind}_r{rank}_T{rows}_") as tmp_s:
        tmp_dir = Path(tmp_s)
        dump_dir = tmp_dir / "dump"
        dump_dir.mkdir(parents=True, exist_ok=True)

        ax.init(chip_num=CHIP_NUM, rank_id=rank)
        if kind == "attn":
            layer = int(task["layer"])
            carry = bool(task["carry"])
            kernel = make_attn_tp4_fused(ax.RunMode.BRUN, dump_dir, parity=parity)
            kw = make_attn_call_kwargs(rows, layer=layer, carry=carry, rank=rank, with_signals=True)
            kernel[4, 4]
            asm_orig, backend = kernel._compile_neulink_brun((), kw)
            expected_sym_ddr = ["partial"]
            check_barrier = True
        elif kind == "moe":
            kernel = make_moe_ep4_fused(ax.RunMode.BRUN, dump_dir, parity=parity)
            kw = make_moe_call_kwargs(rows, rank=rank, with_signals=True)
            kernel[4, 4]
            asm_orig, backend = kernel._compile_neulink_brun((), kw)
            expected_sym_ddr = ["partial"]
            check_barrier = True
        elif kind == "neulink_add":
            kernel = make_standalone_neulink_add(ax.RunMode.BRUN, dump_dir, parity=parity, chunk_rows=chunk_rows)
            buf = torch.zeros((rows, 5120), dtype=torch.bfloat16)
            sigs = [
                DslTensor(name=name, shape=(1,), dtype=signal_dtype, memory_type=MemoryType.SIGNAL)
                for name in ALL_SIG_NAMES
            ]
            local_in = torch.arange(16, dtype=torch.int32).reshape(1, -1)
            local_out = torch.zeros_like(local_in)
            kernel[1]
            asm_orig, backend = kernel._compile_neulink_brun((buf, *sigs, rank, local_in, local_out), {})
            expected_sym_ddr = ["buffer"]
            check_barrier = False
        else:
            raise ValueError(f"Unknown kind: {kind}")

        nl_metrics = inspect_neulink_metrics(asm_orig, check_barrier=check_barrier)
        assert nl_metrics["addr_mode"] == 0, f"{filename}: addr_mode={nl_metrics['addr_mode']} != 0"
        assert nl_metrics["peak_gprs_used"] <= 128, f"{filename}: peak_gprs={nl_metrics['peak_gprs_used']} > 128"
        assert nl_metrics["symmetric_ddr_buffers"] == expected_sym_ddr, (
            f"{filename}: expected sym DDR {expected_sym_ddr}, got {nl_metrics['symmetric_ddr_buffers']}"
        )
        assert len(nl_metrics["symmetric_signals"]) == 8, f"{filename}: expected 8 symmetric signals"
        assert nl_metrics["local_reset_sync_count"] == 4, (
            f"{filename}: expected 4 local reset syncs, got {nl_metrics['local_reset_sync_count']}"
        )
        if check_barrier:
            for sc, binfo in nl_metrics["npu_to_neulink_barrier"].items():
                assert binfo["npu_sys_waits_before_first_remote_sync"] >= 4, (
                    f"{filename} sc={sc}: NPU->NeuLink barrier missing! {binfo}"
                )
                assert binfo["anchor_mv_before_first_remote_sync"] >= 1, (
                    f"{filename} sc={sc}: anchor MV missing before first remote sync! {binfo}"
                )

        # Compute expected SET_IMM occurrences per directory pair from pre-bind NeuLink mcode.
        neulink = asm_orig.neulink_assembled_model
        directory = neulink.address_directory
        system_base = directory.system_entry
        slots = {
            entry.index + col: (entry.name, col if entry.is_symmetric else directory.local_rank)
            for entry in directory.entries
            for col in range(directory.count(entry))
        }
        expected_pair_counts: dict[int, int] = {}
        for ch in neulink.neulink_info[NPUCore.NEULINK].ch_infos:
            for _sc, ep in sorted(ch.ch_entrypoint.items()):
                off = ep.offset // 8
                orig_words = ch.mcode[off : off + ep.count]
                refs = set()
                for w in orig_words:
                    inst = InstructionNeulink(uint64=int(w))
                    op = inst.fields.type
                    if op == InstructionType.MV.value:
                        refs.add(inst.fields_move.gpr_idx_start // 2)
                    elif op == InstructionType.SYNC.value:
                        refs.add(inst.fields_sync.addr_base_gpr_idx // 2)
                if system_base is not None:
                    refs.discard(system_base.index)
                for pair in refs:
                    expected_pair_counts[pair] = expected_pair_counts.get(pair, 0) + 1

        sentinel_addrs = _build_addresses_for_directory(directory, sentinel=True, rank=rank)
        real_addrs = _build_addresses_for_directory(directory, sentinel=False, rank=rank)

        tmp_tmpl = tmp_dir / "template.axmodel"
        tmp_ref = tmp_dir / "reference.axmodel"
        tmp_patched = tmp_dir / "patched.axmodel"
        tmp_table = tmp_dir / "patch_table.txt"

        asm_tmpl = _clone_assembled_for_bind(asm_orig)
        bound_tmpl, runtime_io = _finalize_and_wrap_axmodel(asm_tmpl, backend, sentinel_addrs, tmp_tmpl)

        asm_ref = _clone_assembled_for_bind(asm_orig)
        bound_ref, _ = _finalize_and_wrap_axmodel(asm_ref, backend, real_addrs, tmp_ref)
        assert bound_tmpl == bound_ref

        tmpl_bytes = tmp_tmpl.read_bytes()
        ref_bytes = tmp_ref.read_bytes()
        assert len(tmpl_bytes) == len(ref_bytes), f"{filename}: size mismatch {len(tmpl_bytes)} vs {len(ref_bytes)}"

        patch_entries = []
        for pair in sorted(expected_pair_counts):
            res_name, peer = slots[pair]
            sent_val = sentinel_addrs[(res_name, peer)]
            real_val = real_addrs[(res_name, peer)]
            expected_occ = expected_pair_counts[pair]
            for is_hi, reg, sent_half, real_half in (
                (0, 2 * pair, sent_val & 0xFFFFFFFF, real_val & 0xFFFFFFFF),
                (1, 2 * pair + 1, (sent_val >> 32) & 0xFFFFFFFF, (real_val >> 32) & 0xFFFFFFFF),
            ):
                inst = InstructionNeulink(
                    fields_add=Instruction_fields_add_neulink(
                        type=InstructionType.ADD.value,
                        add_type=AddType.SET_IMM.value,
                        gpr_x_idx=reg,
                        imm=sent_half,
                    )
                )
                needle = struct.pack("<Q", int(inst.uint64))
                hits = _find_all_subbytes(tmpl_bytes, needle)
                assert len(hits) == expected_occ, (
                    f"{filename} pair={pair} ({res_name}, peer={peer}) reg={reg}: "
                    f"expected {expected_occ} hits, found {len(hits)}"
                )
                for word_offset in hits:
                    imm_offset = word_offset + 4
                    patch_entries.append((imm_offset, real_half, res_name, peer, reg, is_hi))

        assert len(patch_entries) == 36, f"{filename}: expected 36 SET_IMM patch sites, got {len(patch_entries)}"

        lines = [
            f"{off} 0x{val:08x} # {rname} peer={peer} gpr={reg} hi={is_hi}"
            for off, val, rname, peer, reg, is_hi in patch_entries
        ]
        table_text = "\n".join(lines) + "\n"
        tmp_table.write_text(table_text)

        # Verify zero-Python C++ patcher produces 100% byte-for-byte identical .axmodel!
        subprocess.check_call([str(PATCH_AXMODEL_BIN), str(tmp_tmpl), str(tmp_table), str(tmp_patched)])
        patched_bytes = tmp_patched.read_bytes()
        assert patched_bytes == ref_bytes, f"{filename}: C++ patched .axmodel differs from Python reference!"

        # Atomically move verified template + patch table to final output dir.
        shutil.copyfile(tmp_tmpl, tmpl_path)
        patch_table_path.write_text(table_text)

    return {
        "logical_key": logical_key,
        "filename": filename,
        "patch_table": f"{filename}.patch_table.txt",
        "kind": kind,
        "rows": rows,
        "rank": rank,
        "parity": parity,
        "sym_slot": sym_slot,
        "chunk_rows": chunk_rows,
        "bytes": len(tmpl_bytes),
        "sha256": hashlib.sha256(tmpl_bytes).hexdigest(),
        "bound_pairs": bound_ref,
        "set_imm_u32_patch_sites": len(patch_entries),
        "byte_identical": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "neulink": nl_metrics,
        "runtime_io": runtime_io,
    }


def build_smoke_tasks(out_dir: Path, t2048_chunk_rows: int | None) -> list[dict]:
    tasks = []
    # All 6 attention_batched_opt modes + carry at T=8, r0, even
    for layer, mname, carry in ATTN_MODES:
        role = "attention_batched_opt_carry" if carry else "attention_batched_opt"
        fn = (
            f"attn_batched_opt_carry_{mname}_t8_even_r0.axmodel"
            if carry
            else f"attn_batched_opt_{mname}_t8_even_r0.axmodel"
        )
        tasks.append(
            {
                "kind": "attn",
                "layer": layer,
                "mode_name": mname,
                "carry": carry,
                "rows": 8,
                "rank": 0,
                "parity": "even",
                "sym_slot": "attn",
                "filename": fn,
                "logical_key": f"k={role}_r0|prec=native|T=8|mode={mname}|ctx=4096|slab=256",
                "out_dir": str(out_dir),
            }
        )
    # MoE at T=8 and T=64 (verify T=64 works cleanly too)
    for rows in (8, 64):
        tasks.append(
            {
                "kind": "moe",
                "rows": rows,
                "rank": 0,
                "parity": "odd",
                "sym_slot": "moe",
                "filename": f"moe_opt_t{rows}_odd_r0.axmodel",
                "logical_key": f"k=moe_opt_r0|prec=native|T={rows}",
                "out_dir": str(out_dir),
            }
        )
    # Standalone neulink_add at T=8 and T=2048 (even & odd, r0)
    for rows in (8, 2048):
        for parity in ("even", "odd"):
            tasks.append(
                {
                    "kind": "neulink_add",
                    "rows": rows,
                    "rank": 0,
                    "parity": parity,
                    "sym_slot": "attn" if parity == "even" else "moe",
                    "filename": f"neulink_add_{parity}_t{rows}_r0.axmodel",
                    "logical_key": f"k=neulink_add_r0|parity={parity}|T={rows}",
                    "chunk_rows": t2048_chunk_rows if rows == 2048 else None,
                    "out_dir": str(out_dir),
                }
            )
    return tasks


def build_full_tasks(out_dir: Path, t2048_chunk_rows: int | None) -> list[dict]:
    tasks = []
    # 1 & 2. Fused TP=4 attention_batched_opt (96) + attention_batched_opt_carry (16) = 112 models
    for rows in FUSED_ROWS:
        for layer, mname, carry in ATTN_MODES:
            role = "attention_batched_opt_carry" if carry else "attention_batched_opt"
            for r in range(CHIP_NUM):
                fn = (
                    f"attn_batched_opt_carry_{mname}_t{rows}_even_r{r}.axmodel"
                    if carry
                    else f"attn_batched_opt_{mname}_t{rows}_even_r{r}.axmodel"
                )
                tasks.append(
                    {
                        "kind": "attn",
                        "layer": layer,
                        "mode_name": mname,
                        "carry": carry,
                        "rows": rows,
                        "rank": r,
                        "parity": "even",
                        "sym_slot": "attn",
                        "filename": fn,
                        "logical_key": f"k={role}_r{r}|prec=native|T={rows}|mode={mname}|ctx=4096|slab=256",
                        "out_dir": str(out_dir),
                    }
                )
    # 3. Fused EP=4 moe_opt (16 models)
    for rows in FUSED_ROWS:
        for r in range(CHIP_NUM):
            tasks.append(
                {
                    "kind": "moe",
                    "rows": rows,
                    "rank": r,
                    "parity": "odd",
                    "sym_slot": "moe",
                    "filename": f"moe_opt_t{rows}_odd_r{r}.axmodel",
                    "logical_key": f"k=moe_opt_r{r}|prec=native|T={rows}",
                    "out_dir": str(out_dir),
                }
            )
    # 4. Standalone neulink_add (56 models)
    for rows in STANDALONE_ROWS:
        for parity in ("even", "odd"):
            sym_slot = "attn" if parity == "even" else "moe"
            for r in range(CHIP_NUM):
                tasks.append(
                    {
                        "kind": "neulink_add",
                        "rows": rows,
                        "rank": r,
                        "parity": parity,
                        "sym_slot": sym_slot,
                        "filename": f"neulink_add_{parity}_t{rows}_r{r}.axmodel",
                        "logical_key": f"k=neulink_add_r{r}|parity={parity}|T={rows}",
                        "chunk_rows": t2048_chunk_rows if rows == 2048 else None,
                        "out_dir": str(out_dir),
                    }
                )
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "cache_aot_p1_fused_4k")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--t2048-chunk-rows", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir if args.mode == "full" else (BASE_DIR / "smoke_out")
    report_path = args.report or (
        BASE_DIR / ("p1_1b_smoke_report.json" if args.mode == "smoke" else "p1_1b_fused_report.json")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = (
        build_smoke_tasks(out_dir, args.t2048_chunk_rows)
        if args.mode == "smoke"
        else build_full_tasks(out_dir, args.t2048_chunk_rows)
    )

    existing_results = {}
    if args.skip_existing and report_path.exists():
        prev = json.loads(report_path.read_text())
        for item in prev.get("models", []):
            fn = item["filename"]
            if (out_dir / fn).is_file() and (out_dir / f"{fn}.patch_table.txt").is_file() and item.get("byte_identical"):
                existing_results[item["logical_key"]] = item

    pending = [t for t in tasks if t["logical_key"] not in existing_results]
    print(
        f"=== P1.1b [{args.mode.upper()}] total={len(tasks)} pending={len(pending)} "
        f"reused={len(existing_results)} workers={args.workers} out={out_dir} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    results = dict(existing_results)
    failures = []

    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(compile_and_verify_one, t): t for t in pending}
            done = 0
            for fut in as_completed(futs):
                t = futs[fut]
                done += 1
                try:
                    res = fut.result()
                    results[res["logical_key"]] = res
                    print(
                        f"[{done:03d}/{len(pending)}] PASS {res['filename']:52s} "
                        f"bytes={res['bytes']:>8d} addr_mode={res['neulink']['addr_mode']} "
                        f"gpr={res['neulink']['peak_gprs_used']:>3d} sites={res['set_imm_u32_patch_sites']} "
                        f"id={res['byte_identical']} ({res['elapsed_s']}s)",
                        flush=True,
                    )
                except Exception as exc:
                    failures.append({"logical_key": t["logical_key"], "filename": t["filename"], "error": repr(exc)})
                    print(f"[{done:03d}/{len(pending)}] FAIL {t['filename']}: {exc!r}", flush=True)

    ordered = [results[t["logical_key"]] for t in tasks if t["logical_key"] in results]
    report = {
        "mode": args.mode,
        "status": "PASS" if (not failures and len(ordered) == len(tasks)) else "FAIL",
        "total_tasks": len(tasks),
        "compiled_ok": len(ordered),
        "failed_count": len(failures),
        "all_byte_identical": all(r["byte_identical"] for r in ordered) if ordered else False,
        "all_addr_mode_0": all(r["neulink"]["addr_mode"] == 0 for r in ordered) if ordered else False,
        "all_36_sites": all(r["set_imm_u32_patch_sites"] == 36 for r in ordered) if ordered else False,
        "max_peak_gprs_used": max((r["neulink"]["peak_gprs_used"] for r in ordered), default=0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "failures": failures,
        "models": ordered,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"=== {report['status']} [{args.mode.upper()}] ok={report['compiled_ok']}/{report['total_tasks']} "
        f"max_gpr={report['max_peak_gprs_used']} elapsed={report['elapsed_s']}s report={report_path} ===",
        flush=True,
    )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
