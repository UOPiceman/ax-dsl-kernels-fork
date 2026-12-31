#!/usr/bin/env python3
"""Native NVFP4 Mega-Kernel AOT Compiler + Real C++ SET_IMM/SIG_IMM Parity Gate.

Compiles production AX8860 NeuLink Mega-Kernel template catalogs (`v4_116`, `v8_b16_140`,
`all_256`, `moe_v2_t4096`, `moe_v2_t8192`, `moe_v2_t16384`, `moe_v2_all`, `all_268`) from
isolated `models/deepseek_v4_1_flash/kernels/` with zero upstream modifications to `ax-kernels`.

Dataflow per template:
  Dual-sentinel compile (sig_base=0x5A10 vs 0x1010, configurable NMC guard)
    -> Audit invariants (swap_bytes==0, addr_mode==0, branch_ops==0, U32[2] KV / moe_partial ABI)
    -> Bind identical unique 64-bit sentinel addresses -> serialize & wrap both .axmodel blobs
    -> Extract SET_IMM sites (8B instruction match) + SIG_IMM sites (2B LE +0x4A00 byte diff)
    -> Cross-check SIG_IMM sites against NeuLink SYNC mcode & optional real C++ SHA-256 parity
    -> Emit <rel>.axmodel + <rel>.axmodel.patch_table.txt + flat manifest.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gc
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.deepseek_v4_1_flash.tools.mega_aot_specs import (  # noqa: E402
    ALLOWED_MEGA_RESOURCES,
    ARCH_PRIORITY,
    CATALOG_CHOICES,
    HIDDEN_DIM,
    NEULINK_SIG_SLOTS,
    TemplateSpec,
    _dsl_sigs,
    _make_empty_moe_weights,
    build_call_kwargs_and_kernel,
    build_moe_v2_catalog,
    build_template_catalog,
    build_v8_b16_catalog,
)

SIG_SENTINEL_HI = 0x5A10
SIG_SENTINEL_LO = 0x1010
SIG_SENTINEL_DIFF = SIG_SENTINEL_HI - SIG_SENTINEL_LO  # 0x4A00

LAST_COMPILE: dict[str, Any] = {}

__all__ = [
    "CATALOG_CHOICES",
    "HIDDEN_DIM",
    "LAST_COMPILE",
    "TemplateSpec",
    "_dsl_sigs",
    "_make_empty_moe_weights",
    "build_call_kwargs_and_kernel",
    "build_moe_v2_catalog",
    "build_template_catalog",
    "build_v8_b16_catalog",
    "compile_one_template_job",
    "install_compile_inspector",
    "write_flat_manifest",
]


def _record_neulink_audit(nl) -> None:
    if nl is None:
        return
    ad = getattr(nl, "address_directory", None)
    LAST_COMPILE["addr_mode"] = getattr(ad, "addr_mode", None)
    from axnn.dsl.device_npu.neulink import InstructionType

    branch_ops = {InstructionType.JUMP.value, InstructionType.BRANCHZ.value}
    infos = (getattr(nl, "neulink_info", None) or {}).values()
    LAST_COMPILE["neulink_branch_ops"] = sum(
        1
        for cinfo in infos
        for inst in getattr(cinfo, "instructions", ())
        if getattr(inst, "opcode", None) in branch_ops
    )


def install_compile_inspector() -> None:
    """Record swap_bytes, has_parallel_fp_nmc, unchunked_ns, and NeuLink audit on every compile."""
    from axnn.backend.ax8860.backend_impl import AX8860Backend

    if getattr(AX8860Backend.assemble_model, "_dsv41_inspector", False):
        return
    orig = AX8860Backend.assemble_model

    def _wrapped(self, model, *args, **kwargs):
        # 4-chip cmodel simulator shares TOTAL_CHANNEL=32 LZ4 slots across all chips; disable LZ4
        # mcode compression during 4-chip CRUN simulation (zero effect on numerical/OCM/NeuLink gates).
        opt = kwargs.get("opt") if "opt" in kwargs else (args[0] if args else None)
        if opt is not None and getattr(model, "distributed_info", None) is not None:
            opt.compress_mcode = False
        asm = orig(self, model, *args, **kwargs)
        LAST_COMPILE.clear()
        io_specs = getattr(model, "io_specs", None) or {}
        ddr_swap = io_specs.get("ddr_swap")
        LAST_COMPILE["swap_bytes"] = 0 if ddr_swap is None else int(ddr_swap.size)
        LAST_COMPILE["has_parallel_fp_nmc"] = (getattr(asm, "debug_field", None) or {}).get(
            "has_parallel_fp_nmc"
        )
        LAST_COMPILE["unchunked_ns"] = getattr(asm, "unchunked_timestamp", None)
        _record_neulink_audit(getattr(asm, "neulink_assembled_model", None))
        return asm

    _wrapped._dsv41_inspector = True
    AX8860Backend.assemble_model = _wrapped


def _install_deterministic_wrap_version() -> None:
    """Pin Pulsar2 version/commit in memory so wrap() needs no .git and stays bit-deterministic."""
    import axnn.frontend.graph_ir as graph_ir_mod
    import axnn.yamain.command.version as ver_mod

    ver_mod.version = lambda: "9.0"
    ver_mod.commit = lambda: "7d28ac10"
    graph_ir_mod.version = lambda: "9.0"
    graph_ir_mod.commit = lambda: "7d28ac10"


def _clone_assembled_for_bind(asm):
    """Clone fields mutated by bind_neulink_addresses() and wrap()."""
    from axnn.backend.base import NPUCore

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
    if getattr(asm, "distributed_info", None) is not None:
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


def _finalize_and_wrap_bytes(asm, backend, addresses: dict[tuple[str, int], int], tmp_dir: Path, tag: str):
    """Bind addresses, normalize signal/offset IOs identically to BRUN, and wrap to .axmodel bytes."""
    from axnn.backend import BACKEND
    from axnn.backend.base import GenOption, IOType, MemoryType
    from axnn.dsl.device_npu.neulink import bind_neulink_addresses
    from axnn.yamain.neu_wrapper import wrap

    cloned = _clone_assembled_for_bind(asm)
    nl = cloned.neulink_assembled_model
    sig_names = [
        e.name
        for e in nl.address_directory.entries
        if e.is_symmetric and e.memory_type == MemoryType.SIGNAL
    ]
    bound_count = bind_neulink_addresses(cloned, addresses)
    for name in sig_names:
        cloned.io_specs[name].size = 4
        cloned.addr_space_specs[name].size = 4
        cloned.addr_space_specs[name].memory_type = MemoryType.DDR
        cloned.buffers[name] = bytes(4)
    for name, io_spec in cloned.io_specs.items():
        if name.endswith("_offset"):
            cloned.buffers[name] = bytes(io_spec.size)

    runtime_io = {
        name: {"type": io_spec.type.name, "size_bytes": int(io_spec.size)}
        for name, io_spec in sorted(cloned.io_specs.items())
        if name not in cloned.buffers and io_spec.type in (IOType.INPUT, IOType.OUTPUT)
    }
    out_p = tmp_dir / f"{tag}.axmodel"
    wrap(backend.serialize(cloned, GenOption()), BACKEND.AX8860, out_p)
    return out_p.read_bytes(), bound_count, runtime_io


def _build_sentinel_addresses(directory) -> dict[tuple[str, int], int]:
    """Assign unique collision-free 64-bit sentinel address to every (resource, peer) pair."""
    addrs: dict[tuple[str, int], int] = {}
    slot_seq = 0
    for entry in directory.entries:
        if entry == directory.system_entry:
            continue
        for col in range(directory.count(entry)):
            peer = col if entry.is_symmetric else directory.local_rank
            lo32 = 0x5A00003C | ((slot_seq & 0xFFFF) << 8)
            hi32 = 0xA50000C3 | ((slot_seq & 0xFFFF) << 8)
            addrs[(entry.name, peer)] = (hi32 << 32) | lo32
            slot_seq += 1
    return addrs


def _build_realistic_test_addrs(rank: int) -> tuple[dict[str, list[int]], dict[int, list[int]]]:
    """Build realistic aliased physical addresses matching C++ neulink_patch_addrs."""
    buf_groups = {
        "attn_partial": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0100_0000) // 32 for p in range(4)],
        "moe_partial": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0200_0000) // 32 for p in range(4)],
        "mega_attn_pkt": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0300_0000) // 32 for p in range(4)],
        "mega_moe_pkt": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0400_0000) // 32 for p in range(4)],
        "mega_sync_buf": [(0x41_0000_0000 + p * 0x1_0000_0000 + 0x0500_0000) // 32 for p in range(4)],
    }
    sigs: dict[int, list[int]] = {}
    for sidx in range(18):
        row = []
        for p in range(4):
            if p == rank:
                row.append(128 + sidx)  # hwSlot for self
            else:
                row.append(0x48_0000_0000 + p * 0x1_0000_0000 + (128 + sidx) * 4)  # localWindowPa for peer
        sigs[sidx] = row
    return buf_groups, sigs


def _map_test_addrs_for_python(
    directory, buf_groups: dict[str, list[int]], sigs: dict[int, list[int]]
) -> dict[tuple[str, int], int]:
    """Expand C++ aliased address table to Python bind_neulink_addresses() (name, peer) map."""
    py_addrs: dict[tuple[str, int], int] = {}
    for entry in directory.entries:
        if entry == directory.system_entry:
            continue
        name = entry.name
        for col in range(directory.count(entry)):
            peer = col if entry.is_symmetric else directory.local_rank
            if name in ("attn_u8", "attn_bf16", "attn_fp32", "attn_i32"):
                py_addrs[(name, peer)] = buf_groups["mega_attn_pkt"][peer]
            elif name in ("moe_x", "moe_i32"):
                py_addrs[(name, peer)] = buf_groups["mega_moe_pkt"][peer]
            elif name == "sync_buf":
                py_addrs[(name, peer)] = buf_groups["mega_sync_buf"][peer]
            elif name == "attn_partial":
                py_addrs[(name, peer)] = buf_groups["attn_partial"][peer]
            elif name == "moe_partial":
                py_addrs[(name, peer)] = buf_groups["moe_partial"][peer]
            elif name in NEULINK_SIG_SLOTS:
                py_addrs[(name, peer)] = sigs[NEULINK_SIG_SLOTS[name]][peer]
            else:
                raise ValueError(f"Unexpected NeuLink resource name '{name}' (not in C++ runtime whitelist!)")
    return py_addrs


def _write_cpp_addrs_file(path: Path, buf_groups: dict[str, list[int]], sigs: dict[int, list[int]]) -> None:
    lines = []
    for kind, vals in buf_groups.items():
        for peer, val in enumerate(vals):
            lines.append(f"{kind} 0 {peer} {val:x}")
    for sidx, vals in sigs.items():
        for peer, val in enumerate(vals):
            lines.append(f"sig {sidx} {peer} {val:x}")
    path.write_text("\n".join(lines) + "\n")


def _find_all_subbytes(haystack: bytes, needle: bytes) -> list[int]:
    hits = []
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        hits.append(idx)
        pos = idx + 1
    return hits


def _scan_neulink_mcode(nl, spec: TemplateSpec) -> tuple[dict[int, tuple[str, int]], dict[int, int], int]:
    """Audit NeuLink mcode invariants and count per-pair register references and SYNC sentinels."""
    from axnn.backend.ax8860.instructions import InstructionNeulink, InstructionType
    from axnn.backend.base import NPUCore

    directory = nl.address_directory
    assert int(directory.addr_mode) == 0, f"{spec.manifest_key}: addr_mode={directory.addr_mode} != 0"

    slots = {
        e.index + col: (e.name, col if e.is_symmetric else directory.local_rank)
        for e in directory.entries
        for col in range(directory.count(e))
    }
    sys_idx = directory.system_entry.index if directory.system_entry is not None else -1

    pair_ref_counts: dict[int, int] = {}
    sync_sentinel_words = 0
    branch_ops = 0
    for ch in nl.neulink_info[NPUCore.NEULINK].ch_infos:
        for _sc, ep in sorted(ch.ch_entrypoint.items()):
            off = ep.offset // 8
            words = ch.mcode[off : off + ep.count]
            ref_pairs: set[int] = set()
            for w in words:
                inst = InstructionNeulink(uint64=int(w))
                op = inst.fields.type
                if op == InstructionType.MV.value:
                    ref_pairs.add(inst.fields_move.gpr_idx_start // 2)
                elif op == InstructionType.SYNC.value:
                    ref_pairs.add(inst.fields_sync.addr_base_gpr_idx // 2)
                    val16 = int(inst.fields_sync.value)
                    if (
                        inst.fields_sync.addr_base_gpr_idx // 2 != sys_idx
                        and SIG_SENTINEL_HI <= val16 <= SIG_SENTINEL_HI + 3
                    ):
                        sync_sentinel_words += 1
                elif op in (InstructionType.JUMP.value, InstructionType.BRANCHZ.value):
                    branch_ops += 1
            ref_pairs.discard(sys_idx)
            for pair in ref_pairs:
                res_name, _peer = slots[pair]
                assert res_name in ALLOWED_MEGA_RESOURCES, (
                    f"{spec.manifest_key}: NeuLink resource '{res_name}' not in C++ runtime whitelist!"
                )
                pair_ref_counts[pair] = pair_ref_counts.get(pair, 0) + 1

    assert branch_ops == 0, f"{spec.manifest_key}: found {branch_ops} JUMP/BRANCHZ ops!"
    return slots, pair_ref_counts, sync_sentinel_words


def _extract_set_imm_sites(
    bytes_hi: bytes,
    pair_ref_counts: dict[int, int],
    slots: dict[int, tuple[str, int]],
    sentinel_addrs: dict[tuple[str, int], int],
    spec: TemplateSpec,
) -> list[tuple[int, int, str, int, int, int]]:
    """Extract all SET_IMM patch byte offsets via exact 8-byte instruction matching."""
    from axnn.backend.ax8860.instructions import (
        AddType,
        InstructionNeulink,
        InstructionType,
        Instruction_fields_add_neulink,
    )

    entries: list[tuple[int, int, str, int, int, int]] = []
    for pair in sorted(pair_ref_counts):
        res_name, peer = slots[pair]
        sent_val = sentinel_addrs[(res_name, peer)]
        exp_occ = pair_ref_counts[pair]
        for is_hi, reg, sent_half in (
            (0, 2 * pair, sent_val & 0xFFFFFFFF),
            (1, 2 * pair + 1, (sent_val >> 32) & 0xFFFFFFFF),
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
            hits = _find_all_subbytes(bytes_hi, needle)
            assert len(hits) == exp_occ, (
                f"{spec.manifest_key}: SET_IMM pair={pair} ({res_name}, peer={peer}, hi={is_hi}) "
                f"expected {exp_occ} hits, found {len(hits)}"
            )
            for word_off in hits:
                entries.append((word_off + 4, sent_half, res_name, peer, reg, is_hi))
    entries.sort(key=lambda x: x[0])
    return entries


def _extract_sig_imm_sites(
    bytes_hi: bytes, bytes_lo: bytes, sync_sentinel_words: int, spec: TemplateSpec
) -> list[tuple[int, int]]:
    """Extract SIG_IMM offsets via exact dual-sentinel byte diff (0x5A10 vs 0x1010 -> +0x4A00)."""
    a_hi = np.frombuffer(bytes_hi, dtype=np.uint8)
    a_lo = np.frombuffer(bytes_lo, dtype=np.uint8)
    diff_idx = np.flatnonzero(a_hi != a_lo)
    assert len(diff_idx) > 0, f"{spec.manifest_key}: zero byte diffs between sig_base 0x5A10 and 0x1010!"

    entries: list[tuple[int, int]] = []
    for idx_i in range(len(diff_idx)):
        # 0x4A00 has low byte 0x00 and high byte 0x4A -> only byte +1 of LE uint16 differs.
        hi_byte_off = int(diff_idx[idx_i])
        assert hi_byte_off >= 1, f"{spec.manifest_key}: unexpected diff at offset 0"
        u16_off = hi_byte_off - 1
        assert u16_off + 2 <= len(bytes_hi)
        v_hi = struct.unpack_from("<H", bytes_hi, u16_off)[0]
        v_lo = struct.unpack_from("<H", bytes_lo, u16_off)[0]
        assert v_hi - v_lo == SIG_SENTINEL_DIFF, (
            f"{spec.manifest_key}: diff at byte {hi_byte_off} decoded u16 hi=0x{v_hi:04x} lo=0x{v_lo:04x} "
            f"(diff=0x{v_hi - v_lo:x}, expected 0x{SIG_SENTINEL_DIFF:x})"
        )
        delta = v_lo - SIG_SENTINEL_LO
        assert delta in spec.allowed_deltas, (
            f"{spec.manifest_key}: SIG_IMM delta={delta} at offset {u16_off} not in allowed {spec.allowed_deltas}"
        )
        if idx_i + 1 < len(diff_idx):
            assert int(diff_idx[idx_i + 1]) != hi_byte_off + 1, (
                f"{spec.manifest_key}: adjacent byte diff at {hi_byte_off + 1}, unexpected non-SIG_IMM diff!"
            )
        entries.append((u16_off, int(delta)))

    assert len(entries) == sync_sentinel_words, (
        f"{spec.manifest_key}: dual-sentinel SIG_IMM count {len(entries)} != SYNC mcode scan {sync_sentinel_words}"
    )
    return entries


def _verify_runtime_io_contract(runtime_io: dict[str, dict[str, Any]], spec: TemplateSpec) -> None:
    """Validate mandatory runtime IO descriptor and buffer sizes for each template kind."""
    if spec.kind in ("verify", "prefill_attn"):
        assert "swa_start_addr" in runtime_io and runtime_io["swa_start_addr"]["size_bytes"] == 8, (
            f"{spec.manifest_key}: missing U32[2] swa_start_addr in runtime_io!"
        )
        if spec.arch not in ("swa_l0", "swa"):
            assert "main_start_addr" in runtime_io and runtime_io["main_start_addr"]["size_bytes"] == 8, (
                f"{spec.manifest_key}: missing U32[2] main_start_addr in runtime_io!"
            )
    elif spec.kind == "prefill_moe_v2":
        expected_partial_bytes = (spec.total_rows + 1) * HIDDEN_DIM * 2
        actual_bytes = runtime_io.get("moe_partial", {}).get("size_bytes")
        assert actual_bytes == expected_partial_bytes, (
            f"{spec.manifest_key}: moe_partial size {actual_bytes} != expected {expected_partial_bytes} B"
        )


def _audit_and_extract_patch_table(asm_hi, asm_lo, backend, spec: TemplateSpec, tmp_dir: Path):
    """Extract exact SET_IMM + dual-sentinel SIG_IMM patch table and verify every invariant."""
    nl = asm_hi.neulink_assembled_model
    directory = nl.address_directory
    slots, pair_ref_counts, sync_sentinel_words = _scan_neulink_mcode(nl, spec)

    sentinel_addrs = _build_sentinel_addresses(directory)
    bytes_hi, bound_hi, runtime_io = _finalize_and_wrap_bytes(asm_hi, backend, sentinel_addrs, tmp_dir, "tmpl_hi")
    bytes_lo, bound_lo, _ = _finalize_and_wrap_bytes(asm_lo, backend, sentinel_addrs, tmp_dir, "tmpl_lo")
    assert bound_hi == bound_lo, f"{spec.manifest_key}: bound count mismatch {bound_hi} vs {bound_lo}"
    assert len(bytes_hi) == len(bytes_lo), (
        f"{spec.manifest_key}: dual-sentinel size mismatch {len(bytes_hi)} vs {len(bytes_lo)}"
    )

    set_imm_entries = _extract_set_imm_sites(bytes_hi, pair_ref_counts, slots, sentinel_addrs, spec)
    sig_imm_entries = _extract_sig_imm_sites(bytes_hi, bytes_lo, sync_sentinel_words, spec)
    _verify_runtime_io_contract(runtime_io, spec)

    lines = [
        f"{off} 0x{val:08x} # {rname} peer={peer} gpr={reg} hi={is_hi}"
        for off, val, rname, peer, reg, is_hi in set_imm_entries
    ]
    lines.extend(f"SIG_IMM {off} {delta}" for off, delta in sig_imm_entries)
    table_text = "\n".join(lines) + "\n"
    return bytes_hi, table_text, len(set_imm_entries), len(sig_imm_entries), runtime_io


def _install_nmc_guard(mode: str) -> None:
    """Install configured parallel FP NMC guard mode ('none', 'selective', or 'full')."""
    from models.deepseek_v4_1_flash.kernels.mega_nvfp4 import (
        install_deterministic_nmc_guard,
        install_selective_nmc_guard,
    )

    if mode == "full":
        install_deterministic_nmc_guard()
    elif mode == "selective":
        install_selective_nmc_guard()
    elif mode != "none":
        raise ValueError(f"Unsupported nmc_guard_mode: {mode!r}")


def _verify_cpp_parity(
    spec: TemplateSpec,
    tmpl_bytes: bytes,
    table_text: str,
    total_sites: int,
    verify_sig_bases: tuple[int, ...],
    patch_cli_s: str | None,
    compile_at_fn,
    td: Path,
) -> list[dict[str, Any]]:
    """Cross-check real C++ patcher output against fresh Python BRUN compile at each sig_base."""
    assert patch_cli_s and Path(patch_cli_s).is_file(), f"Missing patch_neulink_cli: {patch_cli_s}"
    buf_groups, sigs = _build_realistic_test_addrs(spec.rank)
    addrs_file = td / "test_addrs.txt"
    _write_cpp_addrs_file(addrs_file, buf_groups, sigs)
    tmpl_tmp = td / "tmpl_in.axmodel"
    tbl_tmp = td / "tmpl_in.patch_table.txt"
    tmpl_tmp.write_bytes(tmpl_bytes)
    tbl_tmp.write_text(table_text)

    parity_results: list[dict[str, Any]] = []
    for sb in verify_sig_bases:
        cpp_out = td / f"cpp_sb{sb}.axmodel"
        subprocess.check_call([
            patch_cli_s,
            str(tmpl_tmp),
            str(tbl_tmp),
            str(spec.rank),
            str(total_sites),
            str(sb),
            str(addrs_file),
            str(cpp_out),
        ])
        cpp_bytes = cpp_out.read_bytes()
        sha_cpp = hashlib.sha256(cpp_bytes).hexdigest()

        asm_ref, backend_ref, _ = compile_at_fn(sb)
        py_addrs = _map_test_addrs_for_python(asm_ref.neulink_assembled_model.address_directory, buf_groups, sigs)
        py_bytes, _, _ = _finalize_and_wrap_bytes(asm_ref, backend_ref, py_addrs, td, f"py_sb{sb}")
        sha_py = hashlib.sha256(py_bytes).hexdigest()
        del asm_ref
        gc.collect()

        assert sha_cpp == sha_py and cpp_bytes == py_bytes, (
            f"{spec.manifest_key} sig_base={sb}: C++ SHA-256 ({sha_cpp}) != Python SHA-256 ({sha_py})!"
        )
        parity_results.append({"sig_base": sb, "sha256": sha_cpp, "bytes": len(cpp_bytes), "match": True})
    return parity_results


def _load_cached_result(
    spec: TemplateSpec, ax_path: Path, pt_path: Path, meta_path: Path, nmc_guard_mode: str
) -> dict[str, Any] | None:
    """Return cached compile result if all artifacts exist and match key/slot_cap/nmc_guard_mode."""
    if not (ax_path.exists() and pt_path.exists() and meta_path.exists() and ax_path.stat().st_size > 0):
        return None
    cached = json.loads(meta_path.read_text())
    cached_mode = cached.get("nmc_guard_mode", "full" if cached.get("has_parallel_fp_nmc") is False else "none")
    if (
        cached.get("manifest_key") == spec.manifest_key
        and cached.get("slot_cap") == spec.slot_cap
        and cached_mode == nmc_guard_mode
    ):
        cached["status"] = "cached"
        return cached
    return None


def _persist_template_outputs(
    spec: TemplateSpec,
    ax_path: Path,
    pt_path: Path,
    meta_path: Path,
    tmpl_bytes: bytes,
    table_text: str,
    n_set: int,
    n_sig: int,
    audit_hi: dict[str, Any],
    nmc_guard_mode: str,
    elapsed_s: float,
    parity_results: list[dict[str, Any]],
    runtime_io: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Atomically write .axmodel, .patch_table.txt, and .meta.json and return result dict."""
    ax_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ax = ax_path.with_suffix(".axmodel.tmp")
    tmp_pt = ax_path.with_suffix(".patch_table.tmp")
    tmp_ax.write_bytes(tmpl_bytes)
    tmp_pt.write_text(table_text)
    os.replace(tmp_ax, ax_path)
    os.replace(tmp_pt, pt_path)

    result = {
        "status": "compiled",
        "manifest_key": spec.manifest_key,
        "filename": spec.rel_filename,
        "patch_table": f"{spec.rel_filename}.patch_table.txt",
        "neulink_fused": True,
        "patch_sites": n_set + n_sig,
        "set_imm_sites": n_set,
        "sig_imm_sites": n_sig,
        "slot_cap": spec.slot_cap,
        "bytes": len(tmpl_bytes),
        "sha256": hashlib.sha256(tmpl_bytes).hexdigest(),
        "swap_bytes": int(audit_hi["swap_bytes"]),
        "has_parallel_fp_nmc": bool(audit_hi["has_parallel_fp_nmc"]),
        "nmc_guard_mode": nmc_guard_mode,
        "addr_mode": int(audit_hi["addr_mode"]),
        "neulink_branch_ops": int(audit_hi.get("neulink_branch_ops", 0)),
        "elapsed_s": round(elapsed_s, 2),
        "parity": parity_results,
        "runtime_io": runtime_io,
    }
    tmp_meta = ax_path.with_suffix(".meta.tmp")
    tmp_meta.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(tmp_meta, meta_path)
    return result


def compile_one_template_job(args: tuple[TemplateSpec, str, bool, str | None, tuple[int, ...], str]) -> dict[str, Any]:
    """Worker entrypoint: compile one template (dual-sentinel), audit invariants, optionally verify C++ SHA-256."""
    spec, out_dir_s, force, patch_cli_s, verify_sig_bases, nmc_guard_mode = args
    torch.set_num_threads(1)

    import axnn.dsl as ax
    from ax_kernels.deepseek_v4_1_flash_c4.exchange import CHIP_NUM, CORE_NUM
    from ax_kernels.deepseek_v4_1_flash_c4.tests.test_fused_csa_full_moe import _compile_stage

    _install_deterministic_wrap_version()
    _install_nmc_guard(nmc_guard_mode)
    install_compile_inspector()

    out_dir = Path(out_dir_s)
    ax_path = out_dir / spec.rel_filename
    pt_path = out_dir / f"{spec.rel_filename}.patch_table.txt"
    meta_path = out_dir / f"{spec.rel_filename}.meta.json"
    if not force:
        cached = _load_cached_result(spec, ax_path, pt_path, meta_path, nmc_guard_mode)
        if cached is not None:
            return cached

    t0 = time.perf_counter()
    ax.init(chip_num=CHIP_NUM, rank_id=spec.rank)

    def _compile_at(sb: int):
        kernel, kw = build_call_kwargs_and_kernel(spec, sig_base=sb)
        k_brun = ax.builder(run_mode=ax.RunMode.BRUN)(kernel.func)
        asm, backend = _compile_stage(k_brun, (CORE_NUM, CORE_NUM), kw, is_neulink=True)
        audit = dict(LAST_COMPILE)
        assert audit.get("swap_bytes") == 0, f"{spec.manifest_key}: swap_bytes={audit.get('swap_bytes')} > 0!"
        if nmc_guard_mode == "full":
            assert audit.get("has_parallel_fp_nmc") is False, f"{spec.manifest_key}: has_parallel_fp_nmc leaked!"
        assert audit.get("addr_mode") == 0, f"{spec.manifest_key}: addr_mode={audit.get('addr_mode')} != 0!"
        assert audit.get("neulink_branch_ops", 0) == 0, (
            f"{spec.manifest_key}: branch_ops={audit.get('neulink_branch_ops')}!"
        )
        return asm, backend, audit

    with tempfile.TemporaryDirectory(prefix=f"mega_aot_{spec.arch}_r{spec.rank}_") as td_s:
        td = Path(td_s)
        asm_hi, backend, audit_hi = _compile_at(SIG_SENTINEL_HI)
        asm_lo, _, _ = _compile_at(SIG_SENTINEL_LO)

        tmpl_bytes, table_text, n_set, n_sig, runtime_io = _audit_and_extract_patch_table(
            asm_hi, asm_lo, backend, spec, td
        )
        del asm_hi, asm_lo
        gc.collect()

        parity_results = (
            _verify_cpp_parity(
                spec, tmpl_bytes, table_text, n_set + n_sig, verify_sig_bases, patch_cli_s, _compile_at, td
            )
            if verify_sig_bases
            else []
        )
        return _persist_template_outputs(
            spec, ax_path, pt_path, meta_path, tmpl_bytes, table_text, n_set, n_sig,
            audit_hi, nmc_guard_mode, time.perf_counter() - t0, parity_results, runtime_io,
        )


def write_flat_manifest(out_dir: Path, results: list[dict[str, Any]]) -> Path:
    """Write flat manifest.json compatible with dsv41_plan.cpp's custom JSON parser (no nested entry objects!)."""
    entries: dict[str, dict[str, Any]] = {}
    for r in sorted(results, key=lambda x: x["manifest_key"]):
        entries[r["manifest_key"]] = {
            "filename": r["filename"],
            "neulink_fused": True,
            "patch_table": r["patch_table"],
            "patch_sites": int(r["patch_sites"]),
            "set_imm_sites": int(r["set_imm_sites"]),
            "sig_imm_sites": int(r["sig_imm_sites"]),
            "slot_cap": int(r["slot_cap"]),
            "bytes": int(r["bytes"]),
            "sha256": r["sha256"],
            "swap_bytes": int(r["swap_bytes"]),
            "addr_mode": int(r["addr_mode"]),
            "neulink_branch_ops": int(r["neulink_branch_ops"]),
        }
    payload = {
        "schema_version": 1,
        "world": 4,
        "rep_weights_2d": True,
        "entries": entries,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(payload, indent=2) + "\n")
    return mpath


def _select_specs_for_mode(
    all_specs: list[TemplateSpec], mode: str, catalog: str
) -> tuple[list[TemplateSpec], tuple[int, ...]]:
    """Select template subset and C++ parity sig_bases for smoke or all mode."""
    if mode != "smoke":
        selected = sorted(
            all_specs,
            key=lambda s: (-s.total_rows, -ARCH_PRIORITY.get((s.kind, s.arch), 50), -s.batch, s.rank),
        )
        return selected, ()

    if catalog in ("moe_v2_t4096", "moe_v2_t8192", "moe_v2_t16384", "moe_v2_all"):
        return [s for s in all_specs if s.rank == 0], (1, 5, 39, 79, 157)
    if catalog == "v8_b16_140":
        return [s for s in all_specs if s.manifest_key == "k=swa_moe_mega_verify_l0_r0|B=16|T=64"], (1, 5, 79, 157)

    smoke_keys = {
        "k=swa_moe_mega_verify_l0_r0|B=2|T=8",
        "k=swa_attn_mega_prefill_l0_r0|T=1024",
        "k=moe_mega_prefill_r0|T=2048",
        "k=moe_mega_prefill_v2_r0|T=4096",
        "k=moe_mega_prefill_v2_r0|T=8192",
        "k=moe_mega_prefill_v2_r0|T=16384",
    }
    selected = [s for s in all_specs if s.manifest_key in smoke_keys]
    assert len(selected) > 0, f"No smoke keys in catalog={catalog}"
    return selected, (1, 5, 79, 157)


def _run_compile_pool(
    selected: list[TemplateSpec],
    jobs: list[tuple[TemplateSpec, str, bool, str | None, tuple[int, ...], str]],
    workers: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Execute template compilation jobs in a spawn ProcessPoolExecutor."""
    results: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(compile_one_template_job, j): j[0] for j in jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            spec = futs[fut]
            done += 1
            try:
                res = fut.result()
                results.append(res)
                parity_tag = ""
                if res.get("parity"):
                    parity_tag = f" cpp_sha256_parity={len(res['parity'])}/{len(res['parity'])} BIT-EXACT"
                print(
                    f"  [{done:3d}/{len(selected)}] {res['status']:8s} {spec.manifest_key:46s} "
                    f"sites={res['patch_sites']:3d}({res['set_imm_sites']}+{res['sig_imm_sites']}) "
                    f"swap={res['swap_bytes']} nmc={res['has_parallel_fp_nmc']} "
                    f"sz={res['bytes'] / 1024:.0f}KiB {res['elapsed_s']:.1f}s{parity_tag}",
                    flush=True,
                )
            except Exception as exc:
                failed.append((spec.manifest_key, repr(exc)))
                print(f"  [FAIL] {spec.manifest_key}: {exc!r}", flush=True)
    return results, failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Native NVFP4 Mega-Kernel AOT Compiler")
    parser.add_argument("--mode", choices=("smoke", "all"), required=True)
    parser.add_argument(
        "--catalog",
        choices=CATALOG_CHOICES,
        default="v4_116",
        help="Template catalog subset to compile (default: v4_116).",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--patch-cli", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--nmc-guard-mode",
        choices=("none", "selective", "full"),
        default=None,
        help="Parallel FP NMC guard policy: none, selective (SHARED_OCM / oc_pad_mode!=0), or full (all FP NMC).",
    )
    parser.add_argument(
        "--deterministic-nmc-guard",
        action="store_true",
        default=False,
        help="Alias for --nmc-guard-mode full (disable all hardware parallel FP NMC).",
    )
    args = parser.parse_args()

    if args.nmc_guard_mode is not None:
        nmc_guard_mode = args.nmc_guard_mode
    elif args.deterministic_nmc_guard:
        nmc_guard_mode = "full"
    else:
        nmc_guard_mode = "none"

    all_specs = build_template_catalog(args.catalog)
    selected, verify_sig_bases = _select_specs_for_mode(all_specs, args.mode, args.catalog)
    workers = min(args.workers, len(selected))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[mega-aot] mode={args.mode} catalog={args.catalog} templates={len(selected)} workers={workers} "
        f"nmc_guard_mode={nmc_guard_mode} out_dir={args.out_dir}",
        flush=True,
    )
    t_all = time.perf_counter()

    patch_cli_str = "" if args.patch_cli is None else str(args.patch_cli)
    jobs = [(s, str(args.out_dir), args.force, patch_cli_str, verify_sig_bases, nmc_guard_mode) for s in selected]
    results, failed = _run_compile_pool(selected, jobs, workers)

    elapsed = time.perf_counter() - t_all
    print(f"[mega-aot] finished {len(results)}/{len(selected)} OK, {len(failed)} failed in {elapsed:.1f}s", flush=True)

    if args.mode == "smoke":
        for r in results:
            print(f"\n=== SMOKE RUNTIME_IO: {r['manifest_key']} ===", flush=True)
            for name, info in r["runtime_io"].items():
                print(f"  {info['type']:6s} {name:28s} {info['size_bytes']:12d} B", flush=True)
            for p in r["parity"]:
                print(
                    f"  [PARITY BIT-EXACT] sig_base={p['sig_base']:3d} sha256={p['sha256']} bytes={p['bytes']}",
                    flush=True,
                )

    if failed:
        raise RuntimeError(f"AOT compile failures ({len(failed)}): {failed[:5]}")

    if args.mode == "all":
        mpath = write_flat_manifest(args.out_dir, results)
        max_swap = max(r["swap_bytes"] for r in results)
        any_nmc = any(r["has_parallel_fp_nmc"] for r in results)
        max_am = max(r["addr_mode"] for r in results)
        max_br = max(r["neulink_branch_ops"] for r in results)
        print(
            f"[mega-aot] MANIFEST WRITTEN: {mpath} ({len(results)} entries, "
            f"max_swap={max_swap}, any_nmc={any_nmc}, max_am={max_am}, max_br={max_br})",
            flush=True,
        )


if __name__ == "__main__":
    main()
