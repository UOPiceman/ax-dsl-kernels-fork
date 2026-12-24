#!/usr/bin/env python3
"""Workaround for flatbuffers 25.9.23 Builder.WriteVtable bug (missing objectSize in vtKey)."""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_NPU_ROOT = Path(os.environ.get("NPU_CODEBASE_DIR", str(_REPO_ROOT.parent / "npu-codebase")))
_AXNN_DIR = str(_NPU_ROOT / "axnn")
if Path(_AXNN_DIR).exists() and _AXNN_DIR not in sys.path:
    sys.path.insert(0, _AXNN_DIR)

from flatbuffers.builder import Builder, VtableMetadataFields
from flatbuffers import encode, packer, number_types as N
from flatbuffers.number_types import UOffsetTFlags, SOffsetTFlags, VOffsetTFlags

def _fixed_WriteVtable(self):
    self.PrependSOffsetTRelative(0)
    objectOffset = self.Offset()
    objectSize = UOffsetTFlags.py_type(objectOffset - self.objectEnd)
    vtKey = [objectSize]
    trim = True
    for elem in reversed(self.current_vtable):
        if elem == 0:
            if trim:
                continue
        else:
            elem = objectOffset - elem
            trim = False
        vtKey.append(elem)
    vtKey = tuple(vtKey)
    vt2Offset = self.vtables.get(vtKey)
    if vt2Offset is None:
        i = len(self.current_vtable) - 1
        trailing = 0
        trim = True
        while i >= 0:
            off = 0
            elem = self.current_vtable[i]
            i -= 1
            if elem == 0:
                if trim:
                    trailing += 1
                    continue
            else:
                off = objectOffset - elem
                trim = False
            self.PrependVOffsetT(off)
        self.PrependVOffsetT(VOffsetTFlags.py_type(objectSize))
        vBytes = (len(self.current_vtable) - trailing + VtableMetadataFields) * N.VOffsetTFlags.bytewidth
        self.PrependVOffsetT(VOffsetTFlags.py_type(vBytes))
        objectStart = SOffsetTFlags.py_type(len(self.Bytes) - objectOffset)
        encode.Write(packer.soffset, self.Bytes, objectStart, SOffsetTFlags.py_type(self.Offset() - objectOffset))
        self.vtables[vtKey] = self.Offset()
    else:
        objectStart = SOffsetTFlags.py_type(len(self.Bytes) - objectOffset)
        self.head = UOffsetTFlags.py_type(objectStart)
        encode.Write(packer.soffset, self.Bytes, self.Head(), SOffsetTFlags.py_type(vt2Offset - objectOffset))
    self.current_vtable = None
    return objectOffset

Builder.WriteVtable = _fixed_WriteVtable

import onnx
from axnn.backend.ax8860 import dot_neu_utils as du
from axnn.backend.ax8860.dot_neu import DotNeu
from axnn.backend.base import GenOption
from axnn.yamain.neu_wrapper import wrap
from axnn.backend import BACKEND

BUNDLE = Path(os.environ.get("AX_FUSED_BUNDLE_DIR", "./output/cache_aot_p1_fused_4k"))
PATCH_BIN = Path(os.environ.get("AX_PATCH_AXMODEL_BIN", "patch_axmodel"))
TMP_DIR = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "reserialize_work"

def extract_neu(path: Path) -> bytes:
    m = onnx.load(str(path))
    for n in m.graph.node:
        for a in n.attribute:
            if a.t and len(a.t.raw_data) > 256:
                return bytes(a.t.raw_data)
            if a.s and len(a.s) > 256:
                return bytes(a.s)
    for init in m.graph.initializer:
        if len(init.raw_data) > 256:
            return bytes(init.raw_data)
    raise RuntimeError(f'no neu in {path}')

def get_nl_mcode_bytes(neu: bytes) -> bytes:
    dn = DotNeu.DotNeu.GetRootAsDotNeu(neu, 0)
    nl = dn.Neulink()
    assert nl is not None and nl.NeulinkProgramsLength() == 1
    mc = nl.NeulinkPrograms(0).Mcode()
    return bytes(mc.McodesAsNumpy().tobytes())

def verify_dc_vtable(neu: bytes) -> None:
    dn = DotNeu.DotNeu.GetRootAsDotNeu(neu, 0)
    dc = dn.DistributedContext()
    if dc is not None:
        pos = dc._tab.Pos
        vt_rel = struct.unpack_from('<i', neu, pos)[0]
        vt = pos - vt_rel
        vsz, tsz = struct.unpack_from('<HH', neu, vt)
        assert tsz >= 12, f'DC tbl_sz={tsz} < 12!'


def main() -> None:
    patch_files = sorted(BUNDLE.glob('*.axmodel.patch_table.txt'))
    print(f'Found {len(patch_files)} NeuLink models to re-serialize...')
    assert len(patch_files) == 184, f'Expected 184, got {len(patch_files)}'

    fixed_cnt = 0
    for pt_path in patch_files:
        ax_path = BUNDLE / pt_path.name[:-len('.patch_table.txt')]
        old_raw = ax_path.read_bytes()
        old_neu = extract_neu(ax_path)
        old_mc = get_nl_mcode_bytes(old_neu)

        # Locate unique occurrence of old_mc in old_raw
        old_mc_pos = old_raw.find(old_mc)
        assert old_mc_pos >= 0 and old_raw.find(old_mc, old_mc_pos + 1) == -1, f'non-unique mcode in {ax_path.name}'

        # Re-serialize with fixed Builder.WriteVtable
        parsed = du.parse_dot_neu(old_neu)
        new_neu = bytes(du.gen_dot_neu(parsed, GenOption()))
        verify_dc_vtable(new_neu)
        new_mc = get_nl_mcode_bytes(new_neu)
        assert new_mc == old_mc, f'mcode changed in {ax_path.name}!'

        tmp_ax = TMP_DIR / (ax_path.name + '.new')
        wrap(new_neu, BACKEND.AX8860, tmp_ax)
        new_raw = tmp_ax.read_bytes()
        new_mc_pos = new_raw.find(new_mc)
        assert new_mc_pos >= 0 and new_raw.find(new_mc, new_mc_pos + 1) == -1, f'non-unique new mcode in {ax_path.name}'

        delta = new_mc_pos - old_mc_pos
        # Update patch table offsets & verify every single SET_IMM site matches byte-for-byte!
        lines = pt_path.read_text().splitlines()
        new_lines = []
        site_cnt = 0
        for line in lines:
            s = line.strip()
            if not s or s.startswith('#'):
                new_lines.append(line)
                continue
            parts = s.split()
            old_off = int(parts[0])
            assert old_mc_pos <= old_off < old_mc_pos + len(old_mc), f'patch off {old_off} outside mcode in {ax_path.name}'
            new_off = old_off + delta
            # Verify 12-byte instruction window around immediate is identical!
            assert old_raw[old_off-4:old_off+8] == new_raw[new_off-4:new_off+8], f'SET_IMM bytes mismatch in {ax_path.name}'
            parts[0] = str(new_off)
            new_lines.append(' '.join(parts))
            site_cnt += 1
        assert site_cnt == 36, f'Expected 36 sites, got {site_cnt} in {ax_path.name}'

        tmp_pt = TMP_DIR / (pt_path.name + '.new')
        tmp_pt.write_text('\n'.join(new_lines) + '\n')

        # Verify C++ patch_axmodel runs cleanly on new_ax + new_pt!
        tmp_patched = TMP_DIR / (ax_path.name + '.patched')
        subprocess.check_call([str(PATCH_BIN), str(tmp_ax), str(tmp_pt), str(tmp_patched)], stdout=subprocess.DEVNULL)
        patched_neu = extract_neu(tmp_patched)
        verify_dc_vtable(patched_neu)
        # Also patch old_ax with old_pt and verify patched mcode bytes match 100%!
        tmp_old_patched = TMP_DIR / (ax_path.name + '.old_patched')
        subprocess.check_call([str(PATCH_BIN), str(ax_path), str(pt_path), str(tmp_old_patched)], stdout=subprocess.DEVNULL)
        assert get_nl_mcode_bytes(patched_neu) == get_nl_mcode_bytes(extract_neu(tmp_old_patched)), f'patched mcode mismatch {ax_path.name}'

        # Commit atomically
        tmp_ax.replace(ax_path)
        tmp_pt.replace(pt_path)
        tmp_patched.unlink(missing_ok=True)
        tmp_old_patched.unlink(missing_ok=True)
        fixed_cnt += 1

    print(f'SUCCESS: Re-serialized & 100% verified all {fixed_cnt}/184 NeuLink models!')


if __name__ == "__main__":
    main()
