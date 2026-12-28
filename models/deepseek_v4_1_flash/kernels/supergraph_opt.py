"""P4 Super-Graph fused multi-layer kernels for DeepSeek-V4.1-Flash (4xAX8860).

Static-unrolled multi-layer Super-Graph kernels with generalized multi-segment NeuLink
barriers and O(1) dedicated monotonic global sync registers (no upstream npu-codebase edits):
  - Stage 1: 3L DSpark MTP Super-Graph (`3x mtp_layer_fused + mtp_head` -> 1 launch)
             for solo (`T=5`) and batched (`T=20`, `T=40`).
  - Stage 2: 40L Main Backbone Segmented Super-Blocks (`40 -> 12` launches):
      * `sb_swa2`        (L00..01: 2x swa)
      * `sb_full_r2`     (L02..04 / L08..10 / L14..16: full + 2x reuse, ratio=2)
      * `sb_carry_full_r2` (carry variant for speculative verify T>=2)
      * `sb_reuse3_r2`   (L05..07 / L11..13 / L17..19: 3x reuse, ratio=2)
      * `sb_pub_r3`      (L20..23: publish + 3x reuse, ratio=1)
      * `sb_reidx_r3`    (L24..27 / L28..31 / L32..35: reindex + 3x reuse, ratio=1)
      * `sb_reidx_r3_tap` (L36..39: reindex + 3x reuse + inline L37/38/39 DSpark taps)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import axnn.dsl as ax

from models.deepseek_v4_1_flash.kernels.attention_batched_opt import attention_batched_opt
from models.deepseek_v4_1_flash.kernels.dspark_mtp_opt import dspark_mtp_attn_c4
from models.deepseek_v4_1_flash.kernels.lm_head_opt import dsv41_final_mhc_lm_head_c4
from models.deepseek_v4_1_flash.kernels.moe_opt import moe_opt
from models.deepseek_v4_1_flash.kernels.neulink_fused_opt import neulink_all_reduce_pingpong_bf16


def install_supergraph_neulink_hook() -> None:
    """Out-of-tree compiler hook supporting K>=2 unconditional NeuLink AllReduce segments.

    1. Splits linear NeuLink subchannel task lists into individual AllReduce segments by
       `(task.block, compute_store_prefix)`.
    2. Enforces strict 4-core <-> 2-subchannel entry & exit barriers for every segment.
    3. Allocates O(1) dedicated `generation_block=None` global sync registers per
       `(core, proc, updater)` with monotonically incrementing values so any number of
       unrolled layers stays well under `USER_SIGNAL_BASE` (128).
    """
    from axnn.backend import base as _base
    from axnn.backend.ax8860 import assembler as _asm_mod
    from axnn.backend.ax8860 import backend_types as _bt
    from axnn.backend.ax8860 import program_transformation as _pt_mod
    from axnn.backend.ax8860 import spec as _spec

    # Guard against upstream axnn job_cse (f83ab6da6) eliminating duplicate _encode_start_addr
    # TENG producers without renaming cmd._rtv_inputs[i].t.name on SDMA Gather consumers.
    from axnn.yasched import job_cse as _jcse
    import axnn.dsl.builder_onepass as _bop
    if not getattr(_jcse.job_cse, "_p4_job_cse_rtv_guard", False):
        _orig_jcse = _jcse.job_cse
        def _guarded_job_cse(jobs, protected_outputs=(), tensor_sizes=None, ocm_size=None):
            rtv_names = set()
            for job in jobs:
                for cmd in (job.get_cmds() if hasattr(job, "get_cmds") else (getattr(job, "job", job),)):
                    raw = getattr(cmd, "job", cmd)
                    for rtv in getattr(raw, "_rtv_inputs", ()) or ():
                        if getattr(rtv, "t", None) is not None:
                            rtv_names.add(rtv.t.name)
                    for t in (getattr(raw, "_rtv_map", None) or {}).values():
                        if getattr(t, "name", None):
                            rtv_names.add(t.name)
            return _orig_jcse(
                jobs,
                protected_outputs=frozenset(protected_outputs) | rtv_names,
                tensor_sizes=tensor_sizes,
                ocm_size=ocm_size,
            )
        _guarded_job_cse._p4_job_cse_rtv_guard = True
        _jcse.job_cse = _guarded_job_cse
        if hasattr(_bop, "job_cse"):
            _bop.job_cse = _guarded_job_cse

    if getattr(_pt_mod.transform, "_p4_supergraph_hook", False):
        return

    _orig_transform = _pt_mod.transform
    _orig_multicore_dep_analysis = _asm_mod.multicore_dep_analysis

    def _task_store_prefix(t):
        for dc, dl in t.extra_deps:
            if _base.NPUCore(dc) != _base.NPUCore.NEULINK and dl.startswith("st:"):
                m_pre = re.match(r"^(st:[A-Za-z0-9_]+?)\d", dl)
                if m_pre:
                    return m_pre.group(1)
        return None

    def _has_compute_dep(t):
        return any(_base.NPUCore(dc) != _base.NPUCore.NEULINK for dc, _ in t.extra_deps)

    def _split_nl_segments(nl_prog):
        segs_per_sc = []
        for proc in nl_prog.procs:
            segs = []
            cur = []
            saw_wait = False
            for t in proc.tasks:
                if cur and (t.block != cur[0].block or (saw_wait and _has_compute_dep(t))):
                    segs.append(cur)
                    cur = []
                    saw_wait = False
                cur.append(t)
                if "signal_wait" in t.label:
                    saw_wait = True
            if cur:
                segs.append(cur)
            segs_per_sc.append(segs)
        return segs_per_sc

    def _hoist_compute_deps_per_seg(mcg, segs_per_sc) -> None:
        if _base.NPUCore.NEULINK not in mcg.progs:
            return
        for segs in segs_per_sc:
            for seg in segs:
                entry = seg[0]
                for t in seg[1:]:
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

    def _enforce_supergraph_neulink_barriers(mcg):
        if _base.NPUCore.NEULINK not in mcg.progs:
            return []
        nl_prog = mcg.progs[_base.NPUCore.NEULINK]
        segs_per_sc = _split_nl_segments(nl_prog)
        n_segs = len(segs_per_sc[0])
        assert all(len(s) == n_segs for s in segs_per_sc), (
            f"Mismatched SC segment counts: {[len(s) for s in segs_per_sc]}"
        )

        for s_idx in range(n_segs):
            seg_tasks = [t for sc in segs_per_sc for t in sc[s_idx]]
            seg_blocks = {t.block for t in seg_tasks}
            assert len(seg_blocks) == 1, f"Segment {s_idx} spans blocks {seg_blocks}"
            nl_blk = next(iter(seg_blocks))

            # Entry barrier: mirror the exact union of CORE0..3 compute producer deps recorded
            # on this segment's NeuLink tasks onto BOTH SC0 & SC1 segment entry tasks (no regex sweep!).
            seg_cdeps = set()
            for t in seg_tasks:
                for dc, dl in t.extra_deps:
                    if _base.NPUCore(dc) != _base.NPUCore.NEULINK:
                        seg_cdeps.add((_base.NPUCore(dc), dl))
            assert seg_cdeps, f"Segment {s_idx} ({nl_blk}): missing compute producer deps"
            for sc in segs_per_sc:
                entry = sc[s_idx][0]
                existing = set(entry.extra_deps)
                for core, dl in sorted(seg_cdeps, key=lambda x: (x[0].value, x[1])):
                    if (core.value, dl) not in existing:
                        mcg.task_add_dep(_base.NPUCore.NEULINK, entry.label, None, core, dl, None)
                        existing.add((core.value, dl))

            # Exit barrier: even segments reduce partial_attn, odd segments reduce partial_moe.
            # When multiple same-parity segments share one top-level BODY (e.g. T=1 full/pub/reidx),
            # never attach a later segment's exits to an earlier segment's ld:partial_* consumer!
            seg_labels = {t.label for t in seg_tasks}
            other_nl_labels = {
                t.label
                for os_idx in range(n_segs)
                if os_idx != s_idx
                for sc in segs_per_sc
                for t in sc[os_idx]
            }
            same_blk_parity = [
                os_idx
                for os_idx in range(n_segs)
                if (os_idx % 2 == s_idx % 2) and segs_per_sc[0][os_idx][0].block == nl_blk
            ]
            seg_ord = same_blk_parity.index(s_idx)
            n_same = len(same_blk_parity)
            exits = [sc[s_idx][-1] for sc in segs_per_sc]
            exit_labels = {t.label for t in exits}
            ld_tag = "ld:partial_attn" if (s_idx % 2 == 0) else "ld:partial_moe"

            consumers = set()
            for core, prog in mcg.progs.items():
                if core == _base.NPUCore.NEULINK:
                    continue
                for proc in prog.procs:
                    unmatched_lds = []
                    for t in proc.tasks:
                        if t.block != nl_blk:
                            continue
                        has_this = False
                        has_other = False
                        for dc, dl in list(t.extra_deps):
                            if _base.NPUCore(dc) == _base.NPUCore.NEULINK:
                                if dl in seg_labels:
                                    has_this = True
                                    consumers.add((core, t.label))
                                    if dl not in exit_labels:
                                        mcg.task_del_dep(core, t.label, _base.NPUCore.NEULINK, dl)
                                elif dl in other_nl_labels:
                                    has_other = True
                        if ld_tag in t.label and not has_this and not has_other:
                            unmatched_lds.append(t)
                    if unmatched_lds:
                        if n_same == 1:
                            for t in unmatched_lds:
                                consumers.add((core, t.label))
                        else:
                            # Partition unmatched same-block ld_tag tasks evenly across same-parity segments in order.
                            per = max(1, len(unmatched_lds) // n_same)
                            lo = seg_ord * per
                            hi = len(unmatched_lds) if seg_ord == n_same - 1 else (seg_ord + 1) * per
                            for t in unmatched_lds[lo:hi]:
                                consumers.add((core, t.label))

            for core, clabel in consumers:
                ctask = mcg.tasks[core][clabel]
                existing = set(ctask.extra_deps)
                for ex_t in exits:
                    if (_base.NPUCore.NEULINK.value, ex_t.label) not in existing:
                        mcg.task_add_dep(core, clabel, None, _base.NPUCore.NEULINK, ex_t.label, None)
                        existing.add((_base.NPUCore.NEULINK.value, ex_t.label))

        return segs_per_sc

    def _patched_transform(mcg, opt, block_graphs, relative_addr_spaces):
        if _base.NPUCore.NEULINK in mcg.progs:
            has_multi = any(
                bg is not None and (len(bg.blocks) != 1 or not bg.has_only_body_blocks())
                for core, bg in block_graphs.items()
                if core != _base.NPUCore.NEULINK
            )
            if has_multi:
                nl_blocks = {
                    task.block
                    for proc in mcg.progs[_base.NPUCore.NEULINK].procs
                    for task in proc.tasks
                }
                for core, prog in mcg.progs.items():
                    if core == _base.NPUCore.NEULINK or not any(proc.tasks for proc in prog.procs):
                        continue
                    bg = block_graphs.get(core)
                    assert bg is not None, f"Missing BlockGraph on {core.name}"
                    for blk in nl_blocks:
                        is_root_body = any(
                            b.name == blk and b.block_type == _base.BlockType.BODY for b in bg.roots
                        )
                        if not is_root_body:
                            raise NotImplementedError(
                                f"NeuLink block {blk!r} is not unconditional top-level BODY on {core.name}"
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

                segs_per_sc = []
                if len(mcg.progs) > 1:
                    segs_per_sc = _enforce_supergraph_neulink_barriers(mcg)
                    _pt_mod.eliminate_useless_global_dep(mcg)
                    prelim = _pt_mod.estimation.multicore_task_estimation(mcg)
                    if opt.enable_global_producer_sync_merge:
                        _pt_mod.merge_global_producer_sync(mcg, prelim, opt.producer_sync_merge_threshold)
                    if opt.enable_global_consumer_sync_merge:
                        _pt_mod.merge_global_consumer_sync(mcg, prelim)
                    _pt_mod.transform_non_relay_task_global_dep(mcg)
                _hoist_compute_deps_per_seg(mcg, segs_per_sc)
                return res
        return _orig_transform(mcg, opt, block_graphs, relative_addr_spaces)

    def _patched_multicore_dep_analysis(mcg, runtime_data_spec, external_label_mapping=None, print_sync_table=False, **kwargs):
        sync_info, global_reg_base = _orig_multicore_dep_analysis(
            mcg, runtime_data_spec, external_label_mapping=external_label_mapping, print_sync_table=print_sync_table, **kwargs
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
        ded_reg_map = {}
        ded_val_cnt = {}
        for core, prog in mcg.progs.items():
            for pid, proc in enumerate(prog.procs):
                for task in proc.tasks:
                    consumers = mcg.global_p2c[core].get(task.label, [])
                    has_local_nl = (
                        core == _base.NPUCore.NEULINK
                        and len(mcg.local_p2c[core].get(task.label, [])) > 0
                    )
                    if not consumers and not has_local_nl:
                        continue
                    involves_nl = (core == _base.NPUCore.NEULINK) or any(
                        c_core == _base.NPUCore.NEULINK for c_core, _ in consumers
                    )
                    if not involves_nl:
                        continue
                    new_syncs = []
                    for s in sync_info[core][task.label].global_sync:
                        if core == _base.NPUCore.NEULINK:
                            reg = s.addr
                        else:
                            key = (core, pid, s.updater)
                            if key not in ded_reg_map:
                                assert next_reg < _spec.USER_SIGNAL_BASE, (
                                    f"Exceeded USER_SIGNAL_BASE ({next_reg} >= {_spec.USER_SIGNAL_BASE})"
                                )
                                ded_reg_map[key] = next_reg
                                next_reg += 1
                            reg = ded_reg_map[key]
                        ded_val_cnt[reg] = ded_val_cnt.get(reg, 0) + 1
                        new_syncs.append(
                            _bt.SyncInfo(
                                _bt.SyncGroup.GLOBAL,
                                reg,
                                ded_val_cnt[reg],
                                addr_base=s.addr_base,
                                generation_block=None,
                                updater=s.updater,
                            )
                        )
                    sync_info[core][task.label].global_sync = new_syncs
        return sync_info, next_reg

    _patched_transform._p4_supergraph_hook = True
    _pt_mod.transform = _patched_transform
    _asm_mod.multicore_dep_analysis = _patched_multicore_dep_analysis


def _slice_bank(bank, idx: int):
    return bank[idx : idx + 1].reshape(*bank.shape[1:])


def _assert_bank_lt_4gib(*tensors):
    for t in tensors:
        if t is not None:
            nbytes = (t.shape_size * t.dtype.num_bits) // 8
            assert nbytes < (1 << 32), f"Bank {t.name} exceeds 4 GiB hard limit: {nbytes}"


def make_mtp_3l_super(run_mode: ax.RunMode, dump_path: Path, batched: bool = False, head_top256: bool = False):
    """Build 3L DSpark MTP + MTP Head Super-Graph (4 launches -> 1 launch).

    Input initial state (`residual, incoming_pre, prev_branch, prev_post, prev_comb`) is
    strictly read-only; layer 0 writes `(residual_out, next_pre, post, comb, partial_moe)`
    and layers 1..2 update `(residual_out, next_pre, post, comb, partial_moe)` via `mid_*`.
    """
    if batched:
        from models.deepseek_v4_1_flash.kernels.dspark_mtp_batched_opt import (
            dspark_mtp_attn_batched_m5,
            dspark_mtp_moe_batched_m5,
        )

    def _mtp_body(
        residual, incoming_pre, prev_branch, prev_post, prev_comb,
        mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
        residual_out, next_pre, post, comb, partial_moe,
        cos, sin, valid,
        window_kv_b, window_valid_b,
        a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
        wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
        woa_b, soa_b, wob_b, sob_b, sink_b,
        m_hc_b, m_base_b, m_gain_b, m_norm_b,
        router_shared_gate_up_b, router_shared_scale_b, bias_b,
        shared_down_b, shared_down_scale_b,
        expert_gate_up_b, expert_gate_up_scale_b,
        expert_down_b, expert_down_scale_b, router_bf16_b,
        head_norm, head_weight, head_scale,
        rank,

        even_s1_b, even_s1_a, even_s2_b, even_s2_a,
        odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
        chip_id: int = 0,
        out_logits=None,
        out_top256_val=None,
        out_top256_idx=None,
        vocab_offset: int = 0,
    ):
        e_cnt = expert_gate_up_b.shape[0] // 3
        _assert_bank_lt_4gib(
            window_kv_b, wqa_b, wqb_b, wkv_b, woa_b, wob_b,
            router_shared_gate_up_b, shared_down_b, expert_gate_up_b, expert_down_b,
        )
        streams = (ax.parallel.stream(), ax.parallel.stream())

        for i in range(3):
            in_res = residual if i == 0 else residual_out
            in_pre = incoming_pre if i == 0 else next_pre
            in_br = prev_branch if i == 0 else partial_moe
            in_post = prev_post if i == 0 else post
            in_comb = prev_comb if i == 0 else comb

            if batched:
                dspark_mtp_attn_batched_m5(
                    residual=in_res, incoming_pre=in_pre, cos=cos, sin=sin,
                    window_kv=_slice_bank(window_kv_b, i), window_valid=_slice_bank(window_valid_b, i),
                    hc=_slice_bank(a_hc_b, i), hc_scale=_slice_bank(a_hc_scale_b, i) if a_hc_scale_b is not None else None,
                    base=_slice_bank(a_base_b, i), gain=_slice_bank(a_gain_b, i), norm=_slice_bank(a_norm_b, i),
                    wqa=_slice_bank(wqa_b, i), sqa=_slice_bank(sqa_b, i), nq=_slice_bank(nq_b, i),
                    wqb=_slice_bank(wqb_b, i), sqb=_slice_bank(sqb_b, i),
                    wkv=_slice_bank(wkv_b, i), skv=_slice_bank(skv_b, i), nkv=_slice_bank(nkv_b, i),
                    woa=_slice_bank(woa_b, i), soa=_slice_bank(soa_b, i),
                    wob=_slice_bank(wob_b, i), sob=_slice_bank(sob_b, i), sink=_slice_bank(sink_b, i),
                    partial=partial_attn, post=mid_post, comb=mid_comb, next_pre=mid_pre,
                    prev_branch=in_br, prev_post=in_post, prev_comb=in_comb,
                    residual_out=mid_residual,
                )
            else:
                dspark_mtp_attn_c4.func(
                    residual=in_res, incoming_pre=in_pre, cos=cos, sin=sin,
                    window_kv=_slice_bank(window_kv_b, i), window_valid=_slice_bank(window_valid_b, i),
                    hc=_slice_bank(a_hc_b, i), hc_scale=_slice_bank(a_hc_scale_b, i) if a_hc_scale_b is not None else None,
                    base=_slice_bank(a_base_b, i), gain=_slice_bank(a_gain_b, i), norm=_slice_bank(a_norm_b, i),
                    wqa=_slice_bank(wqa_b, i), sqa=_slice_bank(sqa_b, i), nq=_slice_bank(nq_b, i),
                    wqb=_slice_bank(wqb_b, i), sqb=_slice_bank(sqb_b, i),
                    wkv=_slice_bank(wkv_b, i), skv=_slice_bank(skv_b, i), nkv=_slice_bank(nkv_b, i),
                    woa=_slice_bank(woa_b, i), soa=_slice_bank(soa_b, i),
                    wob=_slice_bank(wob_b, i), sob=_slice_bank(sob_b, i), sink=_slice_bank(sink_b, i),
                    partial=partial_attn, post=mid_post, comb=mid_comb, next_pre=mid_pre,
                    prev_branch=in_br, prev_post=in_post, prev_comb=in_comb,
                    residual_out=mid_residual,
                )

            neulink_all_reduce_pingpong_bf16(
                partial_attn,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="even", streams=streams,
            )

            if batched:
                dspark_mtp_moe_batched_m5(
                    residual=mid_residual, incoming_pre=mid_pre, valid=valid,
                    hc=_slice_bank(m_hc_b, i), hc_scale=None,
                    base=_slice_bank(m_base_b, i), gain=_slice_bank(m_gain_b, i), norm=_slice_bank(m_norm_b, i),
                    router_bf16=_slice_bank(router_bf16_b, i) if router_bf16_b is not None else None,
                    bias=_slice_bank(bias_b, i),
                    router_shared_gate_up=_slice_bank(router_shared_gate_up_b, i),
                    router_shared_scale=_slice_bank(router_shared_scale_b, i),
                    shared_down=_slice_bank(shared_down_b, i), shared_down_scale=_slice_bank(shared_down_scale_b, i),
                    expert_gate_up=expert_gate_up_b[i * e_cnt : (i + 1) * e_cnt],
                    expert_gate_up_scale=expert_gate_up_scale_b[i * e_cnt : (i + 1) * e_cnt],
                    expert_down=expert_down_b[i * e_cnt : (i + 1) * e_cnt],
                    expert_down_scale=expert_down_scale_b[i * e_cnt : (i + 1) * e_cnt],
                    partial=partial_moe, post=post, comb=comb, next_pre=next_pre,
                    rank=rank, top_k=3, prev_branch=partial_attn, prev_post=mid_post,
                    prev_comb=mid_comb, residual_out=residual_out,
                )
            else:
                moe_opt.func(
                    residual=mid_residual, incoming_pre=mid_pre, valid=valid,
                    hc=_slice_bank(m_hc_b, i), hc_scale=None,
                    base=_slice_bank(m_base_b, i), gain=_slice_bank(m_gain_b, i), norm=_slice_bank(m_norm_b, i),
                    router_shared_gate_up=_slice_bank(router_shared_gate_up_b, i),
                    router_shared_scale=_slice_bank(router_shared_scale_b, i),
                    bias=_slice_bank(bias_b, i),
                    shared_down=_slice_bank(shared_down_b, i), shared_down_scale=_slice_bank(shared_down_scale_b, i),
                    expert_gate_up=expert_gate_up_b[i * e_cnt : (i + 1) * e_cnt],
                    expert_gate_up_scale=expert_gate_up_scale_b[i * e_cnt : (i + 1) * e_cnt],
                    expert_down=expert_down_b[i * e_cnt : (i + 1) * e_cnt],
                    expert_down_scale=expert_down_scale_b[i * e_cnt : (i + 1) * e_cnt],
                    partial=partial_moe, post=post, comb=comb, next_pre=next_pre,
                    rank=rank, tmp_x=None, prev_branch=partial_attn, prev_post=mid_post,
                    prev_comb=mid_comb, residual_out=residual_out,
                    opt_k_prefetch=False, opt_k_prefetch_routed=False, opt_tiled_mhc=False,
                    opt_lanes16=False, opt_lanes32=True, opt_mhc_ksplit=None,
                    opt_merge_down_spans=None, opt_prune_ratio=0.0, top_k=3,
                    router_bf16=_slice_bank(router_bf16_b, i) if router_bf16_b is not None else None,
                )

            neulink_all_reduce_pingpong_bf16(
                partial_moe,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="odd", streams=streams,
            )

        if head_top256:
            dsv41_final_mhc_lm_head_c4.func(
                residual=residual_out, incoming_pre=next_pre,
                norm_weight=head_norm, head_weight=head_weight, head_scale=head_scale,
                out_logits=None, local_max_val=None, local_argmax=None, vocab_offset=vocab_offset,
                prev_branch=partial_moe, prev_post=post, prev_comb=comb,
                local_topk_val=out_top256_val, local_topk_idx=out_top256_idx, topk_per_core=64,
            )
            return out_top256_val, out_top256_idx
        dsv41_final_mhc_lm_head_c4.func(
            residual=residual_out, incoming_pre=next_pre,
            norm_weight=head_norm, head_weight=head_weight, head_scale=head_scale,
            out_logits=out_logits, local_max_val=None, local_argmax=None, vocab_offset=vocab_offset,
            prev_branch=partial_moe, prev_post=post, prev_comb=comb,
        )
        return out_logits


    if head_top256:
        @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
        def mtp_3l_super_top256(
            residual, incoming_pre, prev_branch, prev_post, prev_comb,
            mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
            residual_out, next_pre, post, comb, partial_moe,
            cos, sin, valid,
            window_kv_b, window_valid_b,
            a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
            wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
            woa_b, soa_b, wob_b, sob_b, sink_b,
            m_hc_b, m_base_b, m_gain_b, m_norm_b,
            router_shared_gate_up_b, router_shared_scale_b, bias_b,
            shared_down_b, shared_down_scale_b,
            expert_gate_up_b, expert_gate_up_scale_b,
            expert_down_b, expert_down_scale_b, router_bf16_b,
            head_norm, head_weight, head_scale,
            rank,
            out_top256_val, out_top256_idx,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
            vocab_offset: int = 0,
        ):
            _mtp_body(
                residual, incoming_pre, prev_branch, prev_post, prev_comb,
                mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
                residual_out, next_pre, post, comb, partial_moe,
                cos, sin, valid,
                window_kv_b, window_valid_b,
                a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
                wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
                woa_b, soa_b, wob_b, sob_b, sink_b,
                m_hc_b, m_base_b, m_gain_b, m_norm_b,
                router_shared_gate_up_b, router_shared_scale_b, bias_b,
                shared_down_b, shared_down_scale_b,
                expert_gate_up_b, expert_gate_up_scale_b,
                expert_down_b, expert_down_scale_b, router_bf16_b,
                head_norm, head_weight, head_scale,
                rank,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                chip_id=chip_id, out_logits=None,
                out_top256_val=out_top256_val, out_top256_idx=out_top256_idx,
                vocab_offset=vocab_offset,
            )
            return out_top256_val, out_top256_idx
        return mtp_3l_super_top256

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
    def mtp_3l_super(
        residual, incoming_pre, prev_branch, prev_post, prev_comb,
        mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
        residual_out, next_pre, post, comb, partial_moe,
        cos, sin, valid,
        window_kv_b, window_valid_b,
        a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
        wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
        woa_b, soa_b, wob_b, sob_b, sink_b,
        m_hc_b, m_base_b, m_gain_b, m_norm_b,
        router_shared_gate_up_b, router_shared_scale_b, bias_b,
        shared_down_b, shared_down_scale_b,
        expert_gate_up_b, expert_gate_up_scale_b,
        expert_down_b, expert_down_scale_b, router_bf16_b,
        head_norm, head_weight, head_scale,
        rank,
        out_logits,
        even_s1_b, even_s1_a, even_s2_b, even_s2_a,
        odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
        chip_id: int = 0,
        vocab_offset: int = 0,
    ):
        _mtp_body(
            residual, incoming_pre, prev_branch, prev_post, prev_comb,
            mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
            residual_out, next_pre, post, comb, partial_moe,
            cos, sin, valid,
            window_kv_b, window_valid_b,
            a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
            wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
            woa_b, soa_b, wob_b, sob_b, sink_b,
            m_hc_b, m_base_b, m_gain_b, m_norm_b,
            router_shared_gate_up_b, router_shared_scale_b, bias_b,
            shared_down_b, shared_down_scale_b,
            expert_gate_up_b, expert_gate_up_scale_b,
            expert_down_b, expert_down_scale_b, router_bf16_b,
            head_norm, head_weight, head_scale,
            rank,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id=chip_id, out_logits=out_logits,
            out_top256_val=None, out_top256_idx=None,
            vocab_offset=vocab_offset,
        )
        return out_logits
    return mtp_3l_super


def make_backbone_superblock(
    run_mode: ax.RunMode,
    dump_path: Path,
    layer_modes: Sequence[str],
    *,
    with_carry: bool = False,
    with_tap: bool = False,
):
    """Build K-layer unrolled backbone Super-Block (`K` layers -> 1 launch).

    - Per-layer common weights and SWA KV are passed as `[K, ...]` banks (experts as `[K*E, ...]`).
    - Source-layer compression/indexer weights (`wc..sh`) are passed once for layer 0 only.
    - When `with_tap=True` (L36..39, K=4), layers 1/2/3 (`L37/38/39`) write post-attention
      `mid_residual` directly into `tap0/tap1/tap2` (zero D2D copy).
    """
    k_layers = len(layer_modes)
    assert k_layers >= 2
    if with_tap:
        assert k_layers == 4, "with_tap is defined for 4-layer tail block L36..39"

    def _run_body(
        residual, incoming_pre, prev_branch, prev_post, prev_comb,
        mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
        residual_out, next_pre, post, comb, partial_moe,
        positions, cos, sin, swa_base, swa_write_dest, main_base,
        pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
        a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
        wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
        woa_b, soa_b, wob_b, sob_b, sink_b,
        wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
        swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
        ratio, cap_per_seq, valid_lengths,
        carry_pool, verify_carry,
        tap0, tap1, tap2,
        valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
        router_shared_gate_up_b, router_shared_scale_b, bias_b,
        shared_down_b, shared_down_scale_b,
        expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
        expert_down_b, expert_down_scale_b,
        rank, router_bf16_b,
        even_s1_b, even_s1_a, even_s2_b, even_s2_a,
        odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
        chip_id,
        swa_0=None, swa_1=None, swa_2=None, swa_3=None,
        swa_scale_0=None, swa_scale_1=None, swa_scale_2=None, swa_scale_3=None,
        swa_start_0=None, swa_start_1=None, swa_start_2=None, swa_start_3=None,
        swa_scale_start_0=None, swa_scale_start_1=None, swa_scale_start_2=None, swa_scale_start_3=None,
        main_start_addr=None, main_scale_start_addr=None,
        index_start_addr=None, index_scale_start_addr=None,
    ):
        split_gu = (expert_gate_up_b1 is not None)
        e_cnt = expert_down_b.shape[0] // k_layers
        k0 = expert_gate_up_b0.shape[0] // e_cnt
        _assert_bank_lt_4gib(
            swa_b, swa_scale_b, wqa_b, wqb_b, wkv_b, woa_b, wob_b,
            router_shared_gate_up_b, shared_down_b,
            expert_gate_up_b0, expert_gate_up_b1, expert_down_b,
        )
        streams = (ax.parallel.stream(), ax.parallel.stream())
        taps = (None, tap0, tap1, tap2) if with_tap else (None,) * k_layers
        swa_views = (swa_0, swa_1, swa_2, swa_3)
        swa_sc_views = (swa_scale_0, swa_scale_1, swa_scale_2, swa_scale_3)
        swa_starts = (swa_start_0, swa_start_1, swa_start_2, swa_start_3)
        swa_sc_starts = (swa_scale_start_0, swa_scale_start_1, swa_scale_start_2, swa_scale_start_3)

        for i, lmode in enumerate(layer_modes):
            in_res = residual if i == 0 else residual_out
            in_pre = incoming_pre if i == 0 else next_pre
            in_br = prev_branch if i == 0 else partial_moe
            in_post = prev_post if i == 0 else post
            in_comb = prev_comb if i == 0 else comb
            mid_res_i = taps[i] if taps[i] is not None else mid_residual

            use_src = (i == 0)
            attention_batched_opt.func(
                residual=in_res, incoming_pre=in_pre, positions=positions, cos=cos, sin=sin,
                swa_base=swa_base, swa_write_dest=swa_write_dest, main_base=main_base,
                pair_a_idx=pair_a_idx, pair_b_idx=pair_b_idx, main_write_dest=main_write_dest,
                ccos=ccos, csin=csin,
                hc=_slice_bank(a_hc_b, i), hc_scale=_slice_bank(a_hc_scale_b, i) if a_hc_scale_b is not None else None,
                base=_slice_bank(a_base_b, i), gain=_slice_bank(a_gain_b, i), norm=_slice_bank(a_norm_b, i),
                wqa=_slice_bank(wqa_b, i), sqa=_slice_bank(sqa_b, i), nq=_slice_bank(nq_b, i),
                wqb=_slice_bank(wqb_b, i), sqb=_slice_bank(sqb_b, i),
                wkv=_slice_bank(wkv_b, i), skv=_slice_bank(skv_b, i), nkv=_slice_bank(nkv_b, i),
                woa=_slice_bank(woa_b, i), soa=_slice_bank(soa_b, i),
                wob=_slice_bank(wob_b, i), sob=_slice_bank(sob_b, i), sink=_slice_bank(sink_b, i),
                wc=wc if use_src else None, sc=sc if use_src else None,
                wg=wg if use_src else None, sg=sg if use_src else None, nc=nc if use_src else None,
                wk=wk if use_src else None, sk=sk if use_src else None, nk=nk if use_src else None,
                wi=wi if use_src else None, si=si if use_src else None,
                wh=wh if use_src else None, sh=sh if use_src else None,
                swa=swa_views[i] if swa_views[i] is not None else _slice_bank(swa_b, i),
                swa_scale=swa_sc_views[i] if swa_sc_views[i] is not None else _slice_bank(swa_scale_b, i),
                main=main, main_scale=main_scale, index=index, index_scale=index_scale,
                selected=selected, blocks=blocks,
                partial=partial_attn, post=mid_post, comb=mid_comb, next_pre=mid_pre,
                mode=lmode, ratio=ratio, cap_per_seq=cap_per_seq, valid_lengths=valid_lengths,
                prev_branch=in_br, prev_post=in_post, prev_comb=in_comb,
                residual_out=mid_res_i,
                carry_pool=carry_pool if (with_carry and i == 0) else None,
                verify_carry=verify_carry if (with_carry and i == 0) else None,
                opt_prefetch_proj=True, opt_proj_slab=256,
                swa_start_addr=swa_starts[i],
                swa_scale_start_addr=swa_sc_starts[i],
                main_start_addr=main_start_addr if lmode != "swa" else None,
                main_scale_start_addr=main_scale_start_addr if lmode != "swa" else None,
                index_start_addr=index_start_addr if use_src and lmode in ("full", "publish", "reindex") else None,
                index_scale_start_addr=index_scale_start_addr if use_src and lmode in ("full", "publish", "reindex") else None,
            )
            neulink_all_reduce_pingpong_bf16(
                partial_attn,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="even", streams=streams,
            )
            moe_opt.func(
                residual=mid_res_i, incoming_pre=mid_pre, valid=valid,
                hc=_slice_bank(m_hc_b, i), hc_scale=_slice_bank(m_hc_scale_b, i) if m_hc_scale_b is not None else None,
                base=_slice_bank(m_base_b, i), gain=_slice_bank(m_gain_b, i), norm=_slice_bank(m_norm_b, i),
                router_shared_gate_up=_slice_bank(router_shared_gate_up_b, i),
                router_shared_scale=_slice_bank(router_shared_scale_b, i),
                bias=_slice_bank(bias_b, i),
                shared_down=_slice_bank(shared_down_b, i), shared_down_scale=_slice_bank(shared_down_scale_b, i),
                expert_gate_up=(
                    expert_gate_up_b0[i * e_cnt : (i + 1) * e_cnt]
                    if (not split_gu or i < k0)
                    else expert_gate_up_b1[(i - k0) * e_cnt : (i - k0 + 1) * e_cnt]
                ),
                expert_gate_up_scale=expert_gate_up_scale_b[i * e_cnt : (i + 1) * e_cnt],
                expert_down=expert_down_b[i * e_cnt : (i + 1) * e_cnt],
                expert_down_scale=expert_down_scale_b[i * e_cnt : (i + 1) * e_cnt],
                partial=partial_moe, post=post, comb=comb, next_pre=next_pre,
                rank=rank, tmp_x=None, prev_branch=partial_attn, prev_post=mid_post,
                prev_comb=mid_comb, residual_out=residual_out,
                opt_k_prefetch=False, opt_k_prefetch_routed=False, opt_tiled_mhc=False,
                opt_lanes16=False, opt_lanes32=True, opt_mhc_ksplit=None,
                opt_merge_down_spans=None, opt_prune_ratio=0.0, top_k=6,
                router_bf16=_slice_bank(router_bf16_b, i) if router_bf16_b is not None else None,
            )
            neulink_all_reduce_pingpong_bf16(
                partial_moe,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                rank=chip_id, parity="odd", streams=streams,
            )

        if with_tap:
            return partial_moe, next_pre, post, comb, residual_out, tap0, tap1, tap2
        return partial_moe, next_pre, post, comb, residual_out

    if with_carry:
        @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
        def sb_carry(
            residual, incoming_pre, prev_branch, prev_post, prev_comb,
            mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
            residual_out, next_pre, post, comb, partial_moe,
            positions, cos, sin, swa_base, swa_write_dest, main_base,
            pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
            a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
            wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
            woa_b, soa_b, wob_b, sob_b, sink_b,
            wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
            swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
            ratio, cap_per_seq, valid_lengths, carry_pool, verify_carry,
            valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
            router_shared_gate_up_b, router_shared_scale_b, bias_b,
            shared_down_b, shared_down_scale_b,
            expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
            expert_down_b, expert_down_scale_b,
            rank, router_bf16_b,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
            swa_0=None, swa_1=None, swa_2=None, swa_3=None,
            swa_scale_0=None, swa_scale_1=None, swa_scale_2=None, swa_scale_3=None,
            swa_start_0=None, swa_start_1=None, swa_start_2=None, swa_start_3=None,
            swa_scale_start_0=None, swa_scale_start_1=None, swa_scale_start_2=None, swa_scale_start_3=None,
            main_start_addr=None, main_scale_start_addr=None,
            index_start_addr=None, index_scale_start_addr=None,
        ):
            _run_body(
                residual, incoming_pre, prev_branch, prev_post, prev_comb,
                mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
                residual_out, next_pre, post, comb, partial_moe,
                positions, cos, sin, swa_base, swa_write_dest, main_base,
                pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
                a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
                wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
                woa_b, soa_b, wob_b, sob_b, sink_b,
                wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
                swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
                ratio, cap_per_seq, valid_lengths, carry_pool, verify_carry,
                None, None, None,
                valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
                router_shared_gate_up_b, router_shared_scale_b, bias_b,
                shared_down_b, shared_down_scale_b,
                expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
                expert_down_b, expert_down_scale_b,
                rank, router_bf16_b,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                chip_id,
                swa_0=swa_0, swa_1=swa_1, swa_2=swa_2, swa_3=swa_3,
                swa_scale_0=swa_scale_0, swa_scale_1=swa_scale_1, swa_scale_2=swa_scale_2, swa_scale_3=swa_scale_3,
                swa_start_0=swa_start_0, swa_start_1=swa_start_1, swa_start_2=swa_start_2, swa_start_3=swa_start_3,
                swa_scale_start_0=swa_scale_start_0, swa_scale_start_1=swa_scale_start_1,
                swa_scale_start_2=swa_scale_start_2, swa_scale_start_3=swa_scale_start_3,
                main_start_addr=main_start_addr, main_scale_start_addr=main_scale_start_addr,
                index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
            )
            return partial_moe, next_pre, post, comb, residual_out
        return sb_carry

    if with_tap:
        @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
        def sb_tap(
            residual, incoming_pre, prev_branch, prev_post, prev_comb,
            mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
            residual_out, next_pre, post, comb, partial_moe,
            tap0, tap1, tap2,
            positions, cos, sin, swa_base, swa_write_dest, main_base,
            pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
            a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
            wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
            woa_b, soa_b, wob_b, sob_b, sink_b,
            wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
            swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
            ratio, cap_per_seq, valid_lengths,
            valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
            router_shared_gate_up_b, router_shared_scale_b, bias_b,
            shared_down_b, shared_down_scale_b,
            expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
            expert_down_b, expert_down_scale_b,
            rank, router_bf16_b,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id: int = 0,
            swa_0=None, swa_1=None, swa_2=None, swa_3=None,
            swa_scale_0=None, swa_scale_1=None, swa_scale_2=None, swa_scale_3=None,
            swa_start_0=None, swa_start_1=None, swa_start_2=None, swa_start_3=None,
            swa_scale_start_0=None, swa_scale_start_1=None, swa_scale_start_2=None, swa_scale_start_3=None,
            main_start_addr=None, main_scale_start_addr=None,
            index_start_addr=None, index_scale_start_addr=None,
        ):
            _run_body(
                residual, incoming_pre, prev_branch, prev_post, prev_comb,
                mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
                residual_out, next_pre, post, comb, partial_moe,
                positions, cos, sin, swa_base, swa_write_dest, main_base,
                pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
                a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
                wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
                woa_b, soa_b, wob_b, sob_b, sink_b,
                wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
                swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
                ratio, cap_per_seq, valid_lengths, None, None,
                tap0, tap1, tap2,
                valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
                router_shared_gate_up_b, router_shared_scale_b, bias_b,
                shared_down_b, shared_down_scale_b,
                expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
                expert_down_b, expert_down_scale_b,
                rank, router_bf16_b,
                even_s1_b, even_s1_a, even_s2_b, even_s2_a,
                odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
                chip_id,
                swa_0=swa_0, swa_1=swa_1, swa_2=swa_2, swa_3=swa_3,
                swa_scale_0=swa_scale_0, swa_scale_1=swa_scale_1, swa_scale_2=swa_scale_2, swa_scale_3=swa_scale_3,
                swa_start_0=swa_start_0, swa_start_1=swa_start_1, swa_start_2=swa_start_2, swa_start_3=swa_start_3,
                swa_scale_start_0=swa_scale_start_0, swa_scale_start_1=swa_scale_start_1,
                swa_scale_start_2=swa_scale_start_2, swa_scale_start_3=swa_scale_start_3,
                main_start_addr=main_start_addr, main_scale_start_addr=main_scale_start_addr,
                index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
            )
            return partial_moe, next_pre, post, comb, residual_out, tap0, tap1, tap2
        return sb_tap

    @ax.builder(run_mode=run_mode, enable_cache=False, check=ax.Check.NO_CHECK, dump_path=dump_path)
    def sb_plain(
        residual, incoming_pre, prev_branch, prev_post, prev_comb,
        mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
        residual_out, next_pre, post, comb, partial_moe,
        positions, cos, sin, swa_base, swa_write_dest, main_base,
        pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
        a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
        wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
        woa_b, soa_b, wob_b, sob_b, sink_b,
        wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
        swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
        ratio, cap_per_seq, valid_lengths,
        valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
        router_shared_gate_up_b, router_shared_scale_b, bias_b,
        shared_down_b, shared_down_scale_b,
        expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
        expert_down_b, expert_down_scale_b,
        rank, router_bf16_b,
        even_s1_b, even_s1_a, even_s2_b, even_s2_a,
        odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
        chip_id: int = 0,
        swa_0=None, swa_1=None, swa_2=None, swa_3=None,
        swa_scale_0=None, swa_scale_1=None, swa_scale_2=None, swa_scale_3=None,
        swa_start_0=None, swa_start_1=None, swa_start_2=None, swa_start_3=None,
        swa_scale_start_0=None, swa_scale_start_1=None, swa_scale_start_2=None, swa_scale_start_3=None,
        main_start_addr=None, main_scale_start_addr=None,
        index_start_addr=None, index_scale_start_addr=None,
    ):
        _run_body(
            residual, incoming_pre, prev_branch, prev_post, prev_comb,
            mid_residual, mid_pre, mid_post, mid_comb, partial_attn,
            residual_out, next_pre, post, comb, partial_moe,
            positions, cos, sin, swa_base, swa_write_dest, main_base,
            pair_a_idx, pair_b_idx, main_write_dest, ccos, csin,
            a_hc_b, a_hc_scale_b, a_base_b, a_gain_b, a_norm_b,
            wqa_b, sqa_b, nq_b, wqb_b, sqb_b, wkv_b, skv_b, nkv_b,
            woa_b, soa_b, wob_b, sob_b, sink_b,
            wc, sc, wg, sg, nc, wk, sk, nk, wi, si, wh, sh,
            swa_b, swa_scale_b, main, main_scale, index, index_scale, selected, blocks,
            ratio, cap_per_seq, valid_lengths, None, None,
            None, None, None,
            valid, m_hc_b, m_hc_scale_b, m_base_b, m_gain_b, m_norm_b,
            router_shared_gate_up_b, router_shared_scale_b, bias_b,
            shared_down_b, shared_down_scale_b,
            expert_gate_up_b0, expert_gate_up_b1, expert_gate_up_scale_b,
            expert_down_b, expert_down_scale_b,
            rank, router_bf16_b,
            even_s1_b, even_s1_a, even_s2_b, even_s2_a,
            odd_s1_b, odd_s1_a, odd_s2_b, odd_s2_a,
            chip_id,
            swa_0=swa_0, swa_1=swa_1, swa_2=swa_2, swa_3=swa_3,
            swa_scale_0=swa_scale_0, swa_scale_1=swa_scale_1, swa_scale_2=swa_scale_2, swa_scale_3=swa_scale_3,
            swa_start_0=swa_start_0, swa_start_1=swa_start_1, swa_start_2=swa_start_2, swa_start_3=swa_start_3,
            swa_scale_start_0=swa_scale_start_0, swa_scale_start_1=swa_scale_start_1,
            swa_scale_start_2=swa_scale_start_2, swa_scale_start_3=swa_scale_start_3,
            main_start_addr=main_start_addr, main_scale_start_addr=main_scale_start_addr,
            index_start_addr=index_start_addr, index_scale_start_addr=index_scale_start_addr,
        )
        return partial_moe, next_pre, post, comb, residual_out
    return sb_plain
