"""Route-K 4-chip NeuLink AXDSL compilation & multi-chip N0 PyRun verification.

Verifies all three in-graph Route-K collectives in collectives_c4.py:
  1. dual_ring_all_gather_bf16
  2. dual_ring_all_reduce_sum_bf16 (dual_ring_all_gather + 4-core reduce_slots_fp32_to_bf16)
  3. dual_ring_reduce_scatter_sum_bf16 (exchange + 4-core reduce_slots_fp32_to_bf16)

Checks both:
  - 4-process SPMD PyRun execution with N0 bitwise equivalence (torch.equal)
    across all 4 chips against the reference dual-ring / reduce-scatter schedules.
  - Real 4-chip AX8860 hardware compilation (`compile_for_1_chip` + NeuLink assembler)
    for every rank `chip_id in {0, 1, 2, 3}`, confirming valid NeuLink channels and
    assembled `.axmodel` microcode with zero compiler errors.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from models.deepseek_v4_1_flash.kernels.collectives_c4 import (
    dual_ring_all_gather_bf16,
    dual_ring_all_reduce_sum_bf16,
    dual_ring_reduce_scatter_exchange_bf16,
    dual_ring_reduce_scatter_sum_bf16,
    reduce_slots_fp32_to_bf16,
    simulate_dual_ring_all_gather,
    simulate_dual_ring_all_reduce_bf16,
    simulate_dual_ring_reduce_scatter_bf16,
)

WORLD = 4
ROWS = 8
HIDDEN = 5120
PYRUN_HIDDEN = 256


def _pyrun_worker(rank: int, kind: str, run_id: str, work_dir: str):
    os.environ["DSL_RUN_ID"] = run_id
    torch.set_num_threads(1)
    import axnn.dsl as ax
    from axnn.dsl import fake_axshmem

    ax.init(chip_num=WORLD, chip_id=rank)
    root = Path(work_dir)
    inp = torch.load(root / f"in_{rank}.pt", weights_only=True)
    ref = torch.load(root / f"ref_{rank}.pt", weights_only=True)
    rows, hidden = inp.shape[-2], inp.shape[-1]

    @ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False, dump_path=root / "dump_ag")
    def _ag(shared_slots, left_sig, right_sig, chip_id, card_size):
        dual_ring_all_gather_bf16(shared_slots, left_sig, right_sig, chip_id=chip_id, card_size=card_size)
        return ()

    @ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False, dump_path=root / "dump_rs")
    def _rs(send_slots, recv_slots, sig1, sig2, sig3, chip_id, card_size):
        dual_ring_reduce_scatter_exchange_bf16(
            send_slots, recv_slots, (sig1, sig2, sig3), chip_id=chip_id, card_size=card_size
        )
        return ()

    @ax.builder(run_mode=ax.RunMode.PYRUN, enable_cache=False, dump_path=root / "dump_red")
    def _red(slots, out, card_size):
        reduce_slots_fp32_to_bf16(slots, out, card_size=card_size)
        return out

    if kind == "all_gather":
        slots = fake_axshmem.shmem_create_tensor((WORLD, rows, hidden), inp.dtype)
        slots[rank].copy_(inp[0])
        _ag[1](slots, fake_axshmem.shmem_create_signal(0), fake_axshmem.shmem_create_signal(0), rank, WORLD)
        got = slots
    elif kind == "all_reduce":
        slots = fake_axshmem.shmem_create_tensor((WORLD, rows, hidden), inp.dtype)
        slots[rank].copy_(inp[0])
        _ag[1](slots, fake_axshmem.shmem_create_signal(0), fake_axshmem.shmem_create_signal(0), rank, WORLD)
        out = torch.empty((1, rows, hidden), dtype=inp.dtype)
        ax.init(chip_num=1, chip_id=0)
        _red[4](slots, out, WORLD)
        got = out[0]
    else:
        send_slots = fake_axshmem.shmem_create_tensor((WORLD, rows, hidden), inp.dtype)
        send_slots.copy_(inp)
        recv_slots = fake_axshmem.shmem_create_tensor((WORLD, rows, hidden), inp.dtype)
        recv_slots[rank].copy_(inp[rank])
        _rs[1](
            send_slots,
            recv_slots,
            fake_axshmem.shmem_create_signal(0),
            fake_axshmem.shmem_create_signal(0),
            fake_axshmem.shmem_create_signal(0),
            rank,
            WORLD,
        )
        out = torch.empty((1, rows, hidden), dtype=inp.dtype)
        ax.init(chip_num=1, chip_id=0)
        _red[4](recv_slots, out, WORLD)
        got = out[0]

    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16)), (
        f"{kind} rank={rank} mismatch: max_diff={(got.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("kind", ["all_gather", "all_reduce", "reduce_scatter"])
def test_route_k_4chip_pyrun_n0_exact(tmp_path, kind):
    """4-process SPMD PyRun execution verifies exact N0 bit equality across all 4 chips."""
    torch.manual_seed(1234)
    if kind == "all_gather":
        inputs = [torch.randn((1, ROWS, PYRUN_HIDDEN), dtype=torch.bfloat16) for _ in range(WORLD)]
        refs = simulate_dual_ring_all_gather([x[0] for x in inputs])
    elif kind == "all_reduce":
        inputs = [torch.randn((1, ROWS, PYRUN_HIDDEN), dtype=torch.bfloat16) for _ in range(WORLD)]
        refs = simulate_dual_ring_all_reduce_bf16([x[0] for x in inputs])
    else:
        inputs = [torch.randn((WORLD, ROWS, PYRUN_HIDDEN), dtype=torch.bfloat16) for _ in range(WORLD)]
        refs = simulate_dual_ring_reduce_scatter_bf16(inputs)

    for r in range(WORLD):
        torch.save(inputs[r], tmp_path / f"in_{r}.pt")
        torch.save(refs[r], tmp_path / f"ref_{r}.pt")

    run_id = f"route_k_pyrun_{kind}_{os.getpid()}"
    torch.multiprocessing.spawn(_pyrun_worker, args=(kind, run_id, str(tmp_path)), nprocs=WORLD)


@pytest.mark.parametrize("kind", ["all_gather", "all_reduce", "reduce_scatter"])
def test_route_k_4chip_ax8860_neulink_compile(tmp_path, kind):
    """Compile every rank (chip_id=0..3) through the real AX8860 NeuLink backend."""
    import axnn.dsl as ax
    from axnn.backend import get_backend
    from axnn.backend.base import NPUCore
    from axnn.dsl import fake_axshmem
    from axnn.dsl.ctx import ctx

    for rank in range(WORLD):
        ax.init(chip_num=WORLD, chip_id=rank)
        rank_dir = tmp_path / f"{kind}_chip_{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)

        if kind == "all_gather":

            @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=rank_dir)
            def _k(shared_slots, left_sig, right_sig, chip_id, card_size):
                dual_ring_all_gather_bf16(shared_slots, left_sig, right_sig, chip_id=chip_id, card_size=card_size)
                return shared_slots

            launcher = _k[1]
            args = (
                fake_axshmem.shmem_create_tensor((WORLD, ROWS, HIDDEN), torch.bfloat16),
                fake_axshmem.shmem_create_signal(0),
                fake_axshmem.shmem_create_signal(0),
                rank,
                WORLD,
            )
        elif kind == "all_reduce":

            @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=rank_dir)
            def _k(local_out, shared_slots, left_sig, right_sig, chip_id, card_size):
                dual_ring_all_reduce_sum_bf16(
                    local_out, shared_slots, left_sig, right_sig, chip_id=chip_id, card_size=card_size
                )
                return local_out

            launcher = _k[4]
            args = (
                torch.empty((1, ROWS, HIDDEN), dtype=torch.bfloat16),
                fake_axshmem.shmem_create_tensor((WORLD, ROWS, HIDDEN), torch.bfloat16),
                fake_axshmem.shmem_create_signal(0),
                fake_axshmem.shmem_create_signal(0),
                rank,
                WORLD,
            )
        else:

            @ax.builder(run_mode=ax.RunMode.CRUN, enable_cache=False, dump_path=rank_dir)
            def _k(send_slots, recv_slots, sig1, sig2, sig3, local_out, chip_id, card_size):
                dual_ring_reduce_scatter_sum_bf16(
                    send_slots, recv_slots, (sig1, sig2, sig3), local_out, chip_id=chip_id, card_size=card_size
                )
                return local_out

            launcher = _k[4]
            args = (
                fake_axshmem.shmem_create_tensor((WORLD, ROWS, HIDDEN), torch.bfloat16),
                fake_axshmem.shmem_create_tensor((WORLD, ROWS, HIDDEN), torch.bfloat16),
                fake_axshmem.shmem_create_signal(0),
                fake_axshmem.shmem_create_signal(0),
                fake_axshmem.shmem_create_signal(0),
                torch.empty((1, ROWS, HIDDEN), dtype=torch.bfloat16),
                rank,
                WORLD,
            )

        launcher._prepare_context(args, {})
        launcher.be = get_backend(ctx.be_type)
        launcher.env = launcher.be.get_env()
        launcher.gen_graph()
        launcher.optimize_graph()
        launcher.compile_for_1_chip()
        chip_ctx = ctx.sub_ctxs[rank][-1]
        asm = chip_ctx.asm
        assert asm is not None, f"{kind} chip={rank} failed to assemble"
        nl_asm = getattr(asm, "neulink_assembled_model", None)
        assert nl_asm is not None, f"{kind} chip={rank} missing neulink_assembled_model"
        ch_infos = nl_asm.neulink_info[NPUCore.NEULINK].ch_infos
        assert len(ch_infos) >= 1, f"{kind} chip={rank} has no NeuLink channels"
        model_path = rank_dir / f"{kind}_chip_{rank}.axmodel"
        launcher.dump_compiled_axmodel(model_path)
        assert model_path.is_file() and model_path.stat().st_size > 0
    ax.init(chip_num=1, chip_id=0)
