# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for bubble-interleaved MIMO schedule IR, planner invariants, and P2P transport."""

import os
import random
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.mimo.bubble_schedule.ir import (
    BackwardPlacement,
    GradDelivery,
    MicrobatchSpec,
    StepSchedule,
    validate_schedule,
)
from megatron.core.models.mimo.bubble_schedule.planner import (
    DecoupledPlannerConfig,
    DecoupledWinPlanPlanner,
)
from megatron.core.models.mimo.bubble_schedule.transport import (
    ChunkLedger,
    ReplicaTransport,
    StepTimer,
)
from tests.unit_tests.test_utilities import Utils


def _synthetic_grids(m: int, seed: int, skewed: bool = True, include_empty: bool = True):
    """Build deterministic variable-length visual grid tuples for M microbatches."""
    rng = random.Random(seed)
    out = []
    for j in range(m):
        if include_empty and j % 7 == 3:
            out.append(())
            continue
        if skewed and j % 4 == 0:
            n_imgs = rng.randint(4, 8)
            g = tuple(
                (1, rng.choice([24, 32, 48]), rng.choice([24, 32, 48])) for _ in range(n_imgs)
            )
        else:
            n_imgs = rng.randint(1, 3)
            g = tuple((1, rng.choice([8, 16, 24]), rng.choice([8, 16, 24])) for _ in range(n_imgs))
        out.append(g)
    return out


class TestBubbleIRAndPlannerInvariants:
    """Comprehensive compiler-invariant sweep over (PP, M, skew, empty-mb, mode)."""

    @pytest.mark.parametrize("pp_size", [2, 4, 8])
    @pytest.mark.parametrize("num_mbs", [1, 2, 4, 8, 16, 32, 64])
    @pytest.mark.parametrize("skewed", [True, False])
    def test_planner_produces_valid_deadlock_free_schedule_matrix(
        self, pp_size: int, num_mbs: int, skewed: bool
    ):
        grids_by_mb = _synthetic_grids(num_mbs, seed=pp_size * 1000 + num_mbs, skewed=skewed)
        cfg = DecoupledPlannerConfig(
            stages=pp_size, microbatches=num_mbs, min_b_hook=max(0, pp_size - 1)
        )
        planner = DecoupledWinPlanPlanner(cfg)

        # Every PP stage must independently construct an identical, validated schedule.
        sched0 = planner.build_schedule(stage=0, grids_by_mb=grids_by_mb)
        validate_schedule(sched0)
        assert sched0.stages == pp_size
        assert sched0.microbatches == num_mbs
        for s in range(1, pp_size):
            sched_s = planner.build_schedule(stage=s, grids_by_mb=grids_by_mb)
            validate_schedule(sched_s)
            assert sched_s.specs == sched0.specs
            assert sched_s.phase1_winplan == sched0.phase1_winplan
            assert sched_s.phase3_winplan == sched0.phase3_winplan

        # Conservation: every microbatch index 0..M-1 appears exactly once.
        seen_mbs = sorted(sp.mb for sp in sched0.specs)
        assert seen_mbs == list(range(num_mbs))

    def test_all_text_only_microbatches_valid(self):
        cfg = DecoupledPlannerConfig(stages=4, microbatches=16, min_b_hook=3)
        planner = DecoupledWinPlanPlanner(cfg)
        sched = planner.build_schedule(stage=0, grids_by_mb=[() for _ in range(16)])
        validate_schedule(sched)
        assert sched.microbatches == 16

    def test_no_bubble_mode_places_nothing_in_phase2_bubbles(self):
        grids_by_mb = _synthetic_grids(16, seed=77, skewed=True)
        cfg = DecoupledPlannerConfig(
            stages=4,
            microbatches=16,
            min_b_hook=3,
            pre_cap_ms=(0.0,) * 4,
            aw0_cap_ms=(0.0,) * 4,
            bwd_cap_ms=(0.0,) * 4,
            late_bwd_cap_ms=0.0,
            p3_tail_count=16,
            force_winplan_sharding=True,
        )
        planner = DecoupledWinPlanPlanner(cfg)
        sched = planner.build_schedule(stage=0, grids_by_mb=grids_by_mb)
        validate_schedule(sched)
        assert len(sched.phase2_mbs) == 0

    def test_chunk_ledger_enforces_receive_before_complete_and_no_duplicates(self):
        ledger = ChunkLedger(2)
        with pytest.raises(RuntimeError, match="before gradient arrival"):
            ledger.complete(0)
        ledger.receive()
        with pytest.raises(RuntimeError, match="Duplicate"):
            ledger.receive()
        ledger.complete(0)
        assert ledger.remaining() == [1]
        assert not ledger.is_complete()
        with pytest.raises(RuntimeError, match="Duplicate"):
            ledger.complete(0)
        ledger.complete(1)
        assert ledger.is_complete()
        ledger.finish()

    def test_validate_schedule_rejects_bad_spec_count(self):
        bad = StepSchedule(stages=2, microbatches=2, specs=(MicrobatchSpec(mb=0, owner=0),))
        with pytest.raises(ValueError):
            validate_schedule(bad)


@pytest.mark.skipif(
    torch.cuda.device_count() < 8 or int(os.environ.get("WORLD_SIZE", "1")) < 8,
    reason="Run under torchrun --nproc_per_node=8 on 8 GPUs",
)
@pytest.mark.parametrize(
    ("tp", "cp", "pp", "dp"), [(1, 1, 8, 1), (1, 1, 4, 2), (2, 1, 2, 2), (1, 2, 2, 2)]
)
def test_replica_transport_8gpu_arbitrary_grids_and_p2p_roundtrip(
    tp: int, cp: int, pp: int, dp: int
):
    """ReplicaTransport builds clean per-chain NCCL groups for TP>1, CP>1, PP>1 and round-trips
    variable/empty tensors.
    """
    Utils.initialize_distributed()

    grid = None
    transport = None
    try:
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
        grid = HyperCommGrid(
            shape=[tp, cp, pp, dp],
            dim_names=["tp", "cp", "pp", "dp"],
            rank_offset=0,
            backend="nccl",
        )
        pp_group = grid.create_pg(["pp"])
        stub_model = SimpleNamespace(
            language_model=SimpleNamespace(config=SimpleNamespace(hidden_size=16)),
            special_tokens={},
            special_token_ids={"images": 999},
        )
        transport = ReplicaTransport.build(stub_model, pp_group)
        assert transport.P == pp
        assert transport.stage == pp_group.rank()
        assert len(transport.ranks) == pp

        # Exercise non-empty and empty variable-row P2P roundtrip: last stage -> stage 0 on g_up,
        # then stage 0 -> last on g_down
        timer = StepTimer(enabled=True)
        timer.mark("p2p")
        for n_rows in (7, 0, 13):
            if transport.P == 1:
                continue
            src_rank = transport.ranks[-1]
            dst_rank = transport.ranks[0]
            if transport.stage == transport.P - 1:
                send_t = (
                    torch.arange(n_rows * 16, dtype=torch.float32, device=transport.dev).view(
                        n_rows, 16
                    )
                    + transport.replica
                )
                if n_rows > 0:
                    dist.send(send_t, dst=dst_rank, group=transport.g_up)
                recv_back = torch.empty_like(send_t)
                if n_rows > 0:
                    dist.recv(recv_back, src=dst_rank, group=transport.g_down)
                assert torch.equal(recv_back, send_t * 2.0)
            elif transport.stage == 0:
                recv_t = torch.empty((n_rows, 16), dtype=torch.float32, device=transport.dev)
                if n_rows > 0:
                    dist.recv(recv_t, src=src_rank, group=transport.g_up)
                    dist.send(recv_t * 2.0, dst=src_rank, group=transport.g_down)
        timer.mark("p2p")
        spans = timer.spans()
        assert "p2p" in spans and len(spans["p2p"]) == 1
        dist.barrier()
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        dist.barrier()
