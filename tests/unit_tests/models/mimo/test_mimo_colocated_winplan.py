# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for window-level attention-aware visual sharding (colocated_winplan)."""

import os
import random

import pytest
import torch
import torch.distributed as dist

from megatron.core.models.mimo.colocated_winplan import (
    WindowShardPlan,
    frame_weight,
    partition_minmax,
    plan_window_subset,
    slice_visual_tensors_for_slot,
)


class TestWinPlanPrimitives:
    """Pure-CPU deterministic tests for partition_minmax, frame_weight, and WindowShardPlan."""

    def test_frame_weight_modes_and_monotonicity(self):
        assert frame_weight(16, 16, "patches") == 256
        assert frame_weight(16, 16, "images") == 1
        c_small = frame_weight(16, 16, "cost")
        c_large = frame_weight(64, 64, "cost")
        assert c_large > c_small
        # Quadratic attention cost term grows super-linearly with patches
        assert c_large / c_small > (64 * 64) / (16 * 16)
        with pytest.raises(ValueError, match="Unknown winplan balance mode"):
            frame_weight(16, 16, "unknown")

    @pytest.mark.parametrize("parts", [1, 2, 4, 8])
    def test_partition_minmax_exact_optimality_vs_bruteforce(self, parts):
        rng = random.Random(1234 + parts)
        weights = [rng.randint(64, 4096) for _ in range(10)]
        cuts = partition_minmax(weights, parts)
        assert len(cuts) == parts + 1
        assert cuts[0] == 0 and cuts[-1] == len(weights)
        assert all(cuts[i] <= cuts[i + 1] for i in range(parts))
        got_max = max(sum(weights[cuts[i] : cuts[i + 1]]) for i in range(parts))

        # Verify against recursive DP oracle
        memo = {}

        def dp(idx, k):
            if k == 1:
                return sum(weights[idx:])
            if (idx, k) in memo:
                return memo[(idx, k)]
            best = 10**18
            cur = 0
            for nxt in range(idx, len(weights) + 1):
                if nxt > idx:
                    cur += weights[nxt - 1]
                best = min(best, max(cur, dp(nxt, k - 1)))
            memo[(idx, k)] = best
            return best

        assert got_max == dp(0, parts)

    def test_empty_and_text_only_microbatches(self):
        grids_by_mb = [(), (), ()]
        plan = plan_window_subset(grids_by_mb, [0, 1, 2], num_stages=4, balance_mode="cost")
        assert plan.total_rows == 0
        assert plan.slot_rows == (0, 0, 0, 0)
        assert plan.slot_patches == (0, 0, 0, 0)
        assert plan.max_over_ideal() == 1.0
        for s in range(4):
            pv, g = slice_visual_tensors_for_slot([None, None, None], [None, None, None], plan, s)
            assert pv.shape[0] == 0 and g.shape == (0, 3)

    def test_single_giant_image_skew_and_conservation(self):
        grids_by_mb = [
            ((1, 64, 64),),  # 4096 patches, 1024 rows
            ((1, 8, 8), (1, 8, 8)),  # 128 patches, 32 rows
            (),  # text-only
            ((4, 16, 16),),  # 4-frame video, 1024 patches, 256 rows
        ]
        plan = plan_window_subset(grids_by_mb, [0, 1, 2, 3], num_stages=4, balance_mode="cost")
        assert plan.total_rows == 1024 + 32 + 0 + 256
        assert sum(plan.slot_rows) == plan.total_rows
        assert sum(plan.slot_patches) == 4096 + 128 + 1024

        # Verify bijection: slicing and reassembling reconstructs the exact window tensor!
        pvs = []
        gs = []
        ref_parts = []
        offset = 0
        for g_list in grids_by_mb:
            n_p = sum(t * h * w for t, h, w in g_list)
            pv = torch.arange(offset, offset + n_p, dtype=torch.float32).unsqueeze(-1).repeat(1, 3)
            offset += n_p
            pvs.append(pv)
            gs.append(torch.tensor(g_list, dtype=torch.long).reshape(-1, 3))
            if n_p > 0:
                ref_parts.append(pv)
        ref_concat = torch.cat(ref_parts, dim=0)

        reconstructed = []
        for s in range(4):
            spv, sg = slice_visual_tensors_for_slot(pvs, gs, plan, s)
            assert spv.shape[0] == plan.slot_patches[s]
            assert int(sg.prod(dim=-1).sum().item()) == plan.slot_patches[s]
            if spv.shape[0] > 0:
                reconstructed.append(spv)
        assert torch.equal(torch.cat(reconstructed, dim=0), ref_concat)

    def test_winplan_reduces_skew_on_heavy_tail_workload(self):
        # 8 microbatches where mb 0..1 hold 12 high-res images and mb 2..7 hold 0..1 small images
        grids_by_mb = [
            tuple((1, 48, 48) for _ in range(6)),
            tuple((1, 48, 48) for _ in range(6)),
            ((1, 16, 16),),
            (),
            ((1, 16, 16),),
            (),
            ((1, 16, 16),),
            ((1, 16, 16),),
        ]
        # Naive 1-mb-per-stage imbalance:
        naive_weights = [sum(frame_weight(h, w, "cost") * t for t, h, w in g) for g in grids_by_mb]
        naive_skew = max(naive_weights) * 8 / sum(naive_weights)
        plan = plan_window_subset(grids_by_mb, list(range(8)), num_stages=8, balance_mode="cost")
        assert plan.max_over_ideal() < naive_skew * 0.5
        assert plan.max_over_ideal() <= 1.4

    def test_determinism_and_validation_errors(self):
        grids = [((1, 16, 16), (2, 16, 16)), ((1, 32, 16),)]
        p1 = plan_window_subset(grids, [0, 1], num_stages=2, balance_mode="patches")
        p2 = plan_window_subset(grids, [0, 1], num_stages=2, balance_mode="patches")
        assert p1 == p2
        with pytest.raises(ValueError, match="num_stages"):
            plan_window_subset(grids, [0, 1], num_stages=0)
        with pytest.raises(ValueError, match="Duplicate"):
            plan_window_subset(grids, [0, 0], num_stages=2)
        with pytest.raises(ValueError, match="Invalid grid_thw"):
            plan_window_subset([((1, 15, 16),)], [0], num_stages=2)


@pytest.mark.skipif(
    torch.cuda.device_count() < 8 or int(os.environ.get("WORLD_SIZE", "1")) < 8,
    reason="Run under torchrun --nproc_per_node=8 on 8 GPUs",
)
def test_winplan_8gpu_skewed_gradient_equivalence_and_balance():
    """On 8 GPUs with heavily skewed images, WinPlan matches naive per-mb gradients bit-for-bit/rtol."""
    created_pg = False
    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        created_pg = True

    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        assert world == 8
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        torch.manual_seed(2026)
        in_dim, hidden = 16, 32
        enc_ref = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden, bias=False),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, hidden, bias=False),
        ).to(device)
        enc_wp = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden, bias=False),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, hidden, bias=False),
        ).to(device)
        enc_wp.load_state_dict(enc_ref.state_dict())

        # Skewed 8-microbatch visual workload: mb 0 has 10 large images, mb 1 has 6, others 0..1
        # small
        grids_by_mb = [
            tuple((1, 16, 16) for _ in range(10)),
            tuple((1, 16, 16) for _ in range(6)),
            ((1, 8, 8),),
            (),
            ((1, 8, 8),),
            (),
            ((1, 8, 8),),
            ((1, 8, 8),),
        ]
        # Deterministic inputs per microbatch (identical across ranks)
        gen = torch.Generator(device=device).manual_seed(999)
        pvs_by_mb = []
        gs_by_mb = []
        for g_list in grids_by_mb:
            n_p = sum(t * h * w for t, h, w in g_list)
            pvs_by_mb.append(torch.randn((n_p, in_dim), generator=gen, device=device))
            gs_by_mb.append(torch.tensor(g_list, dtype=torch.long, device=device).reshape(-1, 3))

        # Reference: encode entire window on single module, pool 4 patches -> 1 row
        all_pv = torch.cat([p for p in pvs_by_mb if p.shape[0] > 0], dim=0)
        ref_out = enc_ref(all_pv).view(-1, 4, hidden).mean(dim=1)
        grad_out = torch.randn(ref_out.shape, generator=gen, device=device)
        ref_out.backward(grad_out)

        # WinPlan distributed across 8 ranks
        plan = plan_window_subset(grids_by_mb, list(range(8)), num_stages=8, balance_mode="cost")
        naive_w = [sum(frame_weight(h, w, "cost") * t for t, h, w in g) for g in grids_by_mb]
        naive_skew = max(naive_w) * 8 / sum(naive_w)
        assert naive_skew > 4.0
        assert plan.max_over_ideal() < naive_skew * 0.35

        my_pv, _ = slice_visual_tensors_for_slot(pvs_by_mb, gs_by_mb, plan, rank)
        if my_pv.shape[0] > 0:
            my_out = enc_wp(my_pv).view(-1, 4, hidden).mean(dim=1)
        else:
            anchor = sum(p.sum() for p in enc_wp.parameters()) * 0
            my_out = torch.zeros((0, hidden), device=device) + anchor

        # Gather forward outputs in slot order and compare to reference
        slot_offsets = plan.slot_row_offsets()
        my_lo, my_hi = slot_offsets[rank]
        my_grad = grad_out[my_lo:my_hi]
        assert my_out.shape == my_grad.shape
        assert torch.allclose(my_out, ref_out[my_lo:my_hi], atol=1e-5, rtol=1e-5)

        my_out.backward(my_grad)
        for p_wp, p_ref in zip(enc_wp.parameters(), enc_ref.parameters()):
            g_sum = p_wp.grad.clone()
            dist.all_reduce(g_sum, op=dist.ReduceOp.SUM)
            assert torch.allclose(g_sum, p_ref.grad, atol=1e-4, rtol=1e-4)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()
