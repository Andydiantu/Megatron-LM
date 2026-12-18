# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-row routing and sample-alignment checks of ColocatedBridgeCommunicator.

Encoders such as dynamic-resolution vision towers emit a different number of
rows per sample, so a rank's share of the batch is not ``rows / scale``. The
bridge routes rows by per-rank counts instead. Every test runs on 8 ranks.
"""

import os

import pytest
import torch
import torch.distributed as dist

from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.mimo.comm.colocated_communicator import (
    BridgeDirection,
    ColocatedBridgeCommunicator,
)
from tests.unit_tests.test_utilities import Utils

HIDDEN = 4
_grids: list = []
_comms: list = []


def _grid(tp=1, cp=1, pp=1, dp=1, dim_names=("tp", "cp", "pp", "dp")):
    sizes = {"tp": tp, "cp": cp, "pp": pp, "dp": dp}
    grid = HyperCommGrid(
        shape=[sizes[d] for d in dim_names],
        dim_names=list(dim_names),
        rank_offset=0,
        backend="nccl",
    )
    for dims in (["tp"], ["cp"], ["pp"], ["dp"]):
        grid.create_pg(dims)
    _grids.append(grid)
    return grid


def _comm(src, dest):
    comm = ColocatedBridgeCommunicator(src, dest, dim_mapping={"b": 0, "h": 1})
    _comms.append(comm)
    return comm


def _rows(sample_ids):
    """Rows that encode their sample id; sample ``i`` contributes ``i % 3`` rows."""
    chunks = [
        torch.full((i % 3, HIDDEN), float(i), device="cuda", dtype=torch.float32)
        for i in sample_ids
    ]
    return torch.cat(chunks) if chunks else torch.empty((0, HIDDEN), device="cuda")


def _samples(dp_rank, dp_size, total):
    per = total // dp_size
    return list(range(dp_rank * per, (dp_rank + 1) * per))


@pytest.mark.skipif(
    torch.cuda.device_count() < 8 or int(os.environ.get("WORLD_SIZE", "1")) < 8,
    reason="requires 8 CUDA devices under torchrun (WORLD_SIZE >= 8)",
)
class TestColocatedRows:
    @classmethod
    def setup_class(cls):
        Utils.initialize_distributed()

    def teardown_method(self):
        for comm in _comms:
            comm.destroy()
        _comms.clear()
        for grid in _grids:
            grid.destroy()
        _grids.clear()

    @pytest.mark.parametrize("enc_tp,llm_tp", [(1, 2), (1, 4), (2, 4)])
    def test_fan_in_routes_variable_rows_in_sample_order(self, enc_tp, llm_tp):
        total = 16
        src, dest = _grid(tp=enc_tp, dp=8 // enc_tp), _grid(tp=llm_tp, dp=8 // llm_tp)
        comm = _comm(src, dest)
        assert comm.direction is BridgeDirection.FAN_IN
        rank = dist.get_rank()
        src_dp, dest_dp = comm.rank_to_src_pos[rank][0], comm.rank_to_dest_pos[rank][0]

        x = _rows(_samples(src_dp, 8 // enc_tp, total)).requires_grad_(True)
        expected = _rows(_samples(dest_dp, 8 // llm_tp, total))
        out = comm.communicate(x, num_dest_rows=expected.shape[0])
        torch.testing.assert_close(out, expected)

        # Backward hands every src rank the gradient of exactly its own rows.
        weight = torch.randn_like(out)
        (out * weight).sum().backward()
        start = sum(
            i % 3
            for i in _samples(dest_dp, 8 // llm_tp, total)
            if i < _samples(src_dp, 8 // enc_tp, total)[0]
        )
        torch.testing.assert_close(x.grad, weight[start : start + x.shape[0]])

    @pytest.mark.parametrize("enc_tp,llm_tp", [(2, 1), (4, 1), (4, 2)])
    def test_fan_out_narrows_variable_rows(self, enc_tp, llm_tp):
        total = 16
        src, dest = _grid(tp=enc_tp, dp=8 // enc_tp), _grid(tp=llm_tp, dp=8 // llm_tp)
        comm = _comm(src, dest)
        assert comm.direction is BridgeDirection.FAN_OUT
        rank = dist.get_rank()
        src_dp, dest_dp = comm.rank_to_src_pos[rank][0], comm.rank_to_dest_pos[rank][0]

        x = _rows(_samples(src_dp, 8 // enc_tp, total)).requires_grad_(True)
        expected = _rows(_samples(dest_dp, 8 // llm_tp, total))
        out = comm.communicate(x, num_dest_rows=expected.shape[0])
        torch.testing.assert_close(out, expected)

        # Backward reassembles the full src-row gradient from all sibling slots.
        weight = _rows(_samples(dest_dp, 8 // llm_tp, total)) * 0 + float(dest_dp + 1)
        (out * weight).sum().backward()
        siblings = range(src_dp * comm.scale, (src_dp + 1) * comm.scale)
        expected_grad = torch.cat(
            [_rows(_samples(d, 8 // llm_tp, total)) * 0 + float(d + 1) for d in siblings]
        )
        torch.testing.assert_close(x.grad, expected_grad)

    def test_rank_without_rows_still_joins_the_gather(self):
        src, dest = _grid(tp=1, dp=8), _grid(tp=2, dp=4)
        comm = _comm(src, dest)
        rank = dist.get_rank()
        # Only even ranks produce rows; odd ranks have none.
        n = 2 if rank % 2 == 0 else 0
        x = torch.full((n, HIDDEN), float(rank), device="cuda", requires_grad=True)
        out = comm.communicate(x, num_dest_rows=2)
        group = comm.gather_group_ranks[
            [i for i, g in enumerate(comm.gather_group_ranks) if rank in g][0]
        ]
        torch.testing.assert_close(
            out,
            torch.cat(
                [
                    torch.full((2 if r % 2 == 0 else 0, HIDDEN), float(r), device="cuda")
                    for r in group
                ]
            ),
        )
        out.sum().backward()
        assert x.grad.shape == x.shape

    def test_dest_pp_needs_contiguous_dp_replicas(self):
        # dp outermost: every LLM DP replica is a contiguous rank block -> accepted.
        _comm(_grid(tp=1, dp=8), _grid(tp=2, pp=2, dp=2, dim_names=("tp", "cp", "pp", "dp")))
        # pp outermost: replica 0 = {0, 1, 4, 5} mixes encoder slots of two replicas.
        with pytest.raises(ValueError, match="unrelated samples"):
            _comm(_grid(tp=1, dp=8), _grid(tp=2, pp=2, dp=2, dim_names=("tp", "cp", "dp", "pp")))

    @pytest.mark.parametrize("enc_tp", [1, 2])
    def test_fan_in_into_dest_cp_sums_row_grads_over_cp(self, enc_tp):
        # LLM tp1 cp2 dp4: replica d = ranks {2d, 2d+1}, both CP ranks consume the rows.
        total = 16
        src, dest = _grid(tp=enc_tp, dp=8 // enc_tp), _grid(tp=1, cp=2, dp=4)
        comm = _comm(src, dest)
        assert comm.direction is (BridgeDirection.FAN_IN if enc_tp == 1 else BridgeDirection.EQUAL)
        rank = dist.get_rank()
        src_dp, dest_dp = comm.rank_to_src_pos[rank][0], comm.rank_to_dest_pos[rank][0]
        x = _rows(_samples(src_dp, 8 // enc_tp, total)).requires_grad_(True)
        expected = _rows(_samples(dest_dp, 4, total))
        num_rows = expected.shape[0] if comm.direction is BridgeDirection.FAN_IN else None
        out = comm.communicate(x, num_dest_rows=num_rows)
        torch.testing.assert_close(out, expected)

        # Each CP rank back-propagates its own chunk: weight (rank + 1). The row
        # gradient is the sum over the replica's CP ranks, 2d + 1 + 2d + 2.
        (out * float(rank + 1)).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, float(4 * dest_dp + 3)))

    def test_fan_out_into_dest_cp_sums_row_grads_over_cp(self):
        total = 16
        src, dest = _grid(tp=4, dp=2), _grid(tp=1, cp=2, dp=4)
        comm = _comm(src, dest)
        assert comm.direction is BridgeDirection.FAN_OUT
        rank = dist.get_rank()
        src_dp, dest_dp = comm.rank_to_src_pos[rank][0], comm.rank_to_dest_pos[rank][0]
        x = _rows(_samples(src_dp, 2, total)).requires_grad_(True)
        expected = _rows(_samples(dest_dp, 4, total))
        out = comm.communicate(x, num_dest_rows=expected.shape[0])
        torch.testing.assert_close(out, expected)

        (out * float(rank + 1)).sum().backward()
        siblings = range(src_dp * comm.scale, (src_dp + 1) * comm.scale)
        expected_grad = torch.cat(
            [torch.full_like(_rows(_samples(d, 4, total)), float(4 * d + 3)) for d in siblings]
        )
        torch.testing.assert_close(x.grad, expected_grad)

    def test_src_cp_is_rejected(self):
        with pytest.raises(ValueError, match="src CP must be 1"):
            _comm(_grid(tp=1, cp=2, dp=4), _grid(tp=1, dp=8))


def test_fanout_unsliced_aligns_forward_pairs_and_backward_grads() -> None:
    """Unsliced multi-microbatch fan-out aligns encoder samples and Phase-3 gradients."""
    from types import SimpleNamespace

    from megatron.core.models.mimo.colocated_schedule import (
        _build_lm_microbatches,
        _concat_encoder_inputs,
        _reorder_for_fan_out,
    )

    def _grid(size: int, rank: int) -> SimpleNamespace:
        pg = SimpleNamespace(size=lambda: size, rank=lambda: rank)
        return SimpleNamespace(dim_names=["dp"], get_pg=lambda dim: pg)

    pix0 = torch.tensor([0.0, 1.0], requires_grad=True)
    pix1 = torch.tensor([2.0, 3.0], requires_grad=True)
    batches = [
        {
            "input_ids": torch.tensor([[0], [1]]),
            "modality_inputs": {"images": {"vision": {"pixels": pix0.reshape(1, 2, 1)}}},
        },
        {
            "input_ids": torch.tensor([[2], [3]]),
            "modality_inputs": {"images": {"vision": {"pixels": pix1.reshape(1, 2, 1)}}},
        },
    ]

    enc_grid = _grid(1, 0)
    full_in = _concat_encoder_inputs(batches, "images")
    _reorder_for_fan_out(full_in, 2, enc_grid, _grid(2, 0))
    reordered = full_in["vision"]["pixels"]
    assert reordered.flatten().tolist() == [0.0, 2.0, 1.0, 3.0]

    weights = [10.0, 20.0, 30.0, 40.0]
    slot_grads = []
    for slot in range(2):
        llm_grid = _grid(2, slot)
        narrowed = reordered[:, slot * 2 : (slot + 1) * 2, :]
        detached = {"images": narrowed.detach().requires_grad_(True)}
        lm_mbs = _build_lm_microbatches(detached, batches, 2, enc_grid, llm_grid)
        pairs = [
            (int(mb["input_ids"].item()), int(mb["encoder_embeddings"]["images"].item()))
            for mb in lm_mbs
        ]
        expected_pairs = [(0, 0), (2, 2)] if slot == 0 else [(1, 1), (3, 3)]
        assert pairs == expected_pairs
        loss = sum(
            weights[int(mb["input_ids"].item())] * mb["encoder_embeddings"]["images"].sum()
            for mb in lm_mbs
        )
        loss.backward()
        slot_grads.append(detached["images"].grad)

    gathered_grad = torch.cat(slot_grads, dim=1)
    torch.autograd.backward(reordered, grad_tensors=gathered_grad)
    assert pix0.grad is not None and pix0.grad.tolist() == [10.0, 20.0]
    assert pix1.grad is not None and pix1.grad.tolist() == [30.0, 40.0]


def test_forward_all_modules_does_not_mutate_encoder_embeddings_dict() -> None:
    """MimoModel._forward_all_modules must not inject 'text' into caller's precomputed dict."""
    from types import SimpleNamespace

    from megatron.core.models.mimo.model.base import MimoModel

    seen_modalities: list[set[str]] = []

    def _align(modality_embeddings, **_kwargs):
        seen_modalities.append(set(modality_embeddings.keys()))
        return modality_embeddings["text"]

    stub = SimpleNamespace(
        special_token_ids={"images": 99},
        _language_model_owns_mtp=lambda: False,
        get_text_embeddings=lambda *_a, **_kw: torch.zeros((2, 1, 4)),
        align_embeddings_by_token_positions=_align,
        _prepare_language_inputs=lambda **kw: SimpleNamespace(
            get_batch=lambda: {"loss_mask": kw["loss_mask"]}
        ),
        _forward_prepared_language_inputs=lambda _cp_batch, attention_mask=None: torch.zeros(
            (1, 2)
        ),
    )
    precomputed = {"images": torch.ones((1, 4))}
    MimoModel._forward_all_modules(
        stub,
        input_ids=torch.zeros((1, 2), dtype=torch.long),
        position_ids=None,
        attention_mask=None,
        loss_mask=torch.ones((1, 2)),
        labels=None,
        modality_inputs=None,
        encoder_embeddings=precomputed,
    )
    assert seen_modalities == [{"images", "text"}]
    assert list(precomputed.keys()) == ["images"]
