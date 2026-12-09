# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Encoder gradients take the LLM's normalization in finalize_mimo_grads.

Covers both single-process unit tests (mocked DDP chunks) and an 8-GPU
heterogeneous-DP single-step Adam parameter-update matrix across
``calculate_per_token_loss`` and ``average_in_collective`` combinations.
"""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.models.mimo import _finalize
from megatron.core.models.mimo._finalize import finalize_mimo_grads
from megatron.core.models.mimo.optimizer import get_mimo_optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.transformer.enums import ModelType


def _chunk(scaling_factor, average_in_collective=False, dp_cp=1):
    return SimpleNamespace(
        buffers=[
            SimpleNamespace(
                gradient_scaling_factor=scaling_factor,
                grad_data=torch.zeros(4, dtype=torch.float32),
            )
        ],
        ddp_config=SimpleNamespace(average_in_collective=average_in_collective),
        dp_cp_group=SimpleNamespace(size=lambda: dp_cp),
        scale_gradients=Mock(),
    )


def _model(language, encoder):
    return SimpleNamespace(language_model=language, modality_submodules={"images": encoder})


def _pg():
    return SimpleNamespace(pp=None, dp=object(), dp_cp=None)


def _scaled_values(chunk):
    vals = []
    for call in chunk.scale_gradients.call_args_list:
        arg = call.args[0]
        assert isinstance(arg, torch.Tensor)
        assert arg.dtype == torch.float32
        vals.append(float(arg.item()))
    return vals


class TestFinalizeMimoGradsUnit:
    """Single-process mocked-DDP unit tests for finalize_mimo_grads."""

    @pytest.fixture(autouse=True)
    def _no_collectives(self, monkeypatch):
        monkeypatch.setattr(_finalize, "finalize_model_grads", Mock())
        monkeypatch.setattr(_finalize.dist, "all_reduce", Mock())

    def test_encoder_rescaled_to_llm_factor_under_per_token_loss(self):
        # Encoder DDP pre-scaled by 1/16, LLM by 1.0 (per-token loss), then divided by N=10.
        llm = _chunk(scaling_factor=1.0)
        enc = _chunk(scaling_factor=1.0 / 16)
        finalize_mimo_grads(_model(llm, enc), torch.tensor(10.0), _pg(), _pg())

        assert _scaled_values(llm) == [pytest.approx(1.0 / 10)]
        assert _scaled_values(enc) == [pytest.approx(16.0), pytest.approx(1.0 / 10)]

    def test_encoder_rescaled_for_fan_in_under_per_microbatch_mean(self):
        # Fan-in: encoder DP=16, LLM DP=2, average_in_collective=True -> scale ratio is 8.
        llm = _chunk(scaling_factor=1.0, average_in_collective=True, dp_cp=2)
        enc = _chunk(scaling_factor=1.0, average_in_collective=True, dp_cp=16)
        finalize_mimo_grads(_model(llm, enc), None, _pg(), _pg())

        llm.scale_gradients.assert_not_called()
        assert _scaled_values(enc) == [pytest.approx(8.0)]

    def test_no_rescale_when_factors_match(self):
        llm = _chunk(scaling_factor=1.0 / 4)
        enc = _chunk(scaling_factor=1.0 / 4)
        finalize_mimo_grads(_model(llm, enc), None, _pg(), _pg())

        llm.scale_gradients.assert_not_called()
        enc.scale_gradients.assert_not_called()

    def test_frozen_encoder_without_buffers_is_not_rescaled(self):
        llm = _chunk(scaling_factor=1.0)
        enc = SimpleNamespace(
            buffers=[],
            ddp_config=SimpleNamespace(average_in_collective=False),
            dp_cp_group=SimpleNamespace(size=lambda: 16),
            scale_gradients=Mock(),
        )
        finalize_mimo_grads(_model(llm, enc), None, _pg(), _pg())

        enc.scale_gradients.assert_not_called()


def _snapshot_module_main_grads(ddp_wrapper):
    """Snapshot true finalized pre-clip main_grad tensors across reduce-scattered DDP buckets."""
    param_to_name = {p: n for n, p in ddp_wrapper.module.named_parameters()}
    grads = {}
    use_dist_opt = bool(getattr(ddp_wrapper.ddp_config, "use_distributed_optimizer", False))
    for buf in ddp_wrapper.buffers:
        dp_group = buf.data_parallel_group
        dp_size = dist.get_world_size(dp_group)
        dp_rank = dist.get_rank(dp_group)
        full_buf = buf.grad_data.detach().clone()
        if use_dist_opt and dp_size > 1:
            for bucket in buf.buckets:
                b_grad = bucket.grad_data
                shard_len = b_grad.numel() // dp_size
                my_shard = b_grad[dp_rank * shard_len : (dp_rank + 1) * shard_len].contiguous()
                shards = [torch.empty_like(my_shard) for _ in range(dp_size)]
                dist.all_gather(shards, my_shard, group=dp_group)
                full_buf[bucket.offset : bucket.offset + b_grad.numel()].copy_(
                    torch.cat(shards, dim=0)
                )
        for param, (start, end, _bucket_id) in buf.param_index_map.items():
            if param in param_to_name:
                grads[param_to_name[param]] = full_buf[start:end].view_as(param).clone()
    assert (
        len(grads) == len(param_to_name) and len(grads) > 0
    ), f"Expected {len(param_to_name)} param grads, got {len(grads)}"
    return grads


def _assert_llm_tensors_match_tp_aware(
    ref_module,
    dist_module,
    ref_tensors,
    dist_tensors,
    ref_tp_group,
    dist_tp_group,
    *,
    label,
    rtol=1e-3,
    atol=1e-3,
):
    """Assert dist LLM tensors (pre-clip grads or post-step params) match TP-resharded ref."""
    ref_tp_size = dist.get_world_size(ref_tp_group)
    dist_tp_rank = dist.get_rank(dist_tp_group)
    dist_tp_size = dist.get_world_size(dist_tp_group)
    ref_params = dict(ref_module.named_parameters())

    checked = 0
    for name, dist_param in dist_module.named_parameters():
        assert name in ref_tensors and name in dist_tensors, f"Missing '{name}' in {label}"
        ref_t = ref_tensors[name]
        dist_t = dist_tensors[name]
        if ref_t.shape == dist_t.shape:
            expected = ref_t.to(dist_t.dtype)
        else:
            partition_dim = getattr(ref_params[name], "partition_dim", -1)
            if partition_dim < 0:
                partition_dim = getattr(dist_param, "partition_dim", -1)
            assert partition_dim >= 0, (
                f"{label} '{name}': shapes differ ref={tuple(ref_t.shape)} vs "
                f"dist={tuple(dist_t.shape)} without partition_dim"
            )
            shards = [torch.empty_like(ref_t) for _ in range(ref_tp_size)]
            dist.all_gather(shards, ref_t.contiguous(), group=ref_tp_group)
            full_t = torch.cat(shards, dim=partition_dim)
            expected = torch.tensor_split(full_t, dist_tp_size, dim=partition_dim)[dist_tp_rank].to(
                dist_t.dtype
            )
        torch.testing.assert_close(
            dist_t,
            expected,
            rtol=rtol,
            atol=atol,
            msg=f"{label} mismatch on '{name}' (rank={dist.get_rank()})",
        )
        checked += 1
    assert checked > 0, f"No LLM tensors checked for {label}"


def _assert_llm_grads_match_pp_aware(
    ref_grads, dist_grads, *, pp_rank, pp_size, num_layers, remap_fn, rtol=1e-3, atol=1e-3
):
    """Assert PP>1 dist LLM pre-clip gradients match PP=1 reference gradients."""
    layers_per_stage = num_layers // pp_size
    checked = 0
    for name, dist_g in dist_grads.items():
        ref_name = remap_fn(name, pp_rank, layers_per_stage)
        assert ref_name in ref_grads, f"Missing ref grad '{ref_name}' for '{name}'"
        torch.testing.assert_close(
            dist_g,
            ref_grads[ref_name].to(dist_g.dtype),
            rtol=rtol,
            atol=atol,
            msg=lambda m: f"PP LLM pre-clip grad mismatch on '{name}' -> '{ref_name}' (dist_norm={dist_g.norm():.6f}, ref_norm={ref_grads[ref_name].norm():.6f}): {m}",
        )
        ref_norm = ref_grads[ref_name].float().norm().item()
        if ref_norm > 1e-2:
            rel_norm = abs(dist_g.float().norm().item() - ref_norm) / ref_norm
            assert rel_norm < 5e-2, f"PP LLM grad norm drift {rel_norm:.4f} on '{name}'"
        checked += 1
    assert checked > 0, "No PP LLM gradients checked"


@pytest.mark.skipif(
    torch.cuda.device_count() < 8 or int(os.environ.get("WORLD_SIZE", "1")) != 8,
    reason="Requires 8 CUDA GPUs under torchrun (WORLD_SIZE=8)",
)
class TestFinalizeMimoGradsHeteroDPMatrix:
    """Real 8-GPU heterogeneous-DP single-step Adam parameter update verification.

    Verifies that under both fan-in (enc_dp=8, llm_dp=2, PP=4) and fan-out
    (enc_dp=2, llm_dp=8, PP=1), real single-step Adam updates match an
    equal-DP PP=1 reference across all valid Megatron DDP scaling regimes:
      - per-token loss with matching encoder per-token config
      - per-token loss with mismatched encoder default (1/enc_dp) pre-scaling
      - per-microbatch mean with pre-scaled DDP (average_in_collective=False)
      - per-microbatch mean with collective averaging (average_in_collective=True)
    """

    @classmethod
    def setup_class(cls):
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_distributed()
        cls.world_size = dist.get_world_size()

    @classmethod
    def teardown_class(cls):
        from tests.unit_tests.test_utilities import Utils

        Utils.destroy_model_parallel()

    @pytest.fixture(autouse=True)
    def _ensure_run_config(self):
        from megatron.training import global_vars

        if global_vars._GLOBAL_RUN_CONFIG is None:
            from megatron.training.config import (
                CheckpointConfig,
                LoggerConfig,
                PretrainConfigContainer,
                SchedulerConfig,
                TrainingConfig,
            )

            global_vars.set_run_config(
                PretrainConfigContainer(
                    train=TrainingConfig(),
                    model=None,
                    optimizer=OptimizerConfig(),
                    scheduler=SchedulerConfig(),
                    logger=LoggerConfig(),
                    checkpoint=CheckpointConfig(),
                )
            )

    def setup_method(self):
        self._mimo_models = []

    def teardown_method(self):
        from tests.unit_tests.models.mimo.test_mimo_1f1b_schedule import destroy_all_grids

        torch.use_deterministic_algorithms(False)
        for model in self._mimo_models:
            model.destroy()
        self._mimo_models.clear()
        destroy_all_grids()

    @pytest.mark.parametrize(
        "enc_tp,enc_dp,llm_tp,llm_pp,llm_dp,num_microbatches",
        [
            (1, 8, 1, 4, 2, 4),  # 4x fan-in, PP=4 (encoder + LLM weight parity)
            (4, 2, 1, 1, 8, 2),  # 4x fan-out, PP=1 (encoder weight + grad parity)
        ],
        ids=["fan_in_8to2_pp4", "fan_out_2to8_pp1"],
    )
    @pytest.mark.parametrize(
        "llm_per_token_loss,enc_per_token_loss,average_in_collective",
        [(True, True, False), (True, False, False), (False, False, False), (False, False, True)],
        ids=[
            "ptl_true_enc_true",
            "ptl_true_enc_false_mismatch",
            "ptl_false_prescale",
            "ptl_false_avg_collective",
        ],
    )
    def test_hetero_dp_single_step_weights_match_equal_dp_ref(
        self,
        enc_tp,
        enc_dp,
        llm_tp,
        llm_pp,
        llm_dp,
        num_microbatches,
        llm_per_token_loss,
        enc_per_token_loss,
        average_in_collective,
    ):
        from tests.unit_tests.models.mimo.test_mimo_1f1b_schedule import (
            create_all_embedding_groups,
            create_hypercomm_grid,
            get_mimo_model,
        )
        from tests.unit_tests.models.mimo.test_mimo_colocated_correctness import (
            _assert_encoder_weights_match,
            _assert_first_layer_grads_match,
            _assert_llm_weights_match_pp_aware,
            _copy_llm_params_pp_aware,
            _copy_ref_params_to_dist,
            _generate_and_broadcast_global_batches,
            _llm_pp_remap_name,
            _run_forward_backward,
            _set_deterministic_env,
            _slice_global_batch_by_dp,
            _slice_global_batch_for_dist,
            _snapshot_first_layer_encoder_grads,
            _wire_training_hooks,
        )

        _set_deterministic_env()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        encoder_name = "images"
        hidden_size, seq_length, vocab_size = 128, 48, 512
        num_layers = 4
        micro_batch_size = 2
        global_batch_size = micro_batch_size * max(enc_dp, llm_dp)

        dist_enc_grid = create_hypercomm_grid(offset=0, tp=enc_tp, cp=1, pp=1, dp=enc_dp)
        dist_llm_grid = create_hypercomm_grid(offset=0, tp=llm_tp, cp=1, pp=llm_pp, dp=llm_dp)
        ref_enc_grid = create_hypercomm_grid(offset=0, tp=enc_tp, cp=1, pp=1, dp=enc_dp)
        ref_llm_grid = create_hypercomm_grid(offset=0, tp=enc_tp, cp=1, pp=1, dp=enc_dp)
        create_all_embedding_groups([dist_enc_grid, dist_llm_grid, ref_enc_grid, ref_llm_grid])

        ddp_config = DistributedDataParallelConfig(
            overlap_grad_reduce=True,
            bucket_size=10000,
            use_distributed_optimizer=True,
            average_in_collective=average_in_collective,
        )

        torch.manual_seed(12345)
        dist_mimo, _, _, dist_language_pg, dist_vision_pg = get_mimo_model(
            encoder_name=encoder_name,
            encoder_grid=dist_enc_grid,
            llm_grid=dist_llm_grid,
            hidden_size=hidden_size,
            num_layers=num_layers,
            vocab_size=vocab_size,
            seq_len=seq_length,
            ddp_config=ddp_config,
            bf16=False,
            bias=False,
            dropout=False,
            per_token_loss=llm_per_token_loss,
        )
        dist_mimo.model_type = ModelType.encoder_or_decoder
        self._mimo_models.append(dist_mimo)

        # Exercise mismatched encoder calculate_per_token_loss=False while LLM uses True:
        # encoder DDP pre-scales buckets by 1/enc_dp instead of 1.0.
        if llm_per_token_loss and not enc_per_token_loss:
            enc_ddp = dist_mimo.modality_submodules[encoder_name]
            enc_ddp.config.calculate_per_token_loss = False
            scale = 1.0 / enc_dp
            for buf in enc_ddp.buffers:
                buf.gradient_scaling_factor = scale
                for bucket in buf.buckets:
                    bucket.gradient_scaling_factor = scale

        torch.manual_seed(12345)
        ref_mimo, _, _, ref_language_pg, ref_vision_pg = get_mimo_model(
            encoder_name=encoder_name,
            encoder_grid=ref_enc_grid,
            llm_grid=ref_llm_grid,
            hidden_size=hidden_size,
            num_layers=num_layers,
            vocab_size=vocab_size,
            seq_len=seq_length,
            ddp_config=ddp_config,
            bf16=False,
            bias=False,
            dropout=False,
            per_token_loss=llm_per_token_loss,
        )
        ref_mimo.model_type = ModelType.encoder_or_decoder
        self._mimo_models.append(ref_mimo)

        _copy_ref_params_to_dist(
            ref_mimo.modality_submodules[encoder_name].module,
            dist_mimo.modality_submodules[encoder_name].module,
            ref_enc_grid.get_pg("tp"),
            dist_enc_grid.get_pg("tp"),
        )
        if llm_pp == 1:
            _copy_ref_params_to_dist(
                ref_mimo.language_model.module,
                dist_mimo.language_model.module,
                ref_llm_grid.get_pg("tp"),
                dist_llm_grid.get_pg("tp"),
            )
        else:
            _copy_llm_params_pp_aware(
                ref_mimo.language_model.module,
                dist_mimo.language_model.module,
                pp_rank=dist_llm_grid.get_pg("pp").rank(),
                pp_size=llm_pp,
                num_layers=num_layers,
            )

        _wire_training_hooks(
            dist_mimo,
            dist_language_pg,
            dist_vision_pg,
            llm_grid=dist_llm_grid if llm_pp > 1 else None,
        )
        _wire_training_hooks(ref_mimo, ref_language_pg, ref_vision_pg)

        opt_config = OptimizerConfig(
            optimizer="adam",
            lr=1e-4,
            weight_decay=0.01,
            clip_grad=1.0,
            bf16=False,
            use_distributed_optimizer=True,
        )
        dist_optimizer = get_mimo_optimizer(dist_mimo, opt_config)
        ref_optimizer = get_mimo_optimizer(ref_mimo, opt_config)

        torch.manual_seed(99999)
        global_batches = _generate_and_broadcast_global_batches(
            global_mbs=global_batch_size,
            seq_length=seq_length,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            encoder_name=encoder_name,
            num_batches=num_microbatches,
            mask_pattern="uniform",
        )
        dist_batches = [
            _slice_global_batch_for_dist(b, dist_enc_grid, dist_llm_grid) for b in global_batches
        ]
        ref_batches = [
            _slice_global_batch_by_dp(b, ref_enc_grid.get_pg("dp")) for b in global_batches
        ]
        ref_per_rank_bs = global_batch_size // enc_dp

        dist_mimo.zero_grad_buffer()
        dist_optimizer.zero_grad()
        _run_forward_backward(
            mimo_model=dist_mimo,
            batches=dist_batches,
            enc_grid=dist_enc_grid,
            llm_grid=dist_llm_grid,
            encoder_name=encoder_name,
            language_pg=dist_language_pg,
            micro_batch_size=micro_batch_size,
            seq_length=seq_length,
            num_microbatches=num_microbatches,
        )
        dist_first_layer_grads = _snapshot_first_layer_encoder_grads(dist_mimo, encoder_name)
        dist_llm_grads = _snapshot_module_main_grads(dist_mimo.language_model)
        dist_ok, dist_gn, _ = dist_optimizer.step()
        assert dist_ok and dist_gn is not None and dist_gn > 0

        ref_mimo.zero_grad_buffer()
        ref_optimizer.zero_grad()
        _run_forward_backward(
            mimo_model=ref_mimo,
            batches=ref_batches,
            enc_grid=ref_enc_grid,
            llm_grid=ref_llm_grid,
            encoder_name=encoder_name,
            language_pg=ref_language_pg,
            micro_batch_size=ref_per_rank_bs,
            seq_length=seq_length,
            num_microbatches=num_microbatches,
        )
        ref_first_layer_grads = _snapshot_first_layer_encoder_grads(ref_mimo, encoder_name)
        ref_llm_grads = _snapshot_module_main_grads(ref_mimo.language_model)
        ref_ok, ref_gn, _ = ref_optimizer.step()
        assert ref_ok and ref_gn is not None and ref_gn > 0

        _assert_encoder_weights_match(
            ref_mimo.modality_submodules[encoder_name].module,
            dist_mimo.modality_submodules[encoder_name].module,
            rtol=1e-3,
            atol=1e-3,
        )
        _assert_first_layer_grads_match(
            ref_first_layer_grads, dist_first_layer_grads, rtol=1e-3, atol=1e-3
        )
        if llm_pp == 1:
            _assert_llm_tensors_match_tp_aware(
                ref_mimo.language_model.module,
                dist_mimo.language_model.module,
                ref_llm_grads,
                dist_llm_grads,
                ref_llm_grid.get_pg("tp"),
                dist_llm_grid.get_pg("tp"),
                label="LLM pre-clip main_grad",
                rtol=1e-3,
                atol=1e-3,
            )
            _assert_llm_tensors_match_tp_aware(
                ref_mimo.language_model.module,
                dist_mimo.language_model.module,
                {n: p.data for n, p in ref_mimo.language_model.module.named_parameters()},
                {n: p.data for n, p in dist_mimo.language_model.module.named_parameters()},
                ref_llm_grid.get_pg("tp"),
                dist_llm_grid.get_pg("tp"),
                label="LLM post-step weight",
                rtol=1e-3,
                atol=1e-3,
            )
        elif llm_pp > 1 and llm_tp == enc_tp:
            _assert_llm_grads_match_pp_aware(
                ref_llm_grads,
                dist_llm_grads,
                pp_rank=dist_llm_grid.get_pg("pp").rank(),
                pp_size=llm_pp,
                num_layers=num_layers,
                remap_fn=_llm_pp_remap_name,
                rtol=1e-2,
                atol=1e-2,
            )
            _assert_llm_weights_match_pp_aware(
                ref_mimo.language_model.module,
                dist_mimo.language_model.module,
                pp_rank=dist_llm_grid.get_pg("pp").rank(),
                pp_size=llm_pp,
                num_layers=num_layers,
                rtol=1e-2,
                atol=1e-2,
            )
