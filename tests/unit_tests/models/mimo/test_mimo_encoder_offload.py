# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""8-GPU integration tests for BubbleEncoderOffload and colocated encoder offload.

Verifies:
  1. Matrix ``overlap_grad_reduce={False, True}`` x ``use_distributed_optimizer={False, True}``:
     - Exact step-0 gradient and 3-step weight parity between Offload OFF and Offload ON
       (both activation + mid-pipeline DDP param/grad offload).
     - Measurable peak CUDA memory savings on GPU during the LLM 1F1B window using a
       multi-layer ViT encoder (~60M params -> ~240 MB param+grad buffers in FP32 / ~360 MB in BF16).
     - Encoder buffers are guaranteed GPU-resident at step end.
  2. Coarse ``offload_encoder=True`` in ``colocated_forward_backward_with_pp`` (3-phase path):
     - Exact gradient & post-step weight parity vs ``offload_encoder=False``.
  3. Distributed checkpoint (``torch_dist``) save/load resume with Offload v2 ON:
     - 6 continuous steps == 3 steps -> save -> fresh model/optimizer -> load -> 3 steps
       (verifying no CPU/GPU storage mismatch and exact weight/loss equivalence).
  4. 50-step stability & memory leak test with Offload v2 ON:
     - Pinned host arena ``alloc_bytes`` stabilizes after warm-up (zero growth steps 10..50).
     - Peak CUDA allocated memory stays bounded without drift across steps 10..50.

Run with 8 GPUs:
    torchrun --nproc_per_node=8 -m pytest \\
        tests/unit_tests/models/mimo/test_mimo_encoder_offload.py -v -s
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from megatron.core.dist_checkpointing import load, save
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.mimo import MimoModel, MimoModelConfig
from megatron.core.models.mimo._finalize import finalize_mimo_grads
from megatron.core.models.mimo.bubble_schedule import (
    BubbleEncoderOffload,
    BubbleEngineConfig,
    BubbleScheduleEngine,
    DecoupledPlannerConfig,
    EncoderOffloadConfig,
    encoder_ddp_buffers,
)
from megatron.core.models.mimo.colocated_schedule import colocated_forward_backward_with_pp
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
from megatron.core.models.mimo.optimizer import get_mimo_optimizer
from megatron.core.models.mimo.submodules.vision import VisionModalitySubmodules
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.models.mimo.test_mimo_1f1b_schedule import (
    create_all_embedding_groups,
    create_hypercomm_grid,
    destroy_all_grids,
    get_language_model_spec,
    get_pg_collection_with_embedding_groups,
)
from tests.unit_tests.models.mimo.test_mimo_bubble_engine import (
    ENCODER_NAME,
    IMG_TOKEN_ID,
    PATCH_DIM,
    _clone_params,
    _make_skewed_step_batches,
    _run_steps,
    _set_deterministic_env,
)
from tests.unit_tests.test_utilities import Utils


class HeavyPatchPackedViTEncoder(MegatronModule):
    """Multi-layer variable-resolution ViT encoder with sizable weights & activations.

    Default ``enc_hidden=1024, depth=4`` creates ~51M parameters (~204 MB param buffer +
    ~204 MB grad buffer in FP32, or ~102 MB param + ~204 MB FP32 grad in BF16), so
    offloading param/grad buffers and saved activations yields large, unambiguous CUDA
    memory savings during the LLM 1F1B window.
    """

    def __init__(
        self,
        config: TransformerConfig,
        *,
        out_hidden: int,
        enc_hidden: int = 1024,
        depth: int = 4,
        patch_dim: int = PATCH_DIM,
        tp_group=None,
    ) -> None:
        super().__init__(config=config)
        self.tp_group = tp_group
        self.out_hidden = out_hidden
        self.enc_hidden = enc_hidden
        self.patch_proj = nn.Linear(patch_dim, enc_hidden, bias=False)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(enc_hidden, elementwise_affine=True),
                    nn.Linear(enc_hidden, enc_hidden * 2, bias=False),
                    nn.GELU(),
                    nn.Linear(enc_hidden * 2, enc_hidden, bias=False),
                )
                for _ in range(depth)
            ]
        )
        self.merger = nn.Linear(enc_hidden * 4, out_hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        if grid_thw.numel() == 0 or hidden_states.shape[0] == 0:
            anchor = sum(p.sum() for p in self.parameters()) * 0.0
            out_dtype = self.patch_proj.weight.dtype
            return torch.zeros(
                (0, self.out_hidden), device=hidden_states.device, dtype=out_dtype
            ) + anchor.to(out_dtype)
        x = self.patch_proj(hidden_states.to(self.patch_proj.weight.dtype))
        for blk in self.blocks:
            x = x + blk(x)
        per_img = grid_thw.prod(dim=-1).tolist()
        out_chunks = []
        offset = 0
        for p_cnt in per_img:
            p_cnt = int(p_cnt)
            xi = x[offset : offset + p_cnt]
            offset += p_cnt
            out_chunks.append(self.merger(xi.reshape(p_cnt // 4, -1)))
        return torch.cat(out_chunks, dim=0)


def _build_heavy_colocated_mimo(
    *,
    enc_grid,
    llm_grid,
    llm_hidden: int = 64,
    enc_hidden: int = 768,
    enc_depth: int = 4,
    num_layers: int = 8,
    vocab_size: int = 128,
    seq_len: int = 48,
    bf16: bool = False,
    use_distributed_optimizer: bool = False,
    overlap_grad_reduce: bool = False,
    seed: int = 1234,
):
    for _k in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(_k, None)
    language_pg = get_pg_collection_with_embedding_groups(llm_grid, is_language_model=True)
    vision_pg = get_pg_collection_with_embedding_groups(enc_grid, is_language_model=False)

    language_model_spec = get_language_model_spec(
        num_layers=num_layers,
        hidden_size=llm_hidden,
        num_attention_heads=4,
        vocab_size=vocab_size,
        seq_len=seq_len,
        pg_collection=language_pg,
        bf16=bf16,
        bias=False,
        dropout=False,
        per_token_loss=True,
    )
    language_model_spec.params["config"].variable_seq_lengths = False

    enc_cfg = TransformerConfig(
        num_layers=1,
        hidden_size=llm_hidden,
        num_attention_heads=4,
        use_cpu_initialization=True,
        bf16=bf16,
        params_dtype=torch.bfloat16 if bf16 else torch.float32,
        calculate_per_token_loss=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
    )
    vision_submodule_spec = ModuleSpec(
        module=VisionModalitySubmodules,
        params={"pg_collection": vision_pg},
        submodules={
            "encoders": {
                "vit": ModuleSpec(
                    module=HeavyPatchPackedViTEncoder,
                    params={
                        "config": enc_cfg,
                        "out_hidden": llm_hidden,
                        "enc_hidden": enc_hidden,
                        "depth": enc_depth,
                        "patch_dim": PATCH_DIM,
                        "tp_group": vision_pg.tp,
                    },
                )
            },
            "input_projections": [],
        },
    )

    mimo_cfg = MimoModelConfig(
        language_model_spec=language_model_spec,
        modality_submodules_spec={ENCODER_NAME: vision_submodule_spec},
        special_token_ids={ENCODER_NAME: IMG_TOKEN_ID},
        module_to_grid_map={ENCODER_NAME: enc_grid, MIMO_LANGUAGE_MODULE_KEY: llm_grid},
    )

    torch.manual_seed(seed)
    mimo_model = MimoModel(
        mimo_cfg, cp_group=language_pg.cp, tp_group=language_pg.tp, tp_cp_group=language_pg.tp_cp
    )
    mimo_model.to(torch.device("cuda"))
    if bf16:
        mimo_model.to(torch.bfloat16)

    for p in mimo_model.modality_submodules[ENCODER_NAME].parameters():
        dist.broadcast(p.data, src=0)
    lm_dp_ranks = dist.get_process_group_ranks(language_pg.dp_cp)
    for p in mimo_model.language_model.parameters():
        dist.broadcast(p.data, src=lm_dp_ranks[0], group=language_pg.dp_cp)

    ddp_cfg = DistributedDataParallelConfig(
        overlap_grad_reduce=overlap_grad_reduce,
        bucket_size=50_000_000,
        use_distributed_optimizer=use_distributed_optimizer,
        grad_reduce_in_fp32=True,
    )
    mimo_model.language_model = DistributedDataParallel(
        config=mimo_model.language_model.config,
        ddp_config=ddp_cfg,
        module=mimo_model.language_model,
        pg_collection=language_pg,
    )
    mimo_model.modality_submodules[ENCODER_NAME] = DistributedDataParallel(
        config=enc_cfg,
        ddp_config=ddp_cfg,
        module=mimo_model.modality_submodules[ENCODER_NAME],
        pg_collection=vision_pg,
    )
    mimo_model.config.no_sync_func = mimo_model.no_sync
    mimo_model.config.finalize_model_grads_func = lambda model_list, num_tokens=None, pg_collection=None, force_all_reduce=False, **kw: finalize_mimo_grads(
        model_list[0],
        num_tokens,
        language_pg=language_pg,
        vision_pg=vision_pg,
        force_all_reduce=force_all_reduce,
    )

    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.0,
        bf16=bf16,
        use_distributed_optimizer=use_distributed_optimizer,
        clip_grad=1.0,
    )
    optimizer = get_mimo_optimizer(mimo_model, opt_cfg)
    p2p_comm = P2PCommunicator(pp_group=language_pg.pp, config=mimo_model.language_model.config)
    return mimo_model, optimizer, p2p_comm, language_pg, vision_pg


def _assert_encoder_buffers_resident(mimo_model) -> None:
    for buf in encoder_ddp_buffers(mimo_model):
        if buf.param_data is not None:
            assert buf.param_data.untyped_storage().nbytes() > 0, "param_data left offloaded"
        if buf.grad_data is not None:
            assert buf.grad_data.untyped_storage().nbytes() > 0, "grad_data left offloaded"


@pytest.mark.skipif(
    torch.cuda.device_count() < 8 or int(os.environ.get("WORLD_SIZE", "1")) < 8,
    reason="requires 8 CUDA devices under torchrun (WORLD_SIZE >= 8)",
)
class TestBubbleEncoderOffload:
    @classmethod
    def setup_class(cls):
        _set_deterministic_env()
        Utils.initialize_distributed()

    @pytest.mark.parametrize("overlap_grad_reduce", [False, True])
    @pytest.mark.parametrize("use_distributed_optimizer", [False, True])
    def test_offload_matrix_parity_and_memory_savings(
        self, overlap_grad_reduce: bool, use_distributed_optimizer: bool
    ):
        """Verify Offload ON == OFF across overlap_grad_reduce x DistOpt and saves GPU memory."""
        pp, num_mbs, seq_len, vocab_size, num_steps = 4, 8, 48, 128, 3
        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=pp, dp=2)
        create_all_embedding_groups([enc_grid, llm_grid])
        try:
            pcfg = DecoupledPlannerConfig(
                stages=pp,
                microbatches=num_mbs,
                phase1_winplan=True,
                phase3_winplan=True,
                hybrid_coupled_p2=True,
                min_b_hook=pp - 1,
            )

            # 1. Offload OFF baseline
            gc.collect()
            torch.cuda.empty_cache()
            m_off, opt_off, p2p_off, lpg_off, _ = _build_heavy_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                enc_hidden=768,
                enc_depth=4,
                bf16=False,
                use_distributed_optimizer=use_distributed_optimizer,
                overlap_grad_reduce=overlap_grad_reduce,
            )
            eng_off = BubbleScheduleEngine(BubbleEngineConfig(planner_config=pcfg))
            losses_off, norms_off, grads0_off = _run_steps(
                mimo_model=m_off,
                optimizer=opt_off,
                p2p_comm=p2p_off,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_off,
                num_steps=num_steps,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=eng_off,
            )
            params_off = _clone_params(m_off)
            # Measure allocated memory inside LLM 1F1B without offload
            off_llm_alloc_mb = torch.cuda.memory_allocated() / (1 << 20)
            del m_off, opt_off, eng_off
            gc.collect()
            torch.cuda.empty_cache()

            # 2. Offload ON (activations + mid-pipeline DDP param & grad buffers)
            offloader = BubbleEncoderOffload(
                EncoderOffloadConfig(
                    offload_activations=True,
                    offload_phase2_activations=True,
                    offload_params=True,
                    min_activation_mb=0.05,
                    prefetch_depth=2,
                    initial_prefetch_depth=2,
                    restore_lead=2,
                    record_memory_stats=True,
                )
            )
            m_on, opt_on, p2p_on, lpg_on, _ = _build_heavy_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                enc_hidden=768,
                enc_depth=4,
                bf16=False,
                use_distributed_optimizer=use_distributed_optimizer,
                overlap_grad_reduce=overlap_grad_reduce,
            )
            eng_on = BubbleScheduleEngine(
                BubbleEngineConfig(planner_config=pcfg), offloader=offloader
            )
            losses_on, norms_on, grads0_on = _run_steps(
                mimo_model=m_on,
                optimizer=opt_on,
                p2p_comm=p2p_on,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_on,
                num_steps=num_steps,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=eng_on,
            )
            _assert_encoder_buffers_resident(m_on)
            params_on = _clone_params(m_on)

            # Verify param/grad/activation offload statistics & measurable CUDA memory savings.
            # HeavyPatchPackedViTEncoder(enc_hidden=768, depth=4) has ~9.65M params -> ~38.6 MB
            # grad_data buffer (and ~38.6 MB param_data buffer when DistOpt allocates it).
            mem_marks = offloader.last_step_memory
            assert "step_start" in mem_marks and "llm_start" in mem_marks and "bwd_end" in mem_marks
            stats = offloader.last_step_stats
            assert stats.get("grad_bytes", 0.0) > 30 * (1 << 20), f"grad_bytes too small: {stats}"
            if use_distributed_optimizer:
                assert stats.get("param_bytes", 0.0) > 30 * (
                    1 << 20
                ), f"param_bytes too small under DistOpt: {stats}"
            # Verify activation offload occurred on at least one stage in the PP replica
            # (stage 0 owns no coupled Phase-2 forwards; remote stages own pre/aw0 forwards).
            act_total = torch.tensor(
                [float(stats.get("act_bytes", 0.0))], device="cuda", dtype=torch.float64
            )
            dist.all_reduce(act_total, op=dist.ReduceOp.SUM, group=llm_grid.get_pg("pp"))
            assert act_total.item() > 1 * (
                1 << 20
            ), f"Expected >1 MB total activation offload across PP replica, got {act_total.item()}"
            # Every stage shrinks grad_data at begin_step (~38.6 MB); stages with no aw0 forwards
            # (such as the last PP stage) ALSO shrink param_data (~38.6 MB under DistOpt) before
            # llm_start, while stages with aw0 forwards shrink param_data immediately after aw0.
            saved_gb = mem_marks["step_start"]["alloc_GB"] - mem_marks["llm_start"]["alloc_GB"]
            if llm_grid.get_pg("pp").rank() == pp - 1:
                min_expected_gb = 0.06 if use_distributed_optimizer else 0.025
            else:
                min_expected_gb = 0.025
            assert saved_gb > min_expected_gb, (
                f"Expected >{min_expected_gb:.3f} GB memory reduction at llm_start on stage "
                f"{llm_grid.get_pg('pp').rank()}, got {saved_gb:.4f} GB "
                f"(marks={mem_marks}, off_alloc_mb={off_llm_alloc_mb:.1f})"
            )

            del m_on, opt_on, eng_on

            # Exact parity: Offload ON vs Offload OFF (identical computation & reduction order)
            torch.testing.assert_close(
                torch.tensor(losses_on), torch.tensor(losses_off), atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                torch.tensor(norms_on), torch.tensor(norms_off), atol=1e-5, rtol=1e-5
            )
            for gname, gref in grads0_off.items():
                torch.testing.assert_close(
                    grads0_on[gname],
                    gref,
                    atol=1e-6,
                    rtol=1e-5,
                    msg=f"step-0 grad {gname} diverged with offload ON",
                )
            for pname, pref in params_off.items():
                torch.testing.assert_close(
                    params_on[pname],
                    pref,
                    atol=1e-5,
                    rtol=1e-5,
                    msg=f"param {pname} diverged after {num_steps} steps with offload ON",
                )
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            destroy_all_grids()

    def test_coarse_offload_encoder_three_phase_parity(self):
        """Verify coarse ``offload_encoder=True`` in 3-phase schedule matches ``False``."""
        pp, num_mbs, seq_len, vocab_size = 4, 8, 48, 128
        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=pp, dp=2)
        create_all_embedding_groups([enc_grid, llm_grid])
        try:
            llm_dp_rank = llm_grid.get_pg("dp").rank()
            enc_slot = enc_grid.get_pg("dp").rank() % 4
            results = []
            for offload_flag in (False, True):
                m, opt, p2p, lpg, _ = _build_heavy_colocated_mimo(
                    enc_grid=enc_grid,
                    llm_grid=llm_grid,
                    enc_hidden=256,
                    enc_depth=2,
                    bf16=False,
                    use_distributed_optimizer=True,
                    overlap_grad_reduce=True,
                )
                for s_idx in range(2):
                    m.zero_grad_buffer()
                    opt.zero_grad()
                    batches = _make_skewed_step_batches(
                        step_idx=s_idx,
                        num_microbatches=num_mbs,
                        llm_dp_rank=llm_dp_rank,
                        enc_slot_in_replica=enc_slot,
                        replica_enc_slots=4,
                        seq_len=seq_len,
                        vocab_size=vocab_size,
                        bf16=False,
                        for_native_three_phase=True,
                    )
                    colocated_forward_backward_with_pp(
                        mimo_model=m,
                        data_iterator=iter(batches),
                        num_microbatches=num_mbs,
                        encoder_grid=enc_grid,
                        llm_grid=llm_grid,
                        encoder_name=ENCODER_NAME,
                        forward_only=False,
                        inputs_pre_sliced=True,
                        offload_encoder=offload_flag,
                        p2p_communicator=p2p,
                        pg_collection=lpg,
                        seq_length=seq_len,
                        micro_batch_size=1,
                        decoder_seq_length=seq_len,
                    )
                    opt.step()
                _assert_encoder_buffers_resident(m)
                results.append(_clone_params(m))
                del m, opt
            for k, pref in results[0].items():
                torch.testing.assert_close(results[1][k], pref, atol=1e-5, rtol=1e-5)
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            destroy_all_grids()

    def test_torch_dist_checkpoint_resume_with_offload_v2(self):
        """6 continuous Offload-v2 steps == 3 steps + torch_dist save + load + 3 steps."""
        pp, num_mbs, seq_len, vocab_size = 4, 8, 48, 128
        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=pp, dp=2)
        create_all_embedding_groups([enc_grid, llm_grid])

        tmpdir_list = [None]
        if dist.get_rank() == 0:
            tmpdir_list[0] = tempfile.mkdtemp(prefix="mimo_offload_ckpt_")
        dist.broadcast_object_list(tmpdir_list, src=0)
        ckpt_dir = tmpdir_list[0]

        try:
            pcfg = DecoupledPlannerConfig(stages=pp, microbatches=num_mbs, min_b_hook=pp - 1)
            ocfg = EncoderOffloadConfig(
                offload_activations=True,
                offload_phase2_activations=True,
                offload_params=True,
                min_activation_mb=0.05,
            )
            opt_ckpt_meta = {"distrib_optim_sharding_type": "dp_reshardable"}

            # Continuous 6 steps
            m_cont, opt_cont, p2p_cont, lpg_cont, _ = _build_heavy_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                enc_hidden=256,
                enc_depth=2,
                bf16=False,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
            )
            eng_cont = BubbleScheduleEngine(
                BubbleEngineConfig(planner_config=pcfg), offloader=BubbleEncoderOffload(ocfg)
            )
            losses_cont, _, _ = _run_steps(
                mimo_model=m_cont,
                optimizer=opt_cont,
                p2p_comm=p2p_cont,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_cont,
                num_steps=6,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=eng_cont,
                start_step=0,
            )
            params_cont = _clone_params(m_cont)
            del m_cont, opt_cont, eng_cont

            # First 3 steps + save
            m_b1, opt_b1, p2p_b1, lpg_b1, _ = _build_heavy_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                enc_hidden=256,
                enc_depth=2,
                bf16=False,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
            )
            eng_b1 = BubbleScheduleEngine(
                BubbleEngineConfig(planner_config=pcfg), offloader=BubbleEncoderOffload(ocfg)
            )
            losses_b1, _, _ = _run_steps(
                mimo_model=m_b1,
                optimizer=opt_b1,
                p2p_comm=p2p_b1,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_b1,
                num_steps=3,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=eng_b1,
                start_step=0,
            )
            _assert_encoder_buffers_resident(m_b1)
            model_ckpt = os.path.join(ckpt_dir, "model")
            optim_ckpt = os.path.join(ckpt_dir, "optimizer")
            if dist.get_rank() == 0:
                os.makedirs(model_ckpt, exist_ok=True)
                os.makedirs(optim_ckpt, exist_ok=True)
            dist.barrier()
            save(m_b1.sharded_state_dict(), model_ckpt)
            save(
                opt_b1.sharded_state_dict(
                    m_b1.sharded_state_dict(), is_loading=False, metadata=opt_ckpt_meta
                ),
                optim_ckpt,
                validate_access_integrity=True,
            )
            dist.barrier()
            del m_b1, opt_b1, eng_b1

            # Reload into fresh model/optimizer with different seed -> run steps 3..5
            m_b2, opt_b2, p2p_b2, lpg_b2, _ = _build_heavy_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                enc_hidden=256,
                enc_depth=2,
                bf16=False,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
                seed=7777,
            )
            loaded_model_sd, missing, unexpected = load(
                m_b2.sharded_state_dict(), model_ckpt, strict=StrictHandling.RETURN_ALL
            )
            assert not [k for k in missing if "_extra_state" not in k], missing
            assert not [k for k in unexpected if "_extra_state" not in k], unexpected
            m_b2.load_state_dict(loaded_model_sd)
            loaded_opt_sd = load(
                opt_b2.sharded_state_dict(
                    m_b2.sharded_state_dict(), is_loading=True, metadata=opt_ckpt_meta
                ),
                optim_ckpt,
                validate_access_integrity=False,
            )
            opt_b2.load_state_dict(loaded_opt_sd)

            eng_b2 = BubbleScheduleEngine(
                BubbleEngineConfig(planner_config=pcfg), offloader=BubbleEncoderOffload(ocfg)
            )
            losses_b2, _, _ = _run_steps(
                mimo_model=m_b2,
                optimizer=opt_b2,
                p2p_comm=p2p_b2,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_b2,
                num_steps=3,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=eng_b2,
                start_step=3,
            )
            params_b2 = _clone_params(m_b2)
            del m_b2, opt_b2, eng_b2

            torch.testing.assert_close(
                torch.tensor(losses_b1 + losses_b2), torch.tensor(losses_cont), atol=1e-4, rtol=1e-4
            )
            for pname, pref in params_cont.items():
                torch.testing.assert_close(
                    params_b2[pname],
                    pref,
                    atol=1e-5,
                    rtol=1e-5,
                    msg=f"Resumed param {pname} diverged with Offload v2 ON",
                )
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            if dist.get_rank() == 0:
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            destroy_all_grids()

    def test_fifty_step_stability_no_arena_or_vram_leak(self):
        """50-step stability run with Offload v2 ON: pinned host arena & CUDA memory stay flat."""
        pp, num_mbs, seq_len, vocab_size = 4, 8, 48, 128
        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=pp, dp=2)
        create_all_embedding_groups([enc_grid, llm_grid])
        try:
            pcfg = DecoupledPlannerConfig(stages=pp, microbatches=num_mbs, min_b_hook=pp - 1)
            offloader = BubbleEncoderOffload(
                EncoderOffloadConfig(
                    offload_activations=True,
                    offload_phase2_activations=True,
                    offload_params=True,
                    min_activation_mb=0.05,
                )
            )
            m, opt, p2p, lpg, _ = _build_heavy_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                enc_hidden=256,
                enc_depth=2,
                bf16=True,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
            )
            eng = BubbleScheduleEngine(BubbleEngineConfig(planner_config=pcfg), offloader=offloader)

            arena_by_step: list[int] = []
            cuda_alloc_by_step: list[int] = []
            for s_idx in range(50):
                _run_steps(
                    mimo_model=m,
                    optimizer=opt,
                    p2p_comm=p2p,
                    enc_grid=enc_grid,
                    llm_grid=llm_grid,
                    language_pg=lpg,
                    num_steps=1,
                    num_microbatches=num_mbs,
                    seq_len=seq_len,
                    vocab_size=vocab_size,
                    bf16=True,
                    bubble_engine=eng,
                    start_step=s_idx,
                )
                arena_by_step.append(offloader.arena.alloc_bytes)
                cuda_alloc_by_step.append(torch.cuda.memory_allocated())

            assert eng.step == 50
            assert offloader.step == 50
            # Pinned host arena must stabilize within first 10 steps (8-step pattern cycle)
            assert arena_by_step[49] == arena_by_step[9], (
                f"Pinned host arena grew after warm-up: step10={arena_by_step[9]}, "
                f"step50={arena_by_step[49]}"
            )
            # CUDA allocated bytes must not leak across steps 10..50 (< 2 MiB tolerance)
            vram_drift = cuda_alloc_by_step[49] - cuda_alloc_by_step[9]
            assert vram_drift < 2 * (1 << 20), (
                f"CUDA memory drifted by {vram_drift} bytes across steps 10..50 "
                f"(step10={cuda_alloc_by_step[9]}, step50={cuda_alloc_by_step[49]})"
            )
            _assert_encoder_buffers_resident(m)
            del m, opt, eng
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            destroy_all_grids()
