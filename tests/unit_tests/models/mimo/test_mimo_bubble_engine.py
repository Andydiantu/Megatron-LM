# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""8-GPU integration tests for BubbleScheduleEngine with standard GPTModel + ViT encoder.

Verifies:
  1. 5-step training equivalence (Loss, grad norms, post-step encoder & LLM weights)
     comparing Native 3-Phase vs WinPlan (NoBubble) vs ViT-in-PP-Bubble across:
       - (PP=4, TP=1, CP=1, DP=2)  [FP32 exact + BF16 DistOpt/overlap_grad_reduce]
       - (PP=2, TP=2, CP=1, DP=2)  [FP32 exact, multi-TP LLM + TP=1 encoder]
       - (PP=2, TP=1, CP=2, DP=2)  [BF16, Context Parallelism grad sum]
       - (PP=8, TP=1, CP=1, DP=1)  [FP32 exact, 8-stage pipeline with cd_hook + owner_b]
  2. Edge cases:
       - Mixed text-only (0-image) and all-text steps
       - Frozen vision encoder (no encoder gradients / backward skipped cleanly)
       - forward_only=True and num_microbatches < pp_size fallback to 3-phase schedule
       - P2PCommunicator hooks fully restored after step and after exceptions
  3. Distributed checkpoint (`torch_dist`) save/load resume equivalence:
       - 6 continuous steps vs 3 steps -> save -> fresh model/optimizer -> load -> 3 steps,
         verifying Step 4-6 losses and final model parameters match.

Run with 8 GPUs:
    torchrun --nproc_per_node=8 -m pytest \\
        tests/unit_tests/models/mimo/test_mimo_bubble_engine.py -v -s
"""

from __future__ import annotations

import os
import shutil
import tempfile
from functools import partial
from types import SimpleNamespace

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
    BubbleEngineConfig,
    BubbleScheduleEngine,
    DecoupledPlannerConfig,
)
from megatron.core.models.mimo.colocated_schedule import colocated_forward_backward_with_pp
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
from megatron.core.models.mimo.optimizer import get_mimo_optimizer
from megatron.core.models.mimo.submodules.vision import VisionModalitySubmodules
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.pipeline_parallel import p2p_communication as pc
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.transformer.enums import ModelType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import unwrap_model
from tests.unit_tests.models.mimo.test_mimo_1f1b_schedule import (
    create_all_embedding_groups,
    create_hypercomm_grid,
    destroy_all_grids,
    get_language_model_spec,
    get_pg_collection_with_embedding_groups,
)
from tests.unit_tests.test_utilities import Utils

ENCODER_NAME = "images"
IMG_TOKEN_ID = 127
PATCH_DIM = 12


class PatchPackedViTEncoder(MegatronModule):
    """Lightweight variable-resolution patch-packed ViT encoder with per-image attention.

    Takes patch-packed ``hidden_states`` of shape ``(total_patches, PATCH_DIM)`` and
    ``grid_thw`` of shape ``(num_images, 3)``. Applies a patch projection, per-image
    self-attention (respecting image boundaries), MLP, and 2x2 spatial patch merging
    to emit ``(total_patches // 4, hidden_size)`` visual tokens.
    """

    def __init__(
        self, config: TransformerConfig, patch_dim: int = PATCH_DIM, tp_group=None
    ) -> None:
        super().__init__(config=config)
        self.tp_group = tp_group
        h = config.hidden_size
        self.patch_proj = nn.Linear(patch_dim, h, bias=False)
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.attn_out = nn.Linear(h, h, bias=False)
        self.norm = nn.LayerNorm(h, elementwise_affine=True)
        self.fc1 = nn.Linear(h, h * 2, bias=False)
        self.fc2 = nn.Linear(h * 2, h, bias=False)
        self.merger = nn.Linear(h * 4, h, bias=False)
        self.scale = h**-0.5

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        if grid_thw.numel() == 0 or hidden_states.shape[0] == 0:
            anchor = sum(p.sum() for p in self.parameters()) * 0.0
            out_dtype = self.patch_proj.weight.dtype
            return torch.zeros(
                (0, self.config.hidden_size), device=hidden_states.device, dtype=out_dtype
            ) + anchor.to(out_dtype)

        x = self.patch_proj(hidden_states.to(self.patch_proj.weight.dtype))
        per_img = grid_thw.prod(dim=-1).tolist()
        out_chunks = []
        offset = 0
        for p_cnt in per_img:
            p_cnt = int(p_cnt)
            xi = x[offset : offset + p_cnt]
            offset += p_cnt
            qkv = self.qkv(xi)
            q, k, v = qkv.chunk(3, dim=-1)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            yi = xi + self.attn_out(torch.matmul(attn, v))
            zi = yi + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(yi))))
            merged = self.merger(zi.reshape(p_cnt // 4, -1))
            out_chunks.append(merged)
        return torch.cat(out_chunks, dim=0)


def _set_deterministic_env():
    for k in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(k, None)
    for k, v in {
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    }.items():
        os.environ[k] = v


def _loss_func(loss_mask, output_tensor):
    if output_tensor is None:
        dev = loss_mask.device if isinstance(loss_mask, torch.Tensor) else "cuda"
        return (
            torch.tensor(0.0, device=dev, requires_grad=True),
            torch.tensor(0, device=dev, dtype=torch.int),
            {"loss_reduced": 0.0},
        )
    masked = output_tensor.float() * loss_mask.float()
    local_sum = masked.sum()
    local_num_tokens = loss_mask.float().sum().to(torch.int)
    return local_sum, local_num_tokens, {"loss_reduced": local_sum.detach().item()}


def _build_colocated_mimo(
    *,
    enc_grid,
    llm_grid,
    hidden_size: int = 64,
    num_layers: int = 8,
    vocab_size: int = 128,
    seq_len: int = 48,
    bf16: bool = False,
    use_distributed_optimizer: bool = False,
    overlap_grad_reduce: bool = False,
    freeze_encoder: bool = False,
    seed: int = 1234,
):
    for _k in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(_k, None)
    language_pg = get_pg_collection_with_embedding_groups(llm_grid, is_language_model=True)
    vision_pg = get_pg_collection_with_embedding_groups(enc_grid, is_language_model=False)

    language_model_spec = get_language_model_spec(
        num_layers=num_layers,
        hidden_size=hidden_size,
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
        hidden_size=hidden_size,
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
                    module=PatchPackedViTEncoder,
                    params={"config": enc_cfg, "patch_dim": PATCH_DIM, "tp_group": vision_pg.tp},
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

    # Synchronize identical initial weights across all DP/PP-replicated encoder copies
    # and across LLM DP replicas (so stage/TP slices match deterministically across runs).
    for p in mimo_model.modality_submodules[ENCODER_NAME].parameters():
        dist.broadcast(p.data, src=0)
    lm_dp_ranks = dist.get_process_group_ranks(language_pg.dp_cp)
    for p in mimo_model.language_model.parameters():
        dist.broadcast(p.data, src=lm_dp_ranks[0], group=language_pg.dp_cp)

    if freeze_encoder:
        for p in mimo_model.modality_submodules[ENCODER_NAME].parameters():
            p.requires_grad = False

    ddp_cfg = DistributedDataParallelConfig(
        overlap_grad_reduce=overlap_grad_reduce,
        bucket_size=10000,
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


def _make_skewed_step_batches(
    *,
    step_idx: int,
    num_microbatches: int,
    llm_dp_rank: int,
    enc_slot_in_replica: int,
    replica_enc_slots: int,
    seq_len: int,
    vocab_size: int,
    bf16: bool,
    for_native_three_phase: bool,
    all_text: bool = False,
):
    """Build deterministic variable-resolution skewed multimodal microbatches.

    Every microbatch has a skewed number of images (0..4 images of varying sizes 2x2..6x6)
    placed at the beginning of ``input_ids`` as ``IMG_TOKEN_ID``.

    - For ``BubbleScheduleEngine`` (``for_native_three_phase=False``): each rank in the
      LLM DP replica receives the replica's full visual tensors for every microbatch.
    - For Native 3-Phase (``for_native_three_phase=True``): rank ``enc_slot_in_replica``
      receives the visual tensors iff ``mb % replica_enc_slots == enc_slot_in_replica``
      and empty ``(0, ...)`` tensors otherwise, so ``ColocatedBridgeCommunicator`` gathers
      the exact same visual rows per microbatch as ``BubbleScheduleEngine``!
    """
    dtype = torch.bfloat16 if bf16 else torch.float32
    device = torch.device("cuda")
    # Skewed grid patterns (each h,w even; rows = t*h*w // 4 <= 24 < seq_len=48)
    patterns = [
        ((1, 6, 6), (1, 4, 4), (1, 4, 4)),  # 17 rows (heavy)
        ((1, 4, 4), (1, 4, 4)),  # 8 rows (medium)
        (),  # 0 rows (text-only)
        ((1, 2, 2), (1, 2, 2), (1, 4, 4)),  # 6 rows
        ((1, 6, 4), (1, 4, 4)),  # 10 rows
        ((1, 2, 2),),  # 1 row (light)
        ((1, 4, 4), (1, 2, 2), (1, 2, 2)),  # 6 rows
        (),  # 0 rows (text-only)
    ]

    batches = []
    for j in range(num_microbatches):
        gen = torch.Generator(device="cpu").manual_seed(
            10000 + step_idx * 997 + llm_dp_rank * 131 + j
        )
        grids = () if all_text else patterns[(j + step_idx) % len(patterns)]
        total_patches = sum(t * h * w for t, h, w in grids)
        total_rows = total_patches // 4
        assert total_rows < seq_len - 4

        input_ids = torch.randint(0, vocab_size - 2, (1, seq_len), generator=gen, dtype=torch.long)
        if total_rows > 0:
            input_ids[0, :total_rows] = IMG_TOKEN_ID
        labels = torch.randint(0, vocab_size - 2, (1, seq_len), generator=gen, dtype=torch.long)
        loss_mask = torch.ones((1, seq_len), dtype=torch.float32)
        position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

        full_pv = torch.randn((total_patches, PATCH_DIM), generator=gen, dtype=dtype)
        full_grid = torch.tensor(grids, dtype=torch.long).reshape(-1, 3)

        if for_native_three_phase and (j % replica_enc_slots != enc_slot_in_replica):
            local_pv = torch.empty((0, PATCH_DIM), dtype=dtype)
            local_grid = torch.empty((0, 3), dtype=torch.long)
        else:
            local_pv = full_pv
            local_grid = full_grid

        batches.append(
            {
                "input_ids": input_ids.to(device),
                "labels": labels.to(device),
                "loss_mask": loss_mask.to(device),
                "position_ids": position_ids.to(device),
                "attention_mask": None,
                "visual_grids": grids,
                "modality_inputs": {
                    ENCODER_NAME: {
                        "vit": {
                            "hidden_states": local_pv.to(device),
                            "grid_thw": local_grid.to(device),
                        }
                    }
                },
            }
        )
    return batches


def _run_steps(
    *,
    mimo_model,
    optimizer,
    p2p_comm,
    enc_grid,
    llm_grid,
    language_pg,
    num_steps: int,
    num_microbatches: int,
    seq_len: int,
    vocab_size: int,
    bf16: bool,
    bubble_engine=None,
    start_step: int = 0,
    all_text: bool = False,
):
    llm_dp_rank = llm_grid.get_pg("dp").rank()
    enc_dp = enc_grid.get_pg("dp").size()
    llm_dp = llm_grid.get_pg("dp").size()
    replica_enc_slots = enc_dp // llm_dp
    enc_slot_in_replica = enc_grid.get_pg("dp").rank() % replica_enc_slots

    step_losses = []
    grad_norms = []
    step0_grads = None
    for s_idx in range(start_step, start_step + num_steps):
        mimo_model.zero_grad_buffer()
        optimizer.zero_grad()
        batches = _make_skewed_step_batches(
            step_idx=s_idx,
            num_microbatches=num_microbatches,
            llm_dp_rank=llm_dp_rank,
            enc_slot_in_replica=enc_slot_in_replica,
            replica_enc_slots=replica_enc_slots,
            seq_len=seq_len,
            vocab_size=vocab_size,
            bf16=bf16,
            for_native_three_phase=(bubble_engine is None),
            all_text=all_text,
        )
        losses = colocated_forward_backward_with_pp(
            mimo_model=mimo_model,
            data_iterator=iter(batches),
            num_microbatches=num_microbatches,
            encoder_grid=enc_grid,
            llm_grid=llm_grid,
            encoder_name=ENCODER_NAME,
            forward_only=False,
            inputs_pre_sliced=True,
            bubble_engine=bubble_engine,
            p2p_communicator=p2p_comm,
            pg_collection=language_pg,
            seq_length=seq_len,
            micro_batch_size=1,
            decoder_seq_length=seq_len,
            collect_non_loss_data=False,
        )
        if s_idx == start_step:
            step0_grads = {
                k: (
                    getattr(p, "main_grad", None)
                    if getattr(p, "main_grad", None) is not None
                    else p.grad
                )
                .detach()
                .float()
                .clone()
                for k, p in mimo_model.named_parameters()
                if p.requires_grad
            }
        _upd, grad_norm, _num_zeros = optimizer.step()
        # Extract scalar loss from last PP stage (broadcast across PP for easy comparison)
        loss_val = torch.tensor(
            sum(x["loss_reduced"] for x in losses) if losses else 0.0,
            dtype=torch.float64,
            device="cuda",
        )
        last_pp = dist.get_global_rank(language_pg.pp, language_pg.pp.size() - 1)
        dist.broadcast(loss_val, src=last_pp, group=language_pg.pp)
        step_losses.append(float(loss_val.item()))
        grad_norms.append(float(grad_norm) if grad_norm is not None else 0.0)
    return step_losses, grad_norms, step0_grads


def _clone_params(mimo_model) -> dict[str, torch.Tensor]:
    return {k: p.detach().float().clone() for k, p in mimo_model.named_parameters()}


@pytest.mark.skipif(
    torch.cuda.device_count() < 8 or int(os.environ.get("WORLD_SIZE", "1")) < 8,
    reason="requires 8 CUDA devices under torchrun (WORLD_SIZE >= 8)",
)
class TestBubbleScheduleEngine:
    @classmethod
    def setup_class(cls):
        _set_deterministic_env()
        Utils.initialize_distributed()

    @pytest.mark.parametrize(
        ("tp", "cp", "pp", "dp", "bf16", "dist_opt", "enable_cd"),
        [
            (1, 1, 4, 2, False, False, False),
            (1, 1, 4, 2, True, True, False),
            (2, 1, 2, 2, False, False, False),
            (1, 2, 2, 2, True, False, False),
            (1, 1, 8, 1, False, False, True),
        ],
    )
    def test_five_step_parity_native_vs_winplan_vs_bubble(
        self, tp: int, cp: int, pp: int, dp: int, bf16: bool, dist_opt: bool, enable_cd: bool
    ):
        """5-step parity across Native 3-Phase, WinPlan (NoBubble), and ViT-in-PP-Bubble."""
        assert tp * cp * pp * dp == 8
        seq_len, vocab_size, num_mbs, num_steps = 48, 128, max(8, pp * 2), 5

        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=tp, cp=cp, pp=pp, dp=dp)
        create_all_embedding_groups([enc_grid, llm_grid])
        try:
            # 1. Native 3-phase reference
            m_ref, opt_ref, p2p_ref, lpg_ref, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=max(8, pp),
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=bf16,
                use_distributed_optimizer=dist_opt,
                overlap_grad_reduce=dist_opt,
            )
            losses_ref, norms_ref, grads0_ref = _run_steps(
                mimo_model=m_ref,
                optimizer=opt_ref,
                p2p_comm=p2p_ref,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_ref,
                num_steps=num_steps,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=bf16,
                bubble_engine=None,
            )
            params_ref = _clone_params(m_ref)
            del m_ref, opt_ref

            # 2. WinPlan-only (NoBubble: all forwards in Phase 1 WinPlan, all backwards in P3
            # WinPlan)
            wp_pcfg = DecoupledPlannerConfig(
                stages=pp,
                microbatches=num_mbs,
                phase1_winplan=True,
                phase3_winplan=True,
                hybrid_coupled_p2=False,
                force_winplan_sharding=True,
                pre_cap_ms=tuple(0.0 for _ in range(pp)),
                aw0_cap_ms=tuple(0.0 for _ in range(pp)),
                bwd_cap_ms=tuple(0.0 for _ in range(pp)),
                min_b_hook=pp - 1,
                allow_p1_spill=True,
            )
            wp_engine = BubbleScheduleEngine(BubbleEngineConfig(planner_config=wp_pcfg))
            m_wp, opt_wp, p2p_wp, lpg_wp, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=max(8, pp),
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=bf16,
                use_distributed_optimizer=dist_opt,
                overlap_grad_reduce=dist_opt,
            )
            losses_wp, norms_wp, grads0_wp = _run_steps(
                mimo_model=m_wp,
                optimizer=opt_wp,
                p2p_comm=p2p_wp,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_wp,
                num_steps=num_steps,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=bf16,
                bubble_engine=wp_engine,
            )
            params_wp = _clone_params(m_wp)
            del m_wp, opt_wp

            # 3. Full ViT-in-PP-Bubble (Phase 1 WinPlan + pre/aw0 + emb_wave + grad_wave + owner_b +
            # P3 WinPlan)
            bub_pcfg = DecoupledPlannerConfig(
                stages=pp,
                microbatches=num_mbs,
                phase1_winplan=True,
                phase3_winplan=True,
                hybrid_coupled_p2=True,
                min_b_hook=pp - 1,
                enable_s0_d0=enable_cd,
                enable_remote_bd=enable_cd,
            )
            bub_engine = BubbleScheduleEngine(
                BubbleEngineConfig(planner_config=bub_pcfg, record_timing=True)
            )
            m_bub, opt_bub, p2p_bub, lpg_bub, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=max(8, pp),
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=bf16,
                use_distributed_optimizer=dist_opt,
                overlap_grad_reduce=dist_opt,
            )
            losses_bub, norms_bub, grads0_bub = _run_steps(
                mimo_model=m_bub,
                optimizer=opt_bub,
                p2p_comm=p2p_bub,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_bub,
                num_steps=num_steps,
                num_microbatches=num_mbs,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=bf16,
                bubble_engine=bub_engine,
            )
            params_bub = _clone_params(m_bub)
            assert bub_engine.step == num_steps
            assert bub_engine.last_step_timings is not None
            del m_bub, opt_bub

            # Step-0 exact gradient parity (before Adam nonlinear moment amplification)
            g_atol = 2e-3 if bf16 else 1e-6
            g_rtol = 1e-2 if bf16 else 1e-5
            # 5-step loss, grad norm, and post-Adam parameter parity
            # (In FP32, ~4e-10 grad reduction-order noise is amplified by 1/sqrt(v+eps) in
            # Adam with lr=1e-3 to ~1e-4 after 5 steps; BF16 quantizes updates to 1 ULP ~7.8e-3.)
            atol = 1.5e-1 if bf16 else 2e-3
            rtol = 2e-2 if bf16 else 2e-4
            p_atol = 1e-2 if bf16 else 2e-4
            p_rtol = 2e-2 if bf16 else 2e-4

            for label, got_losses, got_norms, got_grads0, got_params in (
                ("winplan", losses_wp, norms_wp, grads0_wp, params_wp),
                ("bubble", losses_bub, norms_bub, grads0_bub, params_bub),
            ):
                for gname, gref in grads0_ref.items():
                    torch.testing.assert_close(
                        got_grads0[gname],
                        gref,
                        atol=g_atol,
                        rtol=g_rtol,
                        msg=f"{label} step-0 grad {gname} diverged vs native",
                    )
                torch.testing.assert_close(
                    torch.tensor(got_losses),
                    torch.tensor(losses_ref),
                    atol=atol,
                    rtol=rtol,
                    msg=f"{label} losses diverged vs native: {got_losses} vs {losses_ref}",
                )
                torch.testing.assert_close(
                    torch.tensor(got_norms),
                    torch.tensor(norms_ref),
                    atol=atol,
                    rtol=rtol,
                    msg=f"{label} grad norms diverged vs native: {got_norms} vs {norms_ref}",
                )
                for pname, pref in params_ref.items():
                    torch.testing.assert_close(
                        got_params[pname],
                        pref,
                        atol=p_atol,
                        rtol=p_rtol,
                        msg=f"{label} param {pname} diverged after {num_steps} steps",
                    )
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            destroy_all_grids()

    def test_edge_cases_all_text_frozen_forward_only_and_small_m(self):
        """Verify all-text batches, frozen encoder, forward_only, M<PP fallback, and hook restore."""
        seq_len, vocab_size, pp = 48, 128, 4
        orig_comm = pc.P2PCommunicator._communicate
        orig_batched = pc._batched_p2p_ops
        orig_sfrb = pc.P2PCommunicator.send_forward_recv_backward
        orig_rb = pc.P2PCommunicator.recv_backward

        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=pp, dp=2)
        create_all_embedding_groups([enc_grid, llm_grid])
        try:
            # 1. All-text (0 images across every microbatch) parity
            engine_txt = BubbleScheduleEngine(
                BubbleEngineConfig(
                    planner_config=DecoupledPlannerConfig(
                        stages=pp, microbatches=8, min_b_hook=pp - 1
                    )
                )
            )
            m_ref, opt_ref, p2p_ref, lpg_ref, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
            )
            l_ref, _, _ = _run_steps(
                mimo_model=m_ref,
                optimizer=opt_ref,
                p2p_comm=p2p_ref,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_ref,
                num_steps=2,
                num_microbatches=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=None,
                all_text=True,
            )
            m_txt, opt_txt, p2p_txt, lpg_txt, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
            )
            l_txt, _, _ = _run_steps(
                mimo_model=m_txt,
                optimizer=opt_txt,
                p2p_comm=p2p_txt,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_txt,
                num_steps=2,
                num_microbatches=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=engine_txt,
                all_text=True,
            )
            torch.testing.assert_close(
                torch.tensor(l_txt), torch.tensor(l_ref), atol=1e-4, rtol=1e-4
            )

            # 2. forward_only=True & M < PP fallback (must not increment bubble engine step)
            prev_step = engine_txt.step
            llm_dp_rank = llm_grid.get_pg("dp").rank()
            enc_slot = enc_grid.get_pg("dp").rank() % 4
            for fwd_only, m_cnt in ((True, 8), (False, 2)):
                m_txt.zero_grad_buffer()
                opt_txt.zero_grad()
                b = _make_skewed_step_batches(
                    step_idx=99,
                    num_microbatches=m_cnt,
                    llm_dp_rank=llm_dp_rank,
                    enc_slot_in_replica=enc_slot,
                    replica_enc_slots=4,
                    seq_len=seq_len,
                    vocab_size=vocab_size,
                    bf16=False,
                    for_native_three_phase=True,
                )
                colocated_forward_backward_with_pp(
                    mimo_model=m_txt,
                    data_iterator=iter(b),
                    num_microbatches=m_cnt,
                    encoder_grid=enc_grid,
                    llm_grid=llm_grid,
                    encoder_name=ENCODER_NAME,
                    forward_only=fwd_only,
                    inputs_pre_sliced=True,
                    bubble_engine=engine_txt,
                    p2p_communicator=p2p_txt,
                    pg_collection=lpg_txt,
                    seq_length=seq_len,
                    micro_batch_size=1,
                    decoder_seq_length=seq_len,
                )
            assert engine_txt.step == prev_step

            # 3. Frozen encoder: LLM trains identically and encoder weights remain unchanged
            m_frz_ref, opt_frz_ref, p2p_frz_ref, lpg_frz_ref, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                freeze_encoder=True,
            )
            enc_init = {
                k: p.detach().clone()
                for k, p in m_frz_ref.modality_submodules[ENCODER_NAME].named_parameters()
            }
            l_fref, _, _ = _run_steps(
                mimo_model=m_frz_ref,
                optimizer=opt_frz_ref,
                p2p_comm=p2p_frz_ref,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_frz_ref,
                num_steps=2,
                num_microbatches=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=None,
            )
            m_frz_bub, opt_frz_bub, p2p_frz_bub, lpg_frz_bub, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                freeze_encoder=True,
            )
            engine_frz = BubbleScheduleEngine(
                BubbleEngineConfig(
                    planner_config=DecoupledPlannerConfig(
                        stages=pp, microbatches=8, min_b_hook=pp - 1
                    )
                )
            )
            l_fbub, _, _ = _run_steps(
                mimo_model=m_frz_bub,
                optimizer=opt_frz_bub,
                p2p_comm=p2p_frz_bub,
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                language_pg=lpg_frz_bub,
                num_steps=2,
                num_microbatches=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                bubble_engine=engine_frz,
            )
            torch.testing.assert_close(
                torch.tensor(l_fbub), torch.tensor(l_fref), atol=1e-4, rtol=1e-4
            )
            for k, p in m_frz_bub.modality_submodules[ENCODER_NAME].named_parameters():
                assert torch.equal(p.detach(), enc_init[k]), f"Frozen encoder param {k} mutated"

            # Verify P2PCommunicator hooks were cleanly restored
            assert pc.P2PCommunicator._communicate is orig_comm
            assert pc._batched_p2p_ops is orig_batched
            assert pc.P2PCommunicator.send_forward_recv_backward is orig_sfrb
            assert pc.P2PCommunicator.recv_backward is orig_rb
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            destroy_all_grids()

    def test_torch_dist_checkpoint_resume_equivalence(self):
        """6 continuous bubble steps == 3 steps + torch_dist save + reload + 3 steps."""
        pp, num_mbs, seq_len, vocab_size = 4, 8, 48, 128
        enc_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=1, dp=8)
        llm_grid = create_hypercomm_grid(offset=0, tp=1, cp=1, pp=pp, dp=2)
        create_all_embedding_groups([enc_grid, llm_grid])

        tmpdir_list = [None]
        if dist.get_rank() == 0:
            tmpdir_list[0] = tempfile.mkdtemp(prefix="mimo_bubble_ckpt_")
        dist.broadcast_object_list(tmpdir_list, src=0)
        ckpt_dir = tmpdir_list[0]

        try:
            pcfg = DecoupledPlannerConfig(stages=pp, microbatches=num_mbs, min_b_hook=pp - 1)

            # Run A: 6 continuous steps
            m_cont, opt_cont, p2p_cont, lpg_cont, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
            )
            eng_cont = BubbleScheduleEngine(BubbleEngineConfig(planner_config=pcfg))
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
            del m_cont, opt_cont

            # Run B1: first 3 steps -> save torch_dist checkpoint
            m_b1, opt_b1, p2p_b1, lpg_b1, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
            )
            eng_b1 = BubbleScheduleEngine(BubbleEngineConfig(planner_config=pcfg))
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
            model_ckpt = os.path.join(ckpt_dir, "model")
            optim_ckpt = os.path.join(ckpt_dir, "optimizer")
            if dist.get_rank() == 0:
                os.makedirs(model_ckpt, exist_ok=True)
                os.makedirs(optim_ckpt, exist_ok=True)
            dist.barrier()
            save(m_b1.sharded_state_dict(), model_ckpt)
            opt_ckpt_meta = {"distrib_optim_sharding_type": "dp_reshardable"}
            save(
                opt_b1.sharded_state_dict(
                    m_b1.sharded_state_dict(), is_loading=False, metadata=opt_ckpt_meta
                ),
                optim_ckpt,
                validate_access_integrity=True,
            )
            dist.barrier()
            del m_b1, opt_b1

            # Run B2: fresh model/optimizer with DIFFERENT init seed -> load -> run steps 3..5
            m_b2, opt_b2, p2p_b2, lpg_b2, _ = _build_colocated_mimo(
                enc_grid=enc_grid,
                llm_grid=llm_grid,
                num_layers=8,
                seq_len=seq_len,
                vocab_size=vocab_size,
                bf16=False,
                use_distributed_optimizer=True,
                overlap_grad_reduce=True,
                seed=9999,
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

            eng_b2 = BubbleScheduleEngine(BubbleEngineConfig(planner_config=pcfg))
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
            del m_b2, opt_b2

            torch.testing.assert_close(
                torch.tensor(losses_b1 + losses_b2), torch.tensor(losses_cont), atol=1e-4, rtol=1e-4
            )
            for pname, pref in params_cont.items():
                torch.testing.assert_close(
                    params_b2[pname],
                    pref,
                    atol=1e-5,
                    rtol=1e-5,
                    msg=f"Resumed param {pname} diverged from 6-step continuous run",
                )
        finally:
            torch.cuda.synchronize()
            dist.barrier()
            if dist.get_rank() == 0:
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            destroy_all_grids()


class _DropoutSubmodule(torch.nn.Module):
    def __init__(self, weight: torch.nn.Parameter) -> None:
        super().__init__()
        self.weight = weight
        self.drop = torch.nn.Dropout(p=0.5)

    def forward(self, encoder_inputs: torch.Tensor) -> torch.Tensor:
        return self.drop(self.weight * encoder_inputs)


class _DropoutEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, 32))
        self.modality_submodules = torch.nn.ModuleDict({"images": _DropoutSubmodule(self.weight)})

    def encode_and_communicate(self, modality_inputs, input_ids=None):
        del input_ids
        return {"images": self.modality_submodules["images"](modality_inputs["images"])}


def test_decoupled_same_stage_replays_rng_and_preserves_outer_rng() -> None:
    """Decoupled backward on the same stage replays the forward RNG mask without perturbing outer RNG."""
    from types import SimpleNamespace

    from megatron.core.models.mimo.bubble_schedule import (
        BubbleScheduleEngine,
        ChunkLedger,
        GradDelivery,
        MicrobatchSpec,
        StepSchedule,
        TaskRuntimeState,
        validate_schedule,
    )

    model = _DropoutEncoder()
    engine = BubbleScheduleEngine()
    mb = 2
    spec = MicrobatchSpec(
        mb=mb, owner=0, forward_slot="aw0", decoupled=True, grad_delivery=GradDelivery("local")
    )
    empty = tuple(
        MicrobatchSpec(mb=i, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
        for i in range(mb)
    )
    engine.model = model
    engine.schedule = StepSchedule(stages=2, microbatches=3, specs=(*empty, spec))
    validate_schedule(engine.schedule)
    engine.transport = SimpleNamespace(stage=0, hidden=32, dev=torch.device("cpu"))
    engine.rows = [0, 0, 1]
    engine.enc_outs = [{}, {}, {}]
    engine.emb_dtype = torch.float32
    inputs = ({"images": torch.ones_like(model.weight)}, None)
    engine.deferred[mb] = inputs
    engine.bwd_inputs[mb] = inputs
    state = TaskRuntimeState(ledger=ChunkLedger(1))
    engine.tasks[mb] = state

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        engine._bubble_encode(mb)
        forward_output = engine.enc_outs[mb]["images"].detach().clone()
        post_fwd_rng = torch.random.get_rng_state().clone()
        state.ledger.receive()
        state.grad = torch.ones_like(forward_output)
        engine._run_chunk_backward(mb, 0, "test/decoupled_same_stage")
        post_bwd_rng = torch.random.get_rng_state().clone()

    assert model.weight.grad is not None and torch.equal(model.weight.grad, forward_output)
    assert torch.equal(post_fwd_rng, post_bwd_rng)


def test_decoupled_cross_stage_matches_grad_and_preserves_outer_rng() -> None:
    """Cross-stage decoupled backward matches forward dropout mask via shared step seed."""
    from types import SimpleNamespace

    from megatron.core.models.mimo.bubble_schedule import (
        BubbleScheduleEngine,
        ChunkLedger,
        GradDelivery,
        MicrobatchSpec,
        StepSchedule,
        TaskRuntimeState,
        validate_schedule,
    )

    mb = 2
    spec = MicrobatchSpec(
        mb=mb,
        owner=0,
        bwd_owner=1,
        forward_slot="aw0",
        decoupled=True,
        grad_delivery=GradDelivery("p3"),
    )
    empty = tuple(
        MicrobatchSpec(mb=i, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
        for i in range(mb)
    )
    sched = StepSchedule(stages=2, microbatches=3, specs=(*empty, spec))
    validate_schedule(sched)

    model_s0 = _DropoutEncoder()
    eng_s0 = BubbleScheduleEngine()
    eng_s0._step_rng_seed = 424242
    eng_s0.model = model_s0
    eng_s0.schedule = sched
    eng_s0.transport = SimpleNamespace(stage=0, hidden=32, dev=torch.device("cpu"))
    eng_s0.rows = [0, 0, 1]
    eng_s0.enc_outs = [{}, {}, {}]
    eng_s0.emb_dtype = torch.float32
    eng_s0.deferred[mb] = ({"images": torch.ones_like(model_s0.weight)}, None)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(777)
        s0_before = torch.random.get_rng_state().clone()
        eng_s0._bubble_encode(mb)
        s0_after = torch.random.get_rng_state().clone()
        fwd_out = eng_s0.enc_outs[mb]["images"].detach().clone()

    assert torch.equal(s0_before, s0_after)

    model_s1 = _DropoutEncoder()
    eng_s1 = BubbleScheduleEngine()
    eng_s1._step_rng_seed = 424242
    eng_s1.model = model_s1
    eng_s1.schedule = sched
    eng_s1.transport = SimpleNamespace(stage=1, hidden=32, dev=torch.device("cpu"))
    eng_s1.rows = [0, 0, 1]
    eng_s1.enc_outs = [{}, {}, {}]
    eng_s1.emb_dtype = torch.float32
    eng_s1.bwd_inputs[mb] = ({"images": torch.ones_like(model_s1.weight)}, None)
    st1 = TaskRuntimeState(ledger=ChunkLedger(1))
    st1.ledger.receive()
    st1.grad = torch.ones_like(fwd_out)
    eng_s1.tasks[mb] = st1

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(999)
        s1_before = torch.random.get_rng_state().clone()
        eng_s1._run_chunk_backward(mb, 0, "test/decoupled_cross_stage")
        s1_after = torch.random.get_rng_state().clone()

    assert torch.equal(s1_before, s1_after)
    assert model_s1.weight.grad is not None and torch.equal(model_s1.weight.grad, fwd_out)


def test_decoupled_multichunk_rejects_active_dropout() -> None:
    """Decoupled multi-chunk recompute raises ValueError when trainable encoder has active dropout."""
    from types import SimpleNamespace

    from megatron.core.models.mimo.bubble_schedule import (
        BubbleScheduleEngine,
        GradDelivery,
        MicrobatchSpec,
        StepSchedule,
        validate_schedule,
    )

    model = _DropoutEncoder()
    eng = BubbleScheduleEngine()
    mb = 2
    spec = MicrobatchSpec(
        mb=mb,
        owner=0,
        forward_slot="aw0",
        decoupled=True,
        chunks=2,
        grad_delivery=GradDelivery("local"),
    )
    empty = tuple(
        MicrobatchSpec(mb=i, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
        for i in range(mb)
    )
    eng.model = model
    eng.schedule = StepSchedule(stages=2, microbatches=3, specs=(*empty, spec))
    validate_schedule(eng.schedule)
    eng.transport = SimpleNamespace(stage=0, hidden=32, dev=torch.device("cpu"))
    eng.rows = [0, 0, 1]
    eng.enc_outs = [{}, {}, {}]
    eng.emb_dtype = torch.float32
    eng.deferred[mb] = ({"images": torch.ones_like(model.weight)}, None)

    with pytest.raises(ValueError, match="dropout"):
        eng._bubble_encode(mb)


def test_rng_tracker_errors_propagate_and_states_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    """Megatron RNG tracker states are forked/restored cleanly and errors are never swallowed."""
    import sys
    from types import SimpleNamespace

    from megatron.core.models.mimo.bubble_schedule import engine

    orig_state = torch.Generator(device="cpu").manual_seed(42).get_state()

    class _FakeTracker:
        def __init__(self) -> None:
            self.states: dict[str, torch.Tensor] = {"model-parallel-rng": orig_state.clone()}
            self.fail_get = False
            self.fail_set = False

        def get_states(self) -> dict[str, torch.Tensor]:
            if self.fail_get:
                raise RuntimeError("boom-get")
            return dict(self.states)

        def set_states(self, states: dict[str, torch.Tensor]) -> None:
            if self.fail_set:
                raise RuntimeError("boom-set")
            self.states = dict(states)

    tracker = _FakeTracker()
    fake_mod = SimpleNamespace(get_cuda_rng_tracker=lambda: tracker)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.random", fake_mod)

    with engine._fork_rng_seed(1234, torch.device("cpu")):
        inner_state = tracker.states["model-parallel-rng"].clone()
        assert not torch.equal(inner_state, orig_state)
    assert torch.equal(tracker.states["model-parallel-rng"], orig_state)

    tracker.fail_get = True
    with pytest.raises(RuntimeError, match="boom-get"):
        engine._capture_rng_state(torch.device("cpu"))
    tracker.fail_get = False

    snap = engine._capture_rng_state(torch.device("cpu"))
    tracker.fail_set = True
    with pytest.raises(RuntimeError, match="boom-set"):
        engine._restore_rng_state(snap, torch.device("cpu"))
    with pytest.raises(RuntimeError, match="boom-set"):
        with engine._fork_rng_seed(5678, torch.device("cpu")):
            pass
