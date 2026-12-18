# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Colocated MIMO ViT-in-PP-Bubble + Offload v2 benchmark and parity runner.

Benchmarks five execution modes on the exact same standard ``GPTModel`` language
pipeline + variable-resolution patch-packed ViT encoder:

  - ``plain``: Non-colocated VLM baseline where the vision encoder lives only on
    PP stage 0 (DDP over ``llm_dp``) and runs inline inside 1F1B ``forward_step``.
  - ``native``: Stock 3-phase colocated schedule (Phase 1 per-MB ViT -> Phase 2
    LLM 1F1B -> Phase 3 ViT backward).
  - ``winplan``: WindowShardPlan-only balanced Phase 1 & Phase 3 sharding (NoBubble).
  - ``bubble``: Full ViT-in-PP-Bubble (:class:`BubbleScheduleEngine`) hiding Phase-2
    encoder forwards/backwards inside PP warmup/cooldown bubbles + WinPlan tail.
  - ``bubble_offload``: ``bubble`` + :class:`BubbleEncoderOffload` (Offload v2: keyed
    async activation offload + mid-pipeline DDP parameter/gradient buffer shrink/regrow).

Supports both zero-download synthetic skewed multimodal data (default) and optional
real image manifests (``--manifest /path/to/manifest.jsonl``), as well as both
in-process and true cross-process cold ``torch_dist`` checkpoint save/load resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from functools import partial
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn

from examples.mimo.data.variable_vlm_mock import (
    DEFAULT_PATCH_SIZE,
    IMG_TOKEN_ID,
    VariableVLMMockConfig,
    build_manifest_step_batches,
    build_skewed_step_batches,
    load_manifest_samples,
)
from megatron.core.dist_checkpointing import load as dist_load
from megatron.core.dist_checkpointing import save as dist_save
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.mimo import MimoModel, MimoModelConfig
from megatron.core.models.mimo._finalize import finalize_mimo_grads
from megatron.core.models.mimo.bubble_schedule import (
    BubbleEncoderOffload,
    BubbleEngineConfig,
    BubbleScheduleEngine,
    DecoupledPlannerConfig,
    EncoderOffloadConfig,
)
from megatron.core.models.mimo.colocated_schedule import colocated_forward_backward_with_pp
from megatron.core.models.mimo.config.role import MIMO_LANGUAGE_MODULE_KEY
from megatron.core.models.mimo.optimizer import get_mimo_optimizer
from megatron.core.models.mimo.submodules.vision import VisionModalitySubmodules
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_pipelining_without_interleaving,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import ModelType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig


class PatchPackedViTBlock(nn.Module):
    """Transformer encoder block operating over variable-length packed visual patches."""

    def __init__(self, hidden_size: int, num_heads: int, ffn_hidden_size: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm1 = nn.LayerNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, per_image_patches: list[int]) -> torch.Tensor:
        """Run forward pass over packed visual patch sequences."""
        h = self.norm1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)
        out_chunks: list[torch.Tensor] = []
        off = 0
        for p_cnt in per_image_patches:
            qi = q[off : off + p_cnt].view(1, p_cnt, self.num_heads, self.head_dim).transpose(1, 2)
            ki = k[off : off + p_cnt].view(1, p_cnt, self.num_heads, self.head_dim).transpose(1, 2)
            vi = v[off : off + p_cnt].view(1, p_cnt, self.num_heads, self.head_dim).transpose(1, 2)
            attn_i = torch.nn.functional.scaled_dot_product_attention(qi, ki, vi)
            out_chunks.append(attn_i.transpose(1, 2).reshape(p_cnt, -1))
            off += p_cnt
        x = x + self.proj(torch.cat(out_chunks, dim=0))
        x = x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm2(x))))
        return x


class BenchmarkPatchPackedViT(MegatronModule):
    """Realistic multi-layer variable-resolution patch-packed ViT encoder with 2x2 merger."""

    def __init__(
        self,
        config: TransformerConfig,
        *,
        out_hidden: int,
        vit_hidden: int = 1152,
        vit_layers: int = 12,
        vit_heads: int = 16,
        vit_ffn_hidden: int = 4304,
        patch_dim: int = 3 * DEFAULT_PATCH_SIZE * DEFAULT_PATCH_SIZE,
        tp_group: Optional[dist.ProcessGroup] = None,
    ) -> None:
        super().__init__(config=config)
        self.tp_group = tp_group
        self.out_hidden = out_hidden
        self.patch_proj = nn.Linear(patch_dim, vit_hidden, bias=False)
        self.blocks = nn.ModuleList(
            [PatchPackedViTBlock(vit_hidden, vit_heads, vit_ffn_hidden) for _ in range(vit_layers)]
        )
        self.final_norm = nn.LayerNorm(vit_hidden)
        self.merger_fc1 = nn.Linear(vit_hidden * 4, vit_hidden * 2, bias=False)
        self.merger_fc2 = nn.Linear(vit_hidden * 2, out_hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """Run patch-packed ViT forward and 2x2 spatial merger."""
        if grid_thw.numel() == 0 or hidden_states.shape[0] == 0:
            anchor = sum(p.sum() for p in self.parameters()) * 0.0
            out_dtype = self.patch_proj.weight.dtype
            return torch.zeros(
                (0, self.out_hidden), device=hidden_states.device, dtype=out_dtype
            ) + anchor.to(out_dtype)
        per_img = [int(p) for p in grid_thw.prod(dim=-1).tolist()]
        x = self.patch_proj(hidden_states.to(self.patch_proj.weight.dtype))
        for blk in self.blocks:
            x = blk(x, per_img)
        x = self.final_norm(x)
        merged_chunks: list[torch.Tensor] = []
        off = 0
        for p_cnt in per_img:
            xi = x[off : off + p_cnt]
            off += p_cnt
            merged_chunks.append(
                self.merger_fc2(
                    torch.nn.functional.gelu(self.merger_fc1(xi.reshape(p_cnt // 4, -1)))
                )
            )
        return torch.cat(merged_chunks, dim=0)


class PlainVLMStage(MegatronModule):
    """Non-colocated VLM pipeline stage with inline ViT on PP stage 0 only."""

    def __init__(
        self,
        config: TransformerConfig,
        language_model: GPTModel,
        vision_encoder: Optional[BenchmarkPatchPackedViT],
        *,
        pre_process: bool,
        post_process: bool,
        img_token_id: int = IMG_TOKEN_ID,
    ) -> None:
        super().__init__(config=config)
        self.language_model = language_model
        self.vision_encoder = vision_encoder
        self.pre_process = pre_process
        self.post_process = post_process
        self.img_token_id = img_token_id
        self.share_embeddings_and_output_weights = False
        self.position_embedding_type = "rope"
        self.model_type = ModelType.encoder_or_decoder

    def set_input_tensor(self, input_tensor: Any) -> None:
        """Forward pipeline activation tensor to the underlying GPTModel."""
        self.language_model.set_input_tensor(input_tensor)

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run inline stage-0 vision encoding + GPTModel forward."""
        if not self.pre_process:
            return self.language_model(
                input_ids=None, position_ids=None, attention_mask=attention_mask, labels=labels
            )

        assert input_ids is not None and position_ids is not None
        assert self.vision_encoder is not None
        assert pixel_values is not None and grid_thw is not None

        text_mask = input_ids != self.img_token_id
        text_ids = input_ids[text_mask].unsqueeze(0)
        text_pos = position_ids[text_mask].unsqueeze(0)
        text_emb = self.language_model.embedding(input_ids=text_ids, position_ids=text_pos).squeeze(
            1
        )

        vis_emb = self.vision_encoder(hidden_states=pixel_values, grid_thw=grid_thw)
        bsz, seqlen = input_ids.shape
        combined = torch.zeros(
            (bsz, seqlen, text_emb.size(-1)), device=text_emb.device, dtype=text_emb.dtype
        )
        combined.masked_scatter_(text_mask.unsqueeze(-1).expand_as(combined), text_emb.flatten())
        if vis_emb.numel() > 0:
            combined.masked_scatter_(
                (~text_mask).unsqueeze(-1).expand_as(combined), vis_emb.to(combined.dtype).flatten()
            )
        else:
            combined = combined + vis_emb.sum().to(combined.dtype) * 0.0
        decoder_input = combined.transpose(0, 1).contiguous()
        return self.language_model(
            input_ids=None,
            position_ids=None,
            attention_mask=attention_mask,
            decoder_input=decoder_input,
            labels=labels,
        )


def _init_grids(world_size: int, tp: int, cp: int, pp: int, dp: int):
    assert tp * cp * pp * dp == world_size

    def _make_grid(g_tp: int, g_cp: int, g_pp: int, g_dp: int) -> HyperCommGrid:
        grid = HyperCommGrid(
            shape=[g_tp, g_cp, 1, g_pp, g_dp],
            dim_names=["tp", "cp", "gtp_remat", "pp", "dp"],
            rank_offset=0,
            backend="nccl",
        )
        grid.register_view(
            "expert",
            shape=[g_tp, g_cp, 1, g_pp, g_dp],
            dim_names=["expt_tp", "ep", "expt_gtp_remat", "pp", "expt_dp"],
            shared_dims=["pp"],
        )
        for dims in (
            ["tp"],
            ["cp"],
            ["gtp_remat"],
            ["tp", "cp"],
            ["pp"],
            ["dp"],
            ["dp", "cp"],
            ["tp", "pp"],
            ["tp", "cp", "dp", "pp"],
        ):
            grid.create_pg(dims)
        for dims in (["ep"], ["expt_gtp_remat"], ["expt_dp"], ["expt_tp", "ep", "pp"]):
            grid.create_pg(dims, view="expert")
        return grid

    enc_grid = _make_grid(1, 1, 1, world_size)
    llm_grid = _make_grid(tp, cp, pp, dp)

    emb_cache: dict[tuple[int, ...], tuple[dist.ProcessGroup, dist.ProcessGroup]] = {}
    for grid in (enc_grid, llm_grid):
        for pp_ranks in grid.get_rank_enum("pp"):
            pp_ranks = sorted(pp_ranks)
            key = tuple(pp_ranks)
            if key not in emb_cache:
                pos_ranks = [pp_ranks[0]]
                emb_ranks = [pp_ranks[0]]
                if pp_ranks[-1] != pp_ranks[0]:
                    emb_ranks.append(pp_ranks[-1])
                emb_cache[key] = (dist.new_group(ranks=pos_ranks), dist.new_group(ranks=emb_ranks))

    def _to_pg_collection(grid: HyperCommGrid, is_lm: bool) -> ProcessGroupCollection:
        pgc = ProcessGroupCollection()
        pgc.tp = grid.get_pg("tp")
        pgc.cp = grid.get_pg("cp")
        pgc.tp_cp = grid.get_pg(["tp", "cp"])
        pgc.pp = grid.get_pg("pp")
        pgc.ep = grid.get_pg("ep", view="expert")
        pgc.dp = grid.get_pg("dp")
        pgc.dp_cp = grid.get_pg(["dp", "cp"])
        pgc.expt_dp = grid.get_pg("expt_dp", view="expert")
        pgc.expt_tp = pgc.tp
        pgc.gtp_remat = grid.get_pg("gtp_remat")
        pgc.expt_gtp_remat = grid.get_pg("expt_gtp_remat", view="expert")
        pgc.mp = grid.get_pg(["tp", "pp"])
        pgc.tp_ep_pp = grid.get_pg(["expt_tp", "ep", "pp"], view="expert")
        pgc.intra_dist_opt = grid.get_pg(["tp", "cp", "dp", "pp"])

        pp_ranks = sorted(dist.get_process_group_ranks(pgc.pp))
        pos_pg, emb_pg = emb_cache[tuple(pp_ranks)]
        pp_rank = dist.get_rank(pgc.pp)
        pp_size = dist.get_world_size(pgc.pp)
        pgc.pos_embd = pos_pg if pp_rank == 0 else None
        pgc.embd = emb_pg if (is_lm and pp_rank in (0, pp_size - 1)) else None
        return pgc

    return enc_grid, llm_grid, _to_pg_collection(llm_grid, True), _to_pg_collection(enc_grid, False)


def _make_llm_and_enc_configs(
    args: argparse.Namespace,
) -> tuple[TransformerConfig, TransformerConfig]:
    bf16 = not args.fp32
    params_dtype = torch.bfloat16 if bf16 else torch.float32
    llm_cfg = TransformerConfig(
        num_layers=args.llm_layers,
        hidden_size=args.llm_hidden,
        ffn_hidden_size=args.llm_ffn_hidden,
        num_attention_heads=args.llm_heads,
        use_cpu_initialization=True,
        pipeline_dtype=params_dtype,
        params_dtype=params_dtype,
        bf16=bf16,
        tensor_model_parallel_size=args.tp,
        context_parallel_size=args.cp,
        pipeline_model_parallel_size=args.pp,
        calculate_per_token_loss=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
        variable_seq_lengths=False,
        recompute_granularity="full" if args.recompute_llm else None,
        recompute_method="uniform" if args.recompute_llm else None,
        recompute_num_layers=1 if args.recompute_llm else None,
    )
    enc_cfg = TransformerConfig(
        num_layers=args.vit_layers,
        hidden_size=args.llm_hidden,
        num_attention_heads=args.vit_heads,
        use_cpu_initialization=True,
        params_dtype=params_dtype,
        bf16=bf16,
        calculate_per_token_loss=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
    )
    return llm_cfg, enc_cfg


class _SeededGPTModel(GPTModel):
    """GPTModel subclass initialized under an explicit deterministic RNG seed."""

    def __init__(self, *, init_seed: int, **kwargs: Any) -> None:
        torch.manual_seed(init_seed)
        torch.cuda.manual_seed(init_seed)
        super().__init__(**kwargs)


class _SeededViT(BenchmarkPatchPackedViT):
    """BenchmarkPatchPackedViT subclass initialized under an explicit deterministic RNG seed."""

    def __init__(self, *, init_seed: int, **kwargs: Any) -> None:
        torch.manual_seed(init_seed)
        torch.cuda.manual_seed(init_seed)
        super().__init__(**kwargs)


def _build_benchmark_model(
    args: argparse.Namespace,
    enc_grid: HyperCommGrid,
    llm_grid: HyperCommGrid,
    language_pg: ProcessGroupCollection,
    vision_pg: ProcessGroupCollection,
    seed: int = 1234,
):
    pp_rank = language_pg.pp.rank()
    pp_size = language_pg.pp.size()
    bf16 = not args.fp32
    llm_cfg, enc_cfg = _make_llm_and_enc_configs(args)

    language_model_spec = ModuleSpec(
        module=_SeededGPTModel,
        params={
            "init_seed": seed + pp_rank,
            "config": llm_cfg,
            "transformer_layer_spec": get_gpt_layer_with_transformer_engine_spec(),
            "vocab_size": args.vocab_size,
            "max_sequence_length": args.seq_length,
            "pre_process": pp_rank == 0,
            "post_process": pp_rank == pp_size - 1,
            "position_embedding_type": "rope",
            "share_embeddings_and_output_weights": False,
            "pg_collection": language_pg,
        },
    )
    vision_spec = ModuleSpec(
        module=VisionModalitySubmodules,
        params={"pg_collection": vision_pg},
        submodules={
            "encoders": {
                "vit": ModuleSpec(
                    module=_SeededViT,
                    params={
                        "init_seed": seed + 101,
                        "config": enc_cfg,
                        "out_hidden": args.llm_hidden,
                        "vit_hidden": args.vit_hidden,
                        "vit_layers": args.vit_layers,
                        "vit_heads": args.vit_heads,
                        "vit_ffn_hidden": args.vit_ffn_hidden,
                        "patch_dim": 3 * DEFAULT_PATCH_SIZE * DEFAULT_PATCH_SIZE,
                        "tp_group": vision_pg.tp,
                    },
                )
            },
            "input_projections": [],
        },
    )
    mimo_cfg = MimoModelConfig(
        language_model_spec=language_model_spec,
        modality_submodules_spec={"images": vision_spec},
        special_token_ids={"images": IMG_TOKEN_ID},
        module_to_grid_map={"images": enc_grid, MIMO_LANGUAGE_MODULE_KEY: llm_grid},
    )

    mimo_model = MimoModel(
        mimo_cfg, cp_group=language_pg.cp, tp_group=language_pg.tp, tp_cp_group=language_pg.tp_cp
    )
    mimo_model.to(torch.device("cuda"))
    if bf16:
        mimo_model.to(torch.bfloat16)

    for p in mimo_model.modality_submodules["images"].parameters():
        dist.broadcast(p.data, src=0)
    lm_dp_ranks = dist.get_process_group_ranks(language_pg.dp_cp)
    for p in mimo_model.language_model.parameters():
        dist.broadcast(p.data, src=lm_dp_ranks[0], group=language_pg.dp_cp)

    ddp_cfg = DistributedDataParallelConfig(
        overlap_grad_reduce=args.overlap_grad_reduce,
        bucket_size=40_000_000,
        use_distributed_optimizer=args.use_distributed_optimizer,
        grad_reduce_in_fp32=True,
    )
    mimo_model.language_model = DistributedDataParallel(
        config=mimo_model.language_model.config,
        ddp_config=ddp_cfg,
        module=mimo_model.language_model,
        pg_collection=language_pg,
    )
    mimo_model.modality_submodules["images"] = DistributedDataParallel(
        config=enc_cfg,
        ddp_config=ddp_cfg,
        module=mimo_model.modality_submodules["images"],
        pg_collection=vision_pg,
    )
    mimo_model.config.no_sync_func = mimo_model.no_sync

    def _finalize_grads(
        model_list, num_tokens=None, pg_collection=None, force_all_reduce=False, **_kw
    ):
        return finalize_mimo_grads(
            model_list[0],
            num_tokens,
            language_pg=language_pg,
            vision_pg=vision_pg,
            force_all_reduce=force_all_reduce,
        )

    mimo_model.config.finalize_model_grads_func = _finalize_grads

    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=1e-4,
        weight_decay=0.0,
        bf16=bf16,
        use_distributed_optimizer=args.use_distributed_optimizer,
        clip_grad=1.0,
    )
    optimizer = get_mimo_optimizer(mimo_model, opt_cfg)
    p2p_comm = P2PCommunicator(pp_group=language_pg.pp, config=mimo_model.language_model.config)
    return mimo_model, optimizer, p2p_comm


def _build_plain_model(
    args: argparse.Namespace, language_pg: ProcessGroupCollection, seed: int = 1234
):
    """Build non-colocated Plain VLM (ViT on PP stage 0 only, bit-identical init to colocated)."""
    pp_rank = language_pg.pp.rank()
    pp_size = language_pg.pp.size()
    bf16 = not args.fp32
    dtype = torch.bfloat16 if bf16 else torch.float32
    llm_cfg, enc_cfg = _make_llm_and_enc_configs(args)

    language_model = _SeededGPTModel(
        init_seed=seed + pp_rank,
        config=llm_cfg,
        transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
        vocab_size=args.vocab_size,
        max_sequence_length=args.seq_length,
        pre_process=pp_rank == 0,
        post_process=pp_rank == pp_size - 1,
        position_embedding_type="rope",
        share_embeddings_and_output_weights=False,
        pg_collection=language_pg,
    ).to(device="cuda", dtype=dtype)

    vision_encoder: Optional[BenchmarkPatchPackedViT] = None
    if pp_rank == 0:
        vision_encoder = _SeededViT(
            init_seed=seed + 101,
            config=enc_cfg,
            out_hidden=args.llm_hidden,
            vit_hidden=args.vit_hidden,
            vit_layers=args.vit_layers,
            vit_heads=args.vit_heads,
            vit_ffn_hidden=args.vit_ffn_hidden,
            patch_dim=3 * DEFAULT_PATCH_SIZE * DEFAULT_PATCH_SIZE,
            tp_group=language_pg.tp,
        ).to(device="cuda", dtype=dtype)

    lm_dp_ranks = dist.get_process_group_ranks(language_pg.dp_cp)
    for p in language_model.parameters():
        dist.broadcast(p.data, src=lm_dp_ranks[0], group=language_pg.dp_cp)
    if vision_encoder is not None:
        for p in vision_encoder.parameters():
            dist.broadcast(p.data, src=lm_dp_ranks[0], group=language_pg.dp_cp)

    plain_stage = PlainVLMStage(
        config=llm_cfg,
        language_model=language_model,
        vision_encoder=vision_encoder,
        pre_process=pp_rank == 0,
        post_process=pp_rank == pp_size - 1,
        img_token_id=IMG_TOKEN_ID,
    )
    ddp_cfg = DistributedDataParallelConfig(
        overlap_grad_reduce=args.overlap_grad_reduce,
        bucket_size=40_000_000,
        use_distributed_optimizer=args.use_distributed_optimizer,
        grad_reduce_in_fp32=True,
    )
    ddp_model = DistributedDataParallel(
        config=llm_cfg, ddp_config=ddp_cfg, module=plain_stage, pg_collection=language_pg
    )
    ddp_model.model_type = ModelType.encoder_or_decoder
    ddp_model.config.no_sync_func = ddp_model.no_sync
    ddp_model.config.finalize_model_grads_func = finalize_model_grads

    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=1e-4,
        weight_decay=0.0,
        bf16=bf16,
        use_distributed_optimizer=args.use_distributed_optimizer,
        clip_grad=1.0,
    )
    optimizer = get_megatron_optimizer(
        opt_cfg, [ddp_model], use_gloo_process_groups=False, pg_collection=language_pg
    )
    p2p_comm = P2PCommunicator(pp_group=language_pg.pp, config=llm_cfg)
    return ddp_model, optimizer, p2p_comm


def _plain_loss_func(loss_mask: torch.Tensor, output_tensor: Optional[torch.Tensor]):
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


def _plain_forward_step(data_iterator, model):
    batch = next(data_iterator)
    vis = batch["modality_inputs"]["images"]["vit"]
    output_tensor = model(
        input_ids=batch["input_ids"],
        position_ids=batch["position_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        pixel_values=vis["hidden_states"],
        grid_thw=vis["grid_thw"],
    )
    return output_tensor, partial(_plain_loss_func, batch["loss_mask"])


def _make_engine(args: argparse.Namespace, mode: str, pp: int, num_mbs: int):
    if mode in ("plain", "native"):
        return None
    if mode == "winplan":
        pcfg = DecoupledPlannerConfig(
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
        return BubbleScheduleEngine(BubbleEngineConfig(planner_config=pcfg))
    if mode in ("bubble", "bubble_offload"):
        base_cfg = DecoupledPlannerConfig(stages=pp, microbatches=num_mbs)
        scale = float(args.planner_cap_scale)
        pre_caps = tuple(x * scale for x in base_cfg.resolved_pre_caps())
        aw0_caps = tuple(x * scale for x in base_cfg.resolved_aw0_caps())
        bwd_caps = tuple(x * scale for x in base_cfg.resolved_bwd_caps())
        pcfg = DecoupledPlannerConfig(
            stages=pp,
            microbatches=num_mbs,
            phase1_winplan=True,
            phase3_winplan=True,
            hybrid_coupled_p2=True,
            min_b_hook=pp - 1,
            pre_cap_ms=pre_caps,
            aw0_cap_ms=aw0_caps,
            bwd_cap_ms=bwd_caps,
            late_bwd_cap_ms=base_cfg.resolved_late_bwd_cap(bwd_caps),
            enable_s0_d0=args.enable_cd_bwd,
            enable_remote_bd=args.enable_cd_bwd,
            cd_hook_cap_ms_s0=160.0 * scale,
            cd_hook_cap_ms_remote=150.0 * scale,
        )
        offloader = (
            BubbleEncoderOffload(
                EncoderOffloadConfig(
                    offload_activations=True,
                    offload_phase2_activations=True,
                    offload_params=True,
                    min_activation_mb=0.25,
                    prefetch_depth=2,
                    initial_prefetch_depth=2,
                    restore_lead=2,
                    record_memory_stats=True,
                )
            )
            if mode == "bubble_offload"
            else None
        )
        return BubbleScheduleEngine(
            BubbleEngineConfig(planner_config=pcfg, record_timing=True), offloader=offloader
        )
    raise ValueError(f"Unknown mode: {mode}")


def _flatten_state_tensors(obj: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    if isinstance(obj, torch.Tensor):
        out[prefix] = obj.detach().cpu()
    elif isinstance(obj, dict):
        for k, v in sorted(obj.items(), key=lambda kv: str(kv[0])):
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_state_tensors(v, sub))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            sub = f"{prefix}[{i}]"
            out.update(_flatten_state_tensors(v, sub))
    return out


def _save_torch_dist_ckpt(model, optimizer, ckpt_root: str, mode: str, rank: int) -> None:
    opt_meta = {"distrib_optim_sharding_type": "dp_reshardable"}
    m_dir = os.path.join(ckpt_root, mode, "model")
    o_dir = os.path.join(ckpt_root, mode, "optimizer")
    if rank == 0:
        os.makedirs(m_dir, exist_ok=True)
        os.makedirs(o_dir, exist_ok=True)
    dist.barrier()
    dist_save(model.sharded_state_dict(), m_dir)
    dist_save(
        optimizer.sharded_state_dict(
            model.sharded_state_dict(), is_loading=False, metadata=opt_meta
        ),
        o_dir,
        validate_access_integrity=True,
    )
    dist.barrier()


def _load_torch_dist_ckpt(model, optimizer, ckpt_root: str, mode: str) -> None:
    opt_meta = {"distrib_optim_sharding_type": "dp_reshardable"}
    m_dir = os.path.join(ckpt_root, mode, "model")
    o_dir = os.path.join(ckpt_root, mode, "optimizer")
    loaded_m, missing, unexpected = dist_load(
        model.sharded_state_dict(), m_dir, strict=StrictHandling.RETURN_ALL
    )
    assert not [k for k in missing if "_extra_state" not in k], missing
    assert not [k for k in unexpected if "_extra_state" not in k], unexpected
    model.load_state_dict(loaded_m)
    loaded_o = dist_load(
        optimizer.sharded_state_dict(
            model.sharded_state_dict(), is_loading=True, metadata=opt_meta
        ),
        o_dir,
        validate_access_integrity=False,
    )
    optimizer.load_state_dict(loaded_o)
    dist.barrier()


def _extract_optimizer_tensors(opt: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    """Extract all real optimizer state tensors (exp_avg, exp_avg_sq, master weights)."""
    out: dict[str, torch.Tensor] = {}
    if hasattr(opt, "module_infos"):
        for name, info in sorted(opt.module_infos.items()):
            if info.is_active and info.optimizer is not None:
                sub = f"{prefix}.{name}" if prefix else str(name)
                out.update(_extract_optimizer_tensors(info.optimizer, sub))
        return out
    if hasattr(opt, "chained_optimizers"):
        for idx, sub_opt in enumerate(opt.chained_optimizers):
            sub = f"{prefix}.chain{idx}" if prefix else f"chain{idx}"
            out.update(_extract_optimizer_tensors(sub_opt, sub))
        return out
    inner = getattr(opt, "optimizer", None)
    if inner is not None and hasattr(inner, "state_dict"):
        sub = f"{prefix}.inner" if prefix else "inner"
        out.update(_flatten_state_tensors(inner.state_dict(), sub))
    for attr in ("shard_fp32_from_float16_groups", "fp32_from_float16_groups"):
        groups = getattr(opt, attr, None)
        if groups:
            sub = f"{prefix}.{attr}" if prefix else attr
            out.update(_flatten_state_tensors(groups, sub))
    if not out and hasattr(opt, "state_dict"):
        out.update(_flatten_state_tensors(opt.state_dict(), prefix or "state"))
    return out


def _dump_rank_state(model, optimizer, dump_root: str, mode: str, rank: int) -> None:
    out_dir = os.path.join(dump_root, mode)
    os.makedirs(out_dir, exist_ok=True)
    params = {k: p.detach().cpu() for k, p in model.named_parameters()}
    optim_tensors = _extract_optimizer_tensors(optimizer)
    torch.save({"params": params, "optim": optim_tensors}, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.barrier()


def _collect_topology_info(
    enc_grid: HyperCommGrid, llm_grid: HyperCommGrid, language_pg: ProcessGroupCollection
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    entry = {
        "rank": rank,
        "hostname": socket.gethostname(),
        "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
        "pp_rank": int(language_pg.pp.rank()),
        "llm_dp_rank": int(llm_grid.get_pg("dp").rank()),
        "enc_dp_rank": int(enc_grid.get_pg("dp").rank()),
    }
    gathered: list[Optional[dict[str, Any]]] = [None] * world_size
    dist.all_gather_object(gathered, entry)
    rank_map = sorted([g for g in gathered if g is not None], key=lambda x: x["rank"])
    rank_to_host = {r["rank"]: r["hostname"] for r in rank_map}

    pp_groups = [sorted(r) for r in llm_grid.get_rank_enum("pp")]
    llm_dp_groups = [sorted(r) for r in llm_grid.get_rank_enum("dp")]
    enc_dp_groups = [sorted(r) for r in enc_grid.get_rank_enum("dp")]

    def _cross_node(groups: list[list[int]]) -> bool:
        return any(len({rank_to_host[r] for r in g}) > 1 for g in groups)

    comm_summary = {
        "unique_hosts": sorted(set(rank_to_host.values())),
        "pp_groups_cross_node": _cross_node(pp_groups),
        "llm_dp_groups_cross_node": _cross_node(llm_dp_groups),
        "enc_dp_groups_cross_node": _cross_node(enc_dp_groups),
        "pp_groups": pp_groups,
        "llm_dp_groups": llm_dp_groups,
    }
    return rank_map, comm_summary


def _run_mode(
    mode: str,
    args: argparse.Namespace,
    enc_grid: HyperCommGrid,
    llm_grid: HyperCommGrid,
    language_pg: ProcessGroupCollection,
    vision_pg: ProcessGroupCollection,
    manifest_samples: Optional[list[dict[str, Any]]],
) -> dict[str, Any]:
    rank = dist.get_rank()
    pp_rank = language_pg.pp.rank()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    init_seed = args.seed + 777 if args.load_checkpoint_dir else args.seed
    if mode == "plain":
        model, optimizer, p2p_comm = _build_plain_model(args, language_pg, seed=init_seed)
        engine = None
    else:
        model, optimizer, p2p_comm = _build_benchmark_model(
            args, enc_grid, llm_grid, language_pg, vision_pg, seed=init_seed
        )
        engine = _make_engine(args, mode, args.pp, args.num_microbatches)

    if args.load_checkpoint_dir:
        _load_torch_dist_ckpt(model, optimizer, args.load_checkpoint_dir, mode)

    mock_cfg = VariableVLMMockConfig(
        seq_length=args.seq_length,
        vocab_size=args.vocab_size,
        dtype=torch.float32 if args.fp32 else torch.bfloat16,
        seed=args.seed,
    )

    llm_dp_rank = llm_grid.get_pg("dp").rank()
    replica_enc_slots = enc_grid.get_pg("dp").size() // llm_grid.get_pg("dp").size()
    enc_slot = enc_grid.get_pg("dp").rank() % replica_enc_slots

    if mode == "plain":
        raw_stage = model.module
        vit_params = (
            sum(p.numel() for p in raw_stage.vision_encoder.parameters())
            if raw_stage.vision_encoder is not None
            else 0
        )
        llm_stage_params = sum(p.numel() for p in raw_stage.language_model.parameters())
        vt = torch.tensor([vit_params], device="cuda", dtype=torch.long)
        dist.all_reduce(vt, op=dist.ReduceOp.MAX)
        vit_params = int(vt.item())
    else:
        vit_params = sum(p.numel() for p in model.modality_submodules["images"].parameters())
        llm_stage_params = sum(p.numel() for p in model.language_model.parameters())

    start_step = max(0, int(args.start_step))
    stop_step = int(args.steps) if int(args.stop_step) < 0 else int(args.stop_step)

    step_times_ms: list[float] = []
    step_losses: list[float] = []
    step_grad_norms: list[float] = []
    step_peak_gb: list[float] = []
    stage0_peak_gb: list[float] = []
    llm_peak_gb: list[float] = []

    for s_idx in range(start_step, stop_step):
        if manifest_samples is not None:
            batches = build_manifest_step_batches(
                manifest_samples,
                step_idx=s_idx,
                num_microbatches=args.num_microbatches,
                llm_dp_rank=llm_dp_rank,
                enc_slot_in_replica=enc_slot,
                replica_enc_slots=replica_enc_slots,
                cfg=mock_cfg,
                for_native_three_phase=(mode == "native"),
            )
        else:
            batches = build_skewed_step_batches(
                step_idx=s_idx,
                num_microbatches=args.num_microbatches,
                llm_dp_rank=llm_dp_rank,
                enc_slot_in_replica=enc_slot,
                replica_enc_slots=replica_enc_slots,
                cfg=mock_cfg,
                for_native_three_phase=(mode == "native"),
            )

        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        model.zero_grad_buffer()
        optimizer.zero_grad()
        if mode == "plain":
            losses = forward_backward_pipelining_without_interleaving(
                forward_step_func=_plain_forward_step,
                data_iterator=iter(batches),
                model=model,
                num_microbatches=args.num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=1,
                decoder_seq_length=args.seq_length,
                forward_only=False,
                collect_non_loss_data=False,
                p2p_communicator=p2p_comm,
                pg_collection=language_pg,
            )
        else:
            losses = colocated_forward_backward_with_pp(
                mimo_model=model,
                data_iterator=iter(batches),
                num_microbatches=args.num_microbatches,
                encoder_grid=enc_grid,
                llm_grid=llm_grid,
                encoder_name="images",
                forward_only=False,
                inputs_pre_sliced=True,
                bubble_engine=engine,
                p2p_communicator=p2p_comm,
                pg_collection=language_pg,
                seq_length=args.seq_length,
                micro_batch_size=1,
                decoder_seq_length=args.seq_length,
                collect_non_loss_data=False,
            )
        _, grad_norm, _ = optimizer.step()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        step_grad_norms.append(float(grad_norm) if grad_norm is not None else 0.0)

        # Compute true full-step peak allocation (accounting for per-phase peak resets in offloader)
        local_peak_gb = torch.cuda.max_memory_allocated() / 1e9
        if engine is not None and engine.offloader is not None:
            for tag_stats in engine.offloader.last_step_memory.values():
                local_peak_gb = max(local_peak_gb, float(tag_stats.get("peak_GB", 0.0)))

        s0_local_peak = local_peak_gb if pp_rank == 0 else 0.0
        stats_t = torch.tensor(
            [elapsed_ms, local_peak_gb, s0_local_peak], device="cuda", dtype=torch.float64
        )
        dist.all_reduce(stats_t, op=dist.ReduceOp.MAX)
        step_times_ms.append(float(stats_t[0].item()))
        step_peak_gb.append(float(stats_t[1].item()))
        stage0_peak_gb.append(float(stats_t[2].item()))

        if engine is not None and engine.offloader is not None:
            l_end = engine.offloader.last_step_memory.get("llm_end", {})
            lp_t = torch.tensor(
                [float(l_end.get("peak_GB", 0.0))], device="cuda", dtype=torch.float64
            )
            dist.all_reduce(lp_t, op=dist.ReduceOp.MAX)
            llm_peak_gb.append(float(lp_t[0].item()))

        # Global mean loss across all DP replicas (identical across all 5 modes)
        loss_val = torch.tensor(
            sum(x["loss_reduced"] for x in losses) if losses else 0.0,
            dtype=torch.float64,
            device="cuda",
        )
        last_pp = dist.get_global_rank(language_pg.pp, language_pg.pp.size() - 1)
        dist.broadcast(loss_val, src=last_pp, group=language_pg.pp)
        dist.all_reduce(loss_val, op=dist.ReduceOp.SUM, group=language_pg.dp_cp)
        global_tokens = float(args.num_microbatches * args.seq_length * language_pg.dp_cp.size())
        step_losses.append(float(loss_val.item()) / global_tokens)

        # Legacy in-process checkpoint check (when --checkpoint-dir is used)
        if args.checkpoint_dir and s_idx == args.checkpoint_step:
            _save_torch_dist_ckpt(model, optimizer, args.checkpoint_dir, mode, rank)
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()
            if mode == "plain":
                model, optimizer, p2p_comm = _build_plain_model(
                    args, language_pg, seed=args.seed + 777
                )
            else:
                model, optimizer, p2p_comm = _build_benchmark_model(
                    args, enc_grid, llm_grid, language_pg, vision_pg, seed=args.seed + 777
                )
            _load_torch_dist_ckpt(model, optimizer, args.checkpoint_dir, mode)
            engine = _make_engine(args, mode, args.pp, args.num_microbatches)

    if args.save_checkpoint_dir:
        _save_torch_dist_ckpt(model, optimizer, args.save_checkpoint_dir, mode, rank)

    if args.dump_state_dir:
        _dump_rank_state(model, optimizer, args.dump_state_dir, mode, rank)

    steady = step_times_ms[args.warmup_steps :] or step_times_ms
    del model, optimizer, engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": mode,
        "vit_params_M": round(vit_params / 1e6, 2),
        "llm_stage_params_M": round(llm_stage_params / 1e6, 2),
        "start_step": start_step,
        "stop_step": stop_step,
        "step_times_ms": [round(x, 2) for x in step_times_ms],
        "steady_median_ms": round(statistics.median(steady), 2),
        "steady_mean_ms": round(statistics.mean(steady), 2),
        "peak_alloc_gb": round(max(step_peak_gb[args.warmup_steps :] or step_peak_gb), 3),
        "stage0_peak_alloc_gb": round(
            max(stage0_peak_gb[args.warmup_steps :] or stage0_peak_gb), 3
        ),
        "llm_1f1b_peak_gb": (
            round(max(llm_peak_gb[args.warmup_steps :] or llm_peak_gb), 3) if llm_peak_gb else None
        ),
        "step_losses": [round(x, 6) for x in step_losses],
        "step_grad_norms": [round(x, 6) for x in step_grad_norms],
    }


def parse_args() -> argparse.Namespace:
    """Return parsed CLI arguments."""
    p = argparse.ArgumentParser(description="Colocated MIMO ViT-in-PP-Bubble benchmark")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--cp", type=int, default=1)
    p.add_argument("--pp", type=int, default=8)
    p.add_argument("--dp", type=int, default=1)
    p.add_argument("--num-microbatches", type=int, default=32)
    p.add_argument("--seq-length", type=int, default=1024)
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--llm-layers", type=int, default=16)
    p.add_argument("--llm-hidden", type=int, default=1536)
    p.add_argument("--llm-ffn-hidden", type=int, default=4096)
    p.add_argument("--llm-heads", type=int, default=16)
    p.add_argument("--vit-layers", type=int, default=20)
    p.add_argument("--vit-hidden", type=int, default=1152)
    p.add_argument("--vit-ffn-hidden", type=int, default=4304)
    p.add_argument("--vit-heads", type=int, default=16)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--stop-step", type=int, default=-1)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--planner-cap-scale",
        type=float,
        default=1.0,
        help="Scale factor applied to default P=8 bubble planner ms capacities",
    )
    p.add_argument(
        "--enable-cd-bwd",
        action="store_true",
        default=False,
        help="Enable S0/remote cooldown micro-chunk backward hooks",
    )
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--recompute-llm", action="store_true")
    p.add_argument("--use-distributed-optimizer", action="store_true", default=True)
    p.add_argument(
        "--no-distributed-optimizer", dest="use_distributed_optimizer", action="store_false"
    )
    p.add_argument("--overlap-grad-reduce", action="store_true", default=True)
    p.add_argument("--no-overlap-grad-reduce", dest="overlap_grad_reduce", action="store_false")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["plain", "native", "winplan", "bubble", "bubble_offload"],
        choices=["plain", "native", "winplan", "bubble", "bubble_offload"],
    )
    p.add_argument("--manifest", type=str, default="", help="Optional JSONL image manifest path")
    p.add_argument("--manifest-max-samples", type=int, default=256)
    p.add_argument("--checkpoint-dir", type=str, default="")
    p.add_argument("--checkpoint-step", type=int, default=2)
    p.add_argument("--save-checkpoint-dir", type=str, default="")
    p.add_argument("--load-checkpoint-dir", type=str, default="")
    p.add_argument("--dump-state-dir", type=str, default="")
    p.add_argument("--output-json", type=str, default="")
    return p.parse_args()


def _get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def main() -> None:
    """Run colocated MIMO benchmark modes and write summary JSON."""
    args = parse_args()
    for k in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(k, None)
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    enc_grid, llm_grid, language_pg, vision_pg = _init_grids(
        world_size, args.tp, args.cp, args.pp, args.dp
    )
    rank_to_host, comm_summary = _collect_topology_info(enc_grid, llm_grid, language_pg)
    if rank == 0:
        sys.stdout.write(
            f"[TOPO] hosts={comm_summary['unique_hosts']} world_size={world_size} "
            f"pp_cross={comm_summary['pp_groups_cross_node']} "
            f"llm_dp_cross={comm_summary['llm_dp_groups_cross_node']} "
            f"enc_dp_cross={comm_summary['enc_dp_groups_cross_node']}\n"
        )
        sys.stdout.flush()

    manifest_samples = None
    if args.manifest:
        manifest_samples = load_manifest_samples(
            args.manifest, max_samples=args.manifest_max_samples, decode_pixels=True
        )
        if rank == 0:
            sys.stdout.write(f"Loaded {len(manifest_samples)} real samples from {args.manifest}\n")
            sys.stdout.flush()

    results: dict[str, Any] = {}
    for mode in args.modes:
        res = _run_mode(mode, args, enc_grid, llm_grid, language_pg, vision_pg, manifest_samples)
        results[mode] = res
        if rank == 0:
            sys.stdout.write(
                f"[BENCH] mode={mode:14s} steady_median={res['steady_median_ms']:7.2f} ms "
                f"peak_alloc={res['peak_alloc_gb']:.3f} GB "
                f"s0_peak={res['stage0_peak_alloc_gb']:.3f} GB "
                f"step0_loss={res['step_losses'][0]:.6f} "
                f"step0_gn={res['step_grad_norms'][0]:.5f}\n"
            )
            sys.stdout.flush()

    if rank == 0:
        native_ms = results["native"]["steady_median_ms"] if "native" in results else None
        plain_ms = results["plain"]["steady_median_ms"] if "plain" in results else None
        for res in results.values():
            if native_ms:
                res["speedup_vs_native"] = round(native_ms / res["steady_median_ms"], 3)
            if plain_ms:
                res["speedup_vs_plain"] = round(plain_ms / res["steady_median_ms"], 3)
        payload = {
            "git_sha": _get_git_sha(),
            "config": vars(args),
            "device_name": torch.cuda.get_device_name(0),
            "world_size": world_size,
            "gbs": args.num_microbatches * args.dp,
            "rank_to_host": rank_to_host,
            "inter_node_comm": comm_summary,
            "results": results,
        }
        if args.output_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            with open(args.output_json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        sys.stdout.flush()

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
