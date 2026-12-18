# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic variable-resolution skewed multimodal mock dataset for colocated MIMO.

Generates zero-download synthetic microbatches with skewed image counts (0..16 images per
sample), heterogeneous image resolutions (different ``grid_thw`` shapes), and text-only
samples so researchers and CI can benchmark and verify colocated WindowShardPlan,
ViT-in-PP-Bubble scheduling, and BubbleEncoderOffload without external data dependencies.

Also includes :func:`load_manifest_image_dataset`, an optional loader for local JSONL
manifests (e.g., exported DocVQA / MMMU subsets containing ``images`` and ``sizes`` fields)
that converts real images into patch-packed ``(pixel_values, grid_thw)`` tensors.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch

IMG_TOKEN_ID = 31999
DEFAULT_PATCH_SIZE = 14
DEFAULT_MERGE_SIZE = 2


@dataclass(frozen=True)
class VariableVLMMockConfig:
    """Configuration for deterministic variable-resolution skewed VLM mock batches."""

    seq_length: int = 1024
    vocab_size: int = 32000
    patch_dim: int = 588  # 3 * 14 * 14
    spatial_merge_size: int = DEFAULT_MERGE_SIZE
    encoder_name: str = "images"
    encoder_subkey: str = "vit"
    img_token_id: int = IMG_TOKEN_ID
    dtype: torch.dtype = torch.bfloat16
    seed: int = 2026


# Skewed image-grid patterns per microbatch (each h, w is divisible by spatial_merge_size=2).
# Covers: heavy high-res multi-image (up to 12 images / 336+ merged rows), medium multi-image,
# single thumbnail, and text-only (0 images) — mirroring realistic SFT/VLM microbatch skew.
_SKEWED_GRID_PATTERNS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    # Heavy document/multi-image microbatch (12 images, 344 merged visual tokens)
    (
        (1, 16, 16),
        (1, 16, 12),
        (1, 14, 14),
        (1, 12, 12),
        (1, 10, 12),
        (1, 10, 10),
        (1, 8, 12),
        (1, 8, 8),
        (1, 8, 8),
        (1, 6, 8),
        (1, 6, 6),
        (1, 6, 6),
    ),
    # Medium-light (2 images, 40 merged visual tokens)
    ((1, 10, 8), (1, 8, 10)),
    # Text-only (0 images, 0 visual tokens)
    (),
    # Heavy high-res multi-page (8 images, 416 merged visual tokens)
    (
        (1, 20, 16),
        (1, 18, 16),
        (1, 16, 16),
        (1, 14, 14),
        (1, 12, 14),
        (1, 12, 12),
        (1, 10, 10),
        (1, 8, 8),
    ),
    # Single small image (1 image, 9 merged visual tokens)
    ((1, 6, 6),),
    # Text-only (0 images)
    (),
    # Medium (4 images, 128 merged visual tokens)
    ((1, 12, 12), (1, 12, 12), (1, 12, 10), (1, 10, 10)),
    # Extreme burst (16 mixed-res images, 468 merged visual tokens)
    (
        (1, 18, 18),
        (1, 16, 16),
        (1, 14, 14),
        (1, 14, 12),
        (1, 12, 12),
        (1, 12, 10),
        (1, 10, 12),
        (1, 10, 10),
        (1, 10, 8),
        (1, 8, 10),
        (1, 8, 8),
        (1, 8, 8),
        (1, 8, 6),
        (1, 6, 8),
        (1, 6, 6),
        (1, 6, 6),
    ),
)


def _fit_grids_to_seq(
    grids: tuple[tuple[int, int, int], ...], seq_length: int, merge_area: int
) -> tuple[tuple[int, int, int], ...]:
    """Keep prefix of ``grids`` whose merged visual tokens fit inside ``seq_length``."""
    budget = max(0, seq_length - 16)
    kept: list[tuple[int, int, int]] = []
    used = 0
    for t, h, w in grids:
        rows = (t * h * w) // merge_area
        if used + rows > budget:
            break
        kept.append((t, h, w))
        used += rows
    return tuple(kept)


def build_skewed_step_batches(
    *,
    step_idx: int,
    num_microbatches: int,
    llm_dp_rank: int,
    enc_slot_in_replica: int,
    replica_enc_slots: int,
    cfg: VariableVLMMockConfig,
    for_native_three_phase: bool = False,
    device: Optional[torch.device] = None,
    custom_grids_per_mb: Optional[list[tuple[tuple[int, int, int], ...]]] = None,
    custom_pixels_per_mb: Optional[list[Optional[torch.Tensor]]] = None,
) -> list[dict[str, Any]]:
    """Build one step of deterministic variable-resolution skewed multimodal microbatches.

    Args:
        step_idx: Zero-based step index (deterministically varies inputs and skew rotation).
        num_microbatches: Number of microbatches ``M`` in the gradient accumulation window.
        llm_dp_rank: LLM data-parallel rank (seeds independent replica inputs).
        enc_slot_in_replica: Encoder slot ``0 .. replica_enc_slots - 1`` within the LLM replica.
        replica_enc_slots: ``enc_dp // llm_dp``.
        cfg: Dataset configuration.
        for_native_three_phase: If True, assign microbatch ``j``'s visual tensors only to
            rank ``j % replica_enc_slots == enc_slot_in_replica`` (giving empty ``(0, ...)``
            tensors to other slots so :class:`ColocatedBridgeCommunicator` gathers the exact
            same visual rows as :class:`BubbleScheduleEngine`).
        device: Target tensor device (defaults to current CUDA device).
        custom_grids_per_mb: Optional override of ``grid_thw`` tuples per microbatch (e.g.
            loaded from a real image manifest).
        custom_pixels_per_mb: Optional override of patch-packed pixel tensors per microbatch.
    """
    dev = device or torch.device("cuda")
    merge_area = cfg.spatial_merge_size * cfg.spatial_merge_size
    batches: list[dict[str, Any]] = []

    for j in range(num_microbatches):
        gen = torch.Generator(device="cpu").manual_seed(
            cfg.seed + step_idx * 997 + llm_dp_rank * 131 + j
        )
        if custom_grids_per_mb is not None:
            raw_grids = custom_grids_per_mb[j]
        else:
            raw_grids = _SKEWED_GRID_PATTERNS[(j + step_idx * 3) % len(_SKEWED_GRID_PATTERNS)]
        grids = _fit_grids_to_seq(raw_grids, cfg.seq_length, merge_area)

        total_patches = sum(t * h * w for t, h, w in grids)
        total_rows = total_patches // merge_area

        input_ids = torch.randint(
            0, cfg.vocab_size - 2, (1, cfg.seq_length), generator=gen, dtype=torch.long
        )
        if total_rows > 0:
            input_ids[0, :total_rows] = cfg.img_token_id
        labels = torch.randint(
            0, cfg.vocab_size - 2, (1, cfg.seq_length), generator=gen, dtype=torch.long
        )
        loss_mask = torch.ones((1, cfg.seq_length), dtype=torch.float32)
        position_ids = torch.arange(cfg.seq_length, dtype=torch.long).unsqueeze(0)

        if custom_pixels_per_mb is not None and custom_pixels_per_mb[j] is not None:
            full_pv = custom_pixels_per_mb[j][:total_patches].to(dtype=cfg.dtype)
        else:
            full_pv = torch.randn((total_patches, cfg.patch_dim), generator=gen, dtype=cfg.dtype)
        full_grid = torch.tensor(grids, dtype=torch.long).reshape(-1, 3)

        if for_native_three_phase and (j % replica_enc_slots != enc_slot_in_replica):
            local_pv = torch.empty((0, cfg.patch_dim), dtype=cfg.dtype)
            local_grid = torch.empty((0, 3), dtype=torch.long)
        else:
            local_pv = full_pv
            local_grid = full_grid

        batches.append(
            {
                "input_ids": input_ids.to(dev, non_blocking=True),
                "labels": labels.to(dev, non_blocking=True),
                "loss_mask": loss_mask.to(dev, non_blocking=True),
                "position_ids": position_ids.to(dev, non_blocking=True),
                "attention_mask": None,
                "visual_grids": grids,
                "modality_inputs": {
                    cfg.encoder_name: {
                        cfg.encoder_subkey: {
                            "hidden_states": local_pv.to(dev, non_blocking=True),
                            "grid_thw": local_grid.to(dev, non_blocking=True),
                        }
                    }
                },
            }
        )
    return batches


def _quantize_image_grid(
    width: int,
    height: int,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    merge_size: int = DEFAULT_MERGE_SIZE,
    min_side_patches: int = 4,
    max_patches: int = 576,
) -> tuple[int, int, int]:
    """Map a real ``(width, height)`` image size into a merge-aligned ``(1, h_p, w_p)`` grid."""
    step = patch_size * merge_size
    h_p = max(min_side_patches, int(round(height / step)) * merge_size)
    w_p = max(min_side_patches, int(round(width / step)) * merge_size)
    if h_p * w_p > max_patches:
        scale = math.sqrt(max_patches / float(h_p * w_p))
        h_p = max(min_side_patches, int(h_p * scale // merge_size) * merge_size)
        w_p = max(min_side_patches, int(w_p * scale // merge_size) * merge_size)
    return (1, h_p, w_p)


def load_manifest_samples(
    manifest_path: str,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    merge_size: int = DEFAULT_MERGE_SIZE,
    max_patches_per_image: int = 576,
    max_samples: Optional[int] = None,
    decode_pixels: bool = True,
) -> list[dict[str, Any]]:
    """Load real image samples from a JSONL manifest (``images``, ``sizes`` fields).

    Each returned item contains ``grids: tuple[tuple[int, int, int], ...]`` and
    (when ``decode_pixels=True`` and Pillow is installed) ``pixels: torch.Tensor``
    of shape ``(total_patches, 3 * patch_size * patch_size)``.
    """
    base_dir = os.path.dirname(os.path.abspath(manifest_path))
    pil_image = None
    if decode_pixels:
        try:
            from PIL import Image as _PILImage

            pil_image = _PILImage
        except ImportError:
            pil_image = None

    samples: list[dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            img_paths = rec.get("images") or []
            sizes = rec.get("sizes") or []
            grids: list[tuple[int, int, int]] = []
            patch_chunks: list[torch.Tensor] = []
            for idx, rel in enumerate(img_paths):
                full_path = os.path.join(base_dir, rel)
                if idx < len(sizes) and len(sizes[idx]) == 2:
                    w, h = int(sizes[idx][0]), int(sizes[idx][1])
                elif pil_image is not None and os.path.exists(full_path):
                    with pil_image.open(full_path) as im:
                        w, h = im.size
                else:
                    w, h = 224, 224
                grid = _quantize_image_grid(
                    w,
                    h,
                    patch_size=patch_size,
                    merge_size=merge_size,
                    max_patches=max_patches_per_image,
                )
                grids.append(grid)
                if pil_image is not None and os.path.exists(full_path):
                    _, hp, wp = grid
                    with pil_image.open(full_path) as im:
                        im_rgb = im.convert("RGB").resize((wp * patch_size, hp * patch_size))
                        arr = torch.frombuffer(bytearray(im_rgb.tobytes()), dtype=torch.uint8)
                        arr = arr.reshape(hp * patch_size, wp * patch_size, 3).float() / 255.0
                        # Patchify (hp, patch_size, wp, patch_size, 3) -> (hp*wp, 3*patch_size^2)
                        patches = (
                            arr.reshape(hp, patch_size, wp, patch_size, 3)
                            .permute(0, 2, 4, 1, 3)
                            .reshape(hp * wp, 3 * patch_size * patch_size)
                        )
                        patch_chunks.append(patches)
            pixels = torch.cat(patch_chunks, dim=0) if patch_chunks else None
            samples.append(
                {"id": rec.get("id", str(len(samples))), "grids": tuple(grids), "pixels": pixels}
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def build_manifest_step_batches(
    samples: list[dict[str, Any]],
    *,
    step_idx: int,
    num_microbatches: int,
    llm_dp_rank: int,
    enc_slot_in_replica: int,
    replica_enc_slots: int,
    cfg: VariableVLMMockConfig,
    for_native_three_phase: bool = False,
    device: Optional[torch.device] = None,
    pack_multi_samples: bool = True,
) -> list[dict[str, Any]]:
    """Pack real manifest samples into ``num_microbatches`` with realistic sample-count skew."""
    n = len(samples)
    if n == 0:
        raise ValueError("Manifest contains no samples")
    # Variable packing counts per microbatch (0..4 real samples packed together) to reflect
    # variable-length SFT packing where some microbatches are text-only and others hold multi-page
    # docs.
    pack_counts = (4, 1, 0, 3, 1, 0, 2, 4) if pack_multi_samples else (1,)
    cursor = (step_idx * num_microbatches * 2 + llm_dp_rank * 7) % n
    grids_per_mb: list[tuple[tuple[int, int, int], ...]] = []
    pixels_per_mb: list[Optional[torch.Tensor]] = []
    for j in range(num_microbatches):
        cnt = pack_counts[(j + step_idx) % len(pack_counts)]
        mb_grids: list[tuple[int, int, int]] = []
        mb_pix: list[torch.Tensor] = []
        for _ in range(cnt):
            s = samples[cursor % n]
            cursor += 1
            mb_grids.extend(s["grids"])
            if s["pixels"] is not None:
                mb_pix.append(s["pixels"])
        grids_per_mb.append(tuple(mb_grids))
        pixels_per_mb.append(torch.cat(mb_pix, dim=0) if mb_pix else None)

    return build_skewed_step_batches(
        step_idx=step_idx,
        num_microbatches=num_microbatches,
        llm_dp_rank=llm_dp_rank,
        enc_slot_in_replica=enc_slot_in_replica,
        replica_enc_slots=replica_enc_slots,
        cfg=cfg,
        for_native_three_phase=for_native_three_phase,
        device=device,
        custom_grids_per_mb=grids_per_mb,
        custom_pixels_per_mb=pixels_per_mb,
    )
