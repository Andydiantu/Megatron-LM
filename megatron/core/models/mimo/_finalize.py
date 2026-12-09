# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Gradient finalization for colocated MimoModel training.

A colocated :class:`MimoModel` is a ``MegatronModule`` whose language model and
modality submodules are *separately* wrapped in ``DistributedDataParallel`` over
*different* data-parallel groups (the encoder and LLM can run different DP
factorizations under fan-in / fan-out). The stock
:func:`megatron.core.distributed.finalize_model_grads.finalize_model_grads`
expects a list of DDP chunks and a single ``pg_collection``; called on a bare
``MimoModel`` it raises ``AttributeError`` (``MimoModel`` has no
``finish_grad_sync`` / ``scale_gradients``) and it cannot reduce two submodules
over two different DP groups.

:func:`finalize_mimo_grads` dispatches finalization to each DDP submodule with
its own ``pg_collection``. Wire it into ``config.finalize_model_grads_func`` for
colocated runs (see :func:`colocated_forward_backward_with_pp`).
"""

import math
from typing import Optional

import torch
import torch.distributed as dist

from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.process_groups_config import ProcessGroupCollection


def _ddp_gradient_scale(ddp) -> float:
    """Factor a DDP chunk applies to the sum of its ranks' local gradients.

    DDP either pre-scales by ``gradient_scaling_factor`` (1.0 under per-token loss,
    else ``1/dp_cp``) and sum-reduces, or averages inside the collective.
    """
    factors = {float(buffer.gradient_scaling_factor) for buffer in ddp.buffers}
    if not factors:
        return 1.0  # nothing trainable
    if len(factors) != 1:
        raise ValueError(f"DDP buffers disagree on gradient_scaling_factor: {sorted(factors)}")
    factor = factors.pop()
    if ddp.ddp_config.average_in_collective:
        factor /= ddp.dp_cp_group.size()
    return factor


def _scale_factor_tensor(chunk, value: float) -> torch.Tensor:
    """Build an FP32 scalar tensor on the DDP chunk's gradient device.

    ``ParamAndGradBuffer.scale_gradients`` expects a ``torch.Tensor`` (for FP32
    precision preservation under low-precision gradient buffers).
    """
    device = torch.device("cpu")
    for buffer in getattr(chunk, "buffers", ()):
        grad_data = getattr(buffer, "grad_data", None)
        if isinstance(grad_data, torch.Tensor):
            device = grad_data.device
            break
    return torch.tensor(value, dtype=torch.float32, device=device)


def finalize_mimo_grads(
    mimo_model,
    num_tokens: Optional[torch.Tensor],
    language_pg: ProcessGroupCollection,
    vision_pg: ProcessGroupCollection,
    force_all_reduce: bool = False,
) -> None:
    """Finalize gradients for a colocated MimoModel's two DDP submodules.

    Mirrors :func:`finalize_model_grads` but dispatches per submodule with its
    own process-group collection, so the encoder (over ``vision_pg``) and the
    LLM (over ``language_pg``) are each reduced over the correct DP group.

    When ``num_tokens`` is provided (``calculate_per_token_loss=True``), it is the
    LLM-local valid-token sum (the loss runs LLM-side). It is reduced to a single
    global divisor ``N_global`` over the LLM PP+DP groups and applied *uniformly*
    to both submodules, so the encoder and LLM see the same normalization.

    The gradient reaching an encoder through the bridge is that of the same local
    losses the LLM back-propagates, so encoder gradients must carry the LLM DDP's
    normalization, not their own: each DDP pre-scales (or averages) by a factor
    that depends on its own config and DP size (``1/encoder_dp`` vs ``1/llm_dp``
    under the per-microbatch mean, or an encoder config without
    ``calculate_per_token_loss`` under per-token loss). Encoder gradients are
    rescaled by ``llm_factor / encoder_factor`` after the per-side finish.

    Args:
        mimo_model: The colocated ``MimoModel`` (not DDP-wrapped itself).
        num_tokens: LLM-local token-count tensor, or ``None``.
        language_pg: Process-group collection for the language model's DDP.
        vision_pg: Process-group collection for the modality submodules' DDP.
        force_all_reduce: Forwarded to per-submodule ``finalize_model_grads``.
    """
    submodules = []  # list[(ddp_chunk, pg_collection)]
    if mimo_model.language_model is not None:
        submodules.append((mimo_model.language_model, language_pg))
    for submodule in mimo_model.modality_submodules.values():
        if submodule is not None:
            submodules.append((submodule, vision_pg))

    # Reduce the LLM-local token count to a single global divisor (over the LLM
    # PP+DP groups) so both submodules normalize identically. The encoder's own
    # DP group would yield a different count under DP mismatch.
    inv_tokens = None
    if num_tokens is not None:
        pp = getattr(language_pg, 'pp', None)
        if pp is not None and pp.size() > 1:
            last_rank = dist.get_global_rank(pp, pp.size() - 1)
            dist.broadcast(num_tokens, src=last_rank, group=pp)
        dp = (
            language_pg.dp_cp if getattr(language_pg, 'dp_cp', None) is not None else language_pg.dp
        )
        dist.all_reduce(num_tokens, group=dp, op=dist.ReduceOp.SUM)
        # Keep the reciprocal as an FP32 tensor (matching finalize_model_grads)
        # so ParamAndGradBuffer.scale_gradients preserves precision on low-precision buffers.
        safe_num_tokens = torch.clamp(num_tokens.to(dtype=torch.float32), min=1.0)
        inv_tokens = torch.where(
            num_tokens > 0, 1.0 / safe_num_tokens, torch.ones_like(safe_num_tokens)
        )

    # Per-side DDP finish with no built-in num_tokens scaling.
    for chunk, pg in submodules:
        finalize_model_grads(
            [chunk], num_tokens=None, pg_collection=pg, force_all_reduce=force_all_reduce
        )

    # Encoders take the LLM's normalization (see docstring).
    if mimo_model.language_model is not None:
        language_scale = _ddp_gradient_scale(mimo_model.language_model)
        for chunk, _ in submodules:
            if chunk is mimo_model.language_model:
                continue
            ratio = language_scale / _ddp_gradient_scale(chunk)
            if not math.isclose(ratio, 1.0):
                chunk.scale_gradients(_scale_factor_tensor(chunk, ratio))

    # Uniform divide by the global token count (guard the fully-masked batch).
    if inv_tokens is not None:
        for chunk, _ in submodules:
            chunk.scale_gradients(inv_tokens)
