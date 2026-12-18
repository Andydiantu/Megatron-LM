# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bubble-interleaved execution engine for colocated MIMO training with LLM PP>1.

Executes a per-step :class:`StepSchedule` IR inside Megatron-Core's standard
1F1B pipeline schedule (:func:`forward_backward_pipelining_without_interleaving`),
eliminating encoder straggler skew and hiding encoder forward/backward inside
LLM pipeline warmup, steady-state, and cooldown bubbles:

- **Phase 1 (Balanced WindowShardPlan or Whole-MB)**: Encodes early microbatches
  across all ``P`` pipeline stages and gathers visual rows to stage 0 over the
  dedicated ``g_up`` communicator.
- **Phase 2 (LLM 1F1B + Bubble Interleaving)**:
  - Runs deferred encoder forwards inside ``pre`` and ``aw0`` bubbles and
    piggybacks their embeddings onto LLM backward P2P transfers (``emb_wave``).
  - Piggybacks completed visual gradients from stage 0 forward onto LLM forward
    P2P transfers (``grad_wave``) or dispatches them during stage-0 cooldown
    hooks (``b_hook``) over ``g_down``.
  - Executes optional cooldown micro-chunk backwards (``cd_hook``) inside
    ``recv_backward`` gaps and post-LLM end-of-pipeline backwards (``owner_b``)
    on stages ``1..P-1``.
- **Phase 3 (Balanced Tail WindowShardPlan or Whole-MB)**: Scatters remaining
  visual gradients from stage 0 across all ``P`` stages over ``g_down`` and
  completes all remaining encoder backwards before a single deferred
  ``finalize_mimo_grads`` call.

All P2P hooks are scoped to a context manager for the duration of Phase 2 and
are unconditionally restored on exit, leaving no global monkey-patches behind.
"""

from __future__ import annotations

import functools
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist

from megatron.core.models.mimo.bubble_schedule.ir import StepSchedule, validate_schedule
from megatron.core.models.mimo.bubble_schedule.planner import (
    DecoupledPlannerConfig,
    DecoupledWinPlanPlanner,
)
from megatron.core.models.mimo.bubble_schedule.transport import (
    ChunkLedger,
    ReplicaTransport,
    StepTimer,
    TaskRuntimeState,
)
from megatron.core.models.mimo.colocated_winplan import (
    WindowShardPlan,
    slice_visual_tensors_for_slot,
)

# Optional pre-sliced batch dict keys for custom dataloaders/collates that
# construct per-stage WindowShardPlan or decoupled-backward shards on CPU.
P1_WIN_SHARD_KEY = "_bubble_p1_win_shard"
P3_WIN_SHARD_KEY = "_bubble_p3_win_shard"
DECOUPLED_BWD_INPUTS_KEY = "_bubble_decoupled_bwd_inputs"


@dataclass
class BubbleEngineConfig:
    """Runtime configuration for :class:`BubbleScheduleEngine`."""

    planner_config: Optional[DecoupledPlannerConfig] = None
    spatial_merge_size: int = 2
    embedding_dtype: Optional[torch.dtype] = None
    max_p1_win_patches: int = 0
    max_p3_win_patches: int = 0
    async_b_send: bool = True
    sync_mode: str = "blocking"  # "blocking" | "stream"
    global_fetch_barrier: str = "first_step"  # "never" | "first_step" | "always"
    global_encode_barrier: str = "first_step"  # "never" | "first_step" | "always"
    record_timing: bool = False

    def __post_init__(self) -> None:
        if self.spatial_merge_size < 1:
            raise ValueError(f"spatial_merge_size must be >= 1, got {self.spatial_merge_size}")
        if self.sync_mode not in ("blocking", "stream"):
            raise ValueError(f"Invalid sync_mode={self.sync_mode!r}")
        for name, val in (
            ("global_fetch_barrier", self.global_fetch_barrier),
            ("global_encode_barrier", self.global_encode_barrier),
        ):
            if val not in ("never", "first_step", "always"):
                raise ValueError(f"Invalid {name}={val!r}")


def _find_patch_packed_entry(
    mod_inputs: Optional[dict], modality_key: str
) -> Optional[tuple[str, dict[str, Any]]]:
    """Locate ``(encoder_key, encoder_dict)`` holding a ``grid_thw`` tensor."""
    if not mod_inputs:
        return None
    encs = mod_inputs.get(modality_key)
    if not isinstance(encs, dict):
        return None
    for enc_key, val in encs.items():
        if isinstance(val, dict) and val.get("grid_thw") is not None:
            return enc_key, val
    return None


def _patch_tensor_key(enc_dict: dict[str, Any], total_patches: int) -> Optional[str]:
    """Identify the primary patch-packed tensor key in ``enc_dict``."""
    for candidate in ("hidden_states", "pixel_values"):
        val = enc_dict.get(candidate)
        if torch.is_tensor(val) and val.ndim >= 1 and val.shape[0] == total_patches:
            return candidate
    for key, val in enc_dict.items():
        if key == "grid_thw":
            continue
        if torch.is_tensor(val) and val.ndim >= 1 and val.shape[0] == total_patches:
            return key
    return None


def _modality_total_patches(mod_inputs: Optional[dict]) -> int:
    """Return total patch count across all ``grid_thw`` entries in ``mod_inputs``."""
    if not mod_inputs:
        return 0
    total = 0
    for encs in mod_inputs.values():
        if not isinstance(encs, dict):
            continue
        for val in encs.values():
            if isinstance(val, dict) and val.get("grid_thw") is not None:
                grid = val["grid_thw"]
                if grid.numel() > 0:
                    total += int(grid.prod(dim=-1).sum().item())
    return total


def _slice_winplan_modality_inputs(
    all_batches: list[dict], modality_key: str, plan: WindowShardPlan, slot: int
) -> Optional[dict]:
    """Build this stage's WindowShardPlan ``modality_inputs`` from replica batches."""
    if plan.slot_rows[slot] == 0:
        return None

    enc_key: Optional[str] = None
    patch_key: Optional[str] = None
    extra_fields: dict[str, Any] = {}
    pv_by_mb: list[Optional[torch.Tensor]] = []
    grid_by_mb: list[Optional[torch.Tensor]] = []

    for batch in all_batches:
        found = _find_patch_packed_entry(batch.get("modality_inputs"), modality_key)
        if found is None:
            pv_by_mb.append(None)
            grid_by_mb.append(None)
            continue
        ek, enc_dict = found
        grid = enc_dict["grid_thw"]
        total_p = int(grid.prod(dim=-1).sum().item()) if grid.numel() > 0 else 0
        pk = _patch_tensor_key(enc_dict, total_p)
        if enc_key is None:
            enc_key = ek
        if patch_key is None and pk is not None:
            patch_key = pk
        if not extra_fields:
            for k, v in enc_dict.items():
                if k not in ("grid_thw", pk):
                    extra_fields[k] = v
        pv_by_mb.append(enc_dict[pk] if pk is not None else None)
        grid_by_mb.append(grid)

    if enc_key is None or patch_key is None:
        return None

    pv_slot, grid_slot = slice_visual_tensors_for_slot(pv_by_mb, grid_by_mb, plan, slot)
    enc_slot = dict(extra_fields)
    enc_slot[patch_key] = pv_slot
    enc_slot["grid_thw"] = grid_slot
    return {modality_key: {enc_key: enc_slot}}


def _slice_image_range_modality_inputs(
    mod_inputs: dict, modality_key: str, img_lo: int, img_hi: int
) -> tuple[dict, int, int]:
    """Slice contiguous images ``[img_lo, img_hi)`` from patch-packed ``mod_inputs``.

    Returns ``(sub_modality_inputs, patch_lo, patch_hi)``.
    """
    found = _find_patch_packed_entry(mod_inputs, modality_key)
    if found is None:
        raise RuntimeError(f"Expected patch-packed modality_inputs[{modality_key!r}] with grid_thw")
    enc_key, enc_dict = found
    grid = enc_dict["grid_thw"]
    per_img = grid.prod(dim=-1).tolist()
    offs = [0]
    for p_cnt in per_img:
        offs.append(offs[-1] + int(p_cnt))
    p_lo, p_hi = offs[img_lo], offs[img_hi]
    total_p = offs[-1]
    sub_dict: dict[str, Any] = {}
    for k, val in enc_dict.items():
        if k == "grid_thw":
            sub_dict[k] = val[img_lo:img_hi].contiguous()
        elif torch.is_tensor(val) and val.ndim >= 1 and val.shape[0] == total_p:
            sub_dict[k] = val[p_lo:p_hi].contiguous()
        else:
            sub_dict[k] = val
    return {modality_key: {enc_key: sub_dict}}, p_lo, p_hi


def encode_chunked(
    mimo_model: Any,
    mod_inputs: dict,
    modality_key: str,
    input_ids: Any,
    kc: int,
    *,
    offloader: Any = None,
    mb: int = 0,
    is_phase2: bool = False,
) -> tuple[dict, list[dict], list[int]]:
    """Encode one owned microbatch as ``kc`` independent autograd graphs over contiguous images."""
    found = _find_patch_packed_entry(mod_inputs, modality_key)
    if found is None:
        raise RuntimeError(f"Chunked encoding requires patch-packed grid_thw for {modality_key!r}")
    _enc_key, enc_dict = found
    n_img = int(enc_dict["grid_thw"].shape[0])
    cuts = [round(i * n_img / kc) for i in range(kc + 1)]
    parts: list[dict] = []
    chunk_idx = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            continue
        sub_mi, _p_lo, _p_hi = _slice_image_range_modality_inputs(mod_inputs, modality_key, a, b)
        ctx = (
            offloader.capture(mb, chunk_idx, is_phase2=is_phase2)
            if offloader is not None
            else nullcontext()
        )
        with ctx:
            parts.append(mimo_model.encode_and_communicate(sub_mi, input_ids=input_ids))
        chunk_idx += 1
    outs = {k: torch.cat([p_[k] for p_ in parts], dim=0) for k in parts[0]}
    k0 = next(iter(parts[0]))
    roffs = [0]
    for p_ in parts:
        roffs.append(roffs[-1] + int(p_[k0].shape[0]))
    return outs, parts, roffs


def _resolve_embedding_dtype(mimo_model: Any, cfg: BubbleEngineConfig) -> torch.dtype:
    """Infer the visual embedding tensor dtype from config or language model config."""
    if cfg.embedding_dtype is not None:
        return cfg.embedding_dtype
    lm_cfg = mimo_model.language_model.config
    if getattr(lm_cfg, "bf16", False):
        return torch.bfloat16
    if getattr(lm_cfg, "fp16", False):
        return torch.float16
    return getattr(lm_cfg, "params_dtype", None) or torch.float32


def _encoder_has_trainable_params(mimo_model: Any, modality_key: str) -> bool:
    """Return True iff the modality submodule for ``modality_key`` has any trainable parameter."""
    sub = (
        mimo_model.modality_submodules[modality_key]
        if modality_key in mimo_model.modality_submodules
        else None
    )
    if sub is None:
        return False
    return any(p.requires_grad for p in sub.parameters())


def _extract_replica_scaling(
    encoder_grid: Optional[Any], llm_grid: Optional[Any]
) -> tuple[Optional[dist.ProcessGroup], int]:
    """Compute ``(dest_cp_group, replica_enc_dup)`` for exact heterogeneous-DP/TP/CP parity.

    When multiple PP chains share one LLM DP replica (``llm_tp * llm_cp > enc_tp``),
    each chain independently executes the replica's ``StepSchedule``. Dividing the
    visual gradient by ``replica_enc_dup = (llm_tp * llm_cp) // enc_tp`` ensures
    encoder DDP reduction across all encoder DP ranks yields the exact single-replica
    gradient sum (matching :class:`ColocatedBridgeCommunicator`).
    """
    if llm_grid is None:
        return None, 1
    llm_tp = llm_grid.get_pg("tp").size() if "tp" in llm_grid.dim_names else 1
    llm_cp = llm_grid.get_pg("cp").size() if "cp" in llm_grid.dim_names else 1
    llm_pp = llm_grid.get_pg("pp").size() if "pp" in llm_grid.dim_names else 1
    llm_dp = llm_grid.get_pg("dp").size() if "dp" in llm_grid.dim_names else 1
    dest_cp_pg = llm_grid.get_pg("cp") if llm_cp > 1 else None

    if encoder_grid is None:
        return dest_cp_pg, llm_tp * llm_cp

    enc_tp = encoder_grid.get_pg("tp").size() if "tp" in encoder_grid.dim_names else 1
    enc_dp = encoder_grid.get_pg("dp").size() if "dp" in encoder_grid.dim_names else 1
    if "cp" in encoder_grid.dim_names and encoder_grid.get_pg("cp").size() != 1:
        raise ValueError(
            f"BubbleScheduleEngine requires encoder CP == 1, got {encoder_grid.get_pg('cp').size()}"
        )
    if "pp" in encoder_grid.dim_names and encoder_grid.get_pg("pp").size() != 1:
        raise ValueError(
            f"BubbleScheduleEngine requires encoder PP == 1, got {encoder_grid.get_pg('pp').size()}"
        )
    if (llm_tp * llm_cp) % enc_tp != 0:
        raise ValueError(
            f"BubbleScheduleEngine requires (llm_tp * llm_cp) divisible by enc_tp: "
            f"llm_tp={llm_tp}, llm_cp={llm_cp}, enc_tp={enc_tp}"
        )
    expected_enc_dp = llm_dp * llm_pp * ((llm_tp * llm_cp) // enc_tp)
    if enc_dp != expected_enc_dp:
        raise ValueError(
            f"BubbleScheduleEngine requires enc_dp={expected_enc_dp} "
            f"(llm_dp={llm_dp} * llm_pp={llm_pp} * (llm_tp*llm_cp//enc_tp)), got enc_dp={enc_dp}"
        )
    if enc_tp > 1:
        enc_tp_ranks = set(dist.get_process_group_ranks(encoder_grid.get_pg("tp")))
        llm_pp_ranks = set(dist.get_process_group_ranks(llm_grid.get_pg("pp")))
        if len(enc_tp_ranks & llm_pp_ranks) != 1:
            raise ValueError(
                "BubbleScheduleEngine requires each encoder TP group to reside within "
                "a single LLM PP stage."
            )
    return dest_cp_pg, (llm_tp * llm_cp) // enc_tp


@contextmanager
def _hold_encoder_no_sync(mimo_model: Any):
    """Temporarily disable encoder DDP bucket auto-reduction during bubble/Phase-3 backwards.

    Saves and restores each bucket group's ``is_last_microbatch`` flag so dynamic
    per-stage backward counts never trigger premature ``start_grad_sync`` or corrupt
    ``golden_per_param_grad_ready_counts`` under ``overlap_grad_reduce=True``.
    """
    saved: list[tuple[Any, bool]] = []
    for sub in mimo_model.modality_submodules.values():
        if sub is None:
            continue
        bgs = list(getattr(sub, "bucket_groups", ())) + list(
            getattr(sub, "expert_parallel_bucket_groups", ())
        )
        for bg in bgs:
            saved.append((bg, bg.is_last_microbatch))
            bg.is_last_microbatch = False
    try:
        yield
    finally:
        for bg, prev in saved:
            bg.is_last_microbatch = prev


def _start_pending_encoder_grad_sync(mimo_model: Any, force_all_reduce: bool = False) -> None:
    """Dispatch async grad sync for encoder DDP bucket groups before finalize_mimo_grads."""
    for sub in mimo_model.modality_submodules.values():
        if sub is None:
            continue
        ddp_cfg = getattr(sub, "ddp_config", None)
        if ddp_cfg is None or not getattr(ddp_cfg, "overlap_grad_reduce", False):
            continue
        for bg in list(getattr(sub, "bucket_groups", ())) + list(
            getattr(sub, "expert_parallel_bucket_groups", ())
        ):
            if bg.grad_reduce_handle is None and not bg.grad_reduce_finished:
                bg.start_grad_sync(force_all_reduce=force_all_reduce)


def _has_active_encoder_dropout(mimo_model: Any, encoder_key: str) -> bool:
    """Return True if the trainable encoder submodule has active stochastic dropout."""
    subs = getattr(mimo_model, "modality_submodules", None)
    if not subs:
        return False
    sub = subs[encoder_key] if encoder_key in subs else None
    if sub is None:
        return False
    inner = getattr(sub, "module", sub)
    if not isinstance(inner, torch.nn.Module):
        return False
    for mod in inner.modules():
        if not getattr(mod, "training", False):
            continue
        if isinstance(mod, torch.nn.modules.dropout._DropoutNd) and float(mod.p) > 0.0:
            return True
        if "dropout" in type(mod).__name__.lower() and float(getattr(mod, "p", 0.0)) > 0.0:
            return True
    return False


def _get_loaded_mcore_rng_tracker() -> Optional[Any]:
    """Return Megatron-Core's CUDA RNG tracker when its module is loaded."""
    tp_rng = sys.modules.get("megatron.core.tensor_parallel.random")
    if tp_rng is None:
        return None
    return tp_rng.get_cuda_rng_tracker()


def _clone_tracker_state(val: Any) -> Any:
    """Clone a Megatron RNG tracker entry (Tensor or graph-safe Generator)."""
    if isinstance(val, torch.Generator):
        return val.clone_state()
    return val.clone()


def _capture_rng_state(device: Optional[torch.device]) -> dict[str, Any]:
    """Snapshot CPU, CUDA, and Megatron CUDA RNG tracker states."""
    state: dict[str, Any] = {"cpu": torch.random.get_rng_state().clone()}
    if device is not None and device.type != "cpu" and torch.cuda.is_available():
        state["accel"] = torch.cuda.get_rng_state(device).clone()
    tracker = _get_loaded_mcore_rng_tracker()
    if tracker is not None:
        tracker_states = tracker.get_states()
        if tracker_states:
            state["mcore_tracker"] = {k: _clone_tracker_state(v) for k, v in tracker_states.items()}
    return state


def _restore_rng_state(state: dict[str, Any], device: Optional[torch.device]) -> None:
    """Restore RNG snapshot captured by :func:`_capture_rng_state`."""
    torch.random.set_rng_state(state["cpu"])
    if (
        "accel" in state
        and device is not None
        and device.type != "cpu"
        and torch.cuda.is_available()
    ):
        torch.cuda.set_rng_state(state["accel"], device=device)
    if "mcore_tracker" in state:
        tracker = _get_loaded_mcore_rng_tracker()
        if tracker is None:
            raise RuntimeError(
                "Megatron RNG tracker state was captured but "
                "megatron.core.tensor_parallel.random is no longer loaded"
            )
        tracker.set_states({k: _clone_tracker_state(v) for k, v in state["mcore_tracker"].items()})


@contextmanager
def _fork_rng_seed(seed: int, device: Optional[torch.device]):
    """Run block under a deterministic seed and restore the caller RNG state on exit."""
    outer = _capture_rng_state(device)
    try:
        use_accel = device is not None and device.type != "cpu" and torch.cuda.is_available()
        if "mcore_tracker" in outer:
            tracker = _get_loaded_mcore_rng_tracker()
            if tracker is None:
                raise RuntimeError(
                    "Megatron RNG tracker state was captured but "
                    "megatron.core.tensor_parallel.random is no longer loaded"
                )
            seeded_states: dict[str, Any] = {}
            for idx, key_name in enumerate(sorted(outer["mcore_tracker"])):
                sub_seed = (seed + 9973 * (idx + 1)) & ((1 << 63) - 1)
                orig_entry = outer["mcore_tracker"][key_name]
                if isinstance(orig_entry, torch.Generator):
                    gen = orig_entry.clone_state()
                    gen.manual_seed(sub_seed)
                    seeded_states[key_name] = gen
                elif use_accel:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(sub_seed)
                        seeded_states[key_name] = torch.cuda.get_rng_state(device)
                else:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(sub_seed)
                    seeded_states[key_name] = gen.get_state()
            tracker.set_states(seeded_states)
        torch.random.default_generator.manual_seed(seed)
        if use_accel:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield
    finally:
        _restore_rng_state(outer, device)


class BubbleScheduleEngine:
    """Executes a per-step :class:`StepSchedule` inside Megatron-Core's 1F1B PP loop."""

    def __init__(
        self,
        cfg: Optional[BubbleEngineConfig] = None,
        planner: Optional[Callable[[list[dict], ReplicaTransport, int], StepSchedule]] = None,
        *,
        offloader: Any = None,
    ) -> None:
        self.cfg = cfg or BubbleEngineConfig()
        self._custom_planner = planner
        self._default_planners: dict[tuple[int, int], DecoupledWinPlanPlanner] = {}
        self.offloader = offloader

        self.transport: Optional[ReplicaTransport] = None
        self._transport_pp_group_id: Optional[int] = None
        self.step: int = 0
        self.last_step_timings: Optional[dict[str, list[float]]] = None

        # Per-step runtime state (reset cleanly at the end of every step)
        self.schedule: Optional[StepSchedule] = None
        self.tasks: dict[int, TaskRuntimeState] = {}
        self.deferred: dict[int, tuple[Any, Any]] = {}
        self.bwd_inputs: dict[int, tuple[Any, Any]] = {}
        self._p1_win_shard: Optional[dict] = None
        self._p3_win_shard: Optional[dict] = None
        self._p3_win_done: bool = True
        self.rows_store: dict[int, torch.Tensor] = {}
        self.keep: list[torch.Tensor] = []
        self.enc_outs: list[dict] = []
        self.lm_data: list[dict] = []
        self.rows: list[int] = []
        self.key: str = "images"
        self.emb_dtype: torch.dtype = torch.bfloat16
        self._encoder_trainable: bool = True
        self._dest_cp_pg: Optional[dist.ProcessGroup] = None
        self._replica_enc_dup: int = 1
        self._reduced_stage0_grads: dict[int, torch.Tensor] = {}
        self.model: Any = None
        self.timer: StepTimer = StepTimer(enabled=False)
        self.errors: list[str] = []
        self.forward_slot: str = "phase1"

        # Per-step P2P plans & counters
        self.emb_recv: dict[int, list[int]] = {}
        self.emb_send: dict[int, list[int]] = {}
        self.grad_recv: dict[int, list[int]] = {}
        self.grad_send: dict[int, list[int]] = {}
        self.b_down_s0: dict[int, list[tuple[int, str, int]]] = {}
        self.cd_hooks: dict[int, list[tuple[int, int]]] = {}
        self.n_b_recv: int = 0
        self.n_b_send: int = 0
        self.n_f_recv: int = 0
        self.n_f_send: int = 0
        self.n_cd: int = 0
        self.fwd_count: int = 0
        self.aw_done: bool = False

        self._extra_ops: list[Any] = []
        self._in_shape_comm: bool = False
        self._comm_ctx: list[dict[str, Any]] = []
        self._pending_b_sends: list[tuple[list[Any], list[torch.Tensor]]] = []
        self._b_send_stream: Optional[torch.cuda.Stream] = None
        self._decoupled_rng: dict[int, dict[str, Any]] = {}
        self._step_rng_seed: int = 0

    def _get_planner(
        self, P: int, m: int
    ) -> Callable[[list[dict], ReplicaTransport, int], StepSchedule]:
        if self._custom_planner is not None:
            return self._custom_planner
        key = (P, m)
        planner = self._default_planners.get(key)
        if planner is None:
            base = self.cfg.planner_config
            if base is not None:
                if base.stages == P and base.microbatches == m:
                    pcfg = base
                else:
                    pcfg = replace(
                        base,
                        stages=P,
                        microbatches=m,
                        min_b_hook=min(base.min_b_hook, P - 1),
                        pre_cap_ms=None if base.stages != P else base.pre_cap_ms,
                        aw0_cap_ms=None if base.stages != P else base.aw0_cap_ms,
                        bwd_cap_ms=None if base.stages != P else base.bwd_cap_ms,
                    )
            else:
                pcfg = DecoupledPlannerConfig(stages=P, microbatches=m, min_b_hook=P - 1)
            planner = DecoupledWinPlanPlanner(pcfg)
            self._default_planners[key] = planner
        return planner

    def _should_barrier(self, policy: str) -> bool:
        if policy == "always":
            return True
        if policy == "first_step":
            return self.step == 0
        return False

    def _check_global(self, err: list[str], where: str, policy: str) -> None:
        if not self._should_barrier(policy):
            if err:
                raise RuntimeError(
                    f"BubbleScheduleEngine error at {where} (local check): {err[:4]}"
                )
            return
        assert self.transport is not None
        flag = torch.tensor([1.0 if err else 0.0], device=self.transport.dev)
        dist.all_reduce(flag)
        if flag.item() > 0:
            raise RuntimeError(f"BubbleScheduleEngine error at {where}: {err[:4]}")

    @contextmanager
    def _bypass_colocated_comms(self, mimo_model: Any):
        """Temporarily bypass ``MimoModel._apply_colocated_comms`` during local encoding."""
        prev = getattr(mimo_model, "__dict__", {}).get("_apply_colocated_comms", None)
        mimo_model._apply_colocated_comms = lambda emb, input_ids=None: emb
        try:
            yield
        finally:
            if prev is None:
                del mimo_model._apply_colocated_comms
            else:
                mimo_model._apply_colocated_comms = prev

    def _stage0_grad(self, mb: int) -> torch.Tensor:
        """Return stage-0 visual gradient for ``mb``, CP-reduced and scaled for encoder DP."""
        cached = self._reduced_stage0_grads.get(mb)
        if cached is not None:
            return cached
        leaf = self.lm_data[mb]["encoder_embeddings"][self.key]
        g = leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)
        g = g.contiguous()
        if self._dest_cp_pg is not None:
            g = g.clone()
            dist.all_reduce(g, group=self._dest_cp_pg)
        if self._replica_enc_dup > 1:
            g = g * (1.0 / float(self._replica_enc_dup))
        self._reduced_stage0_grads[mb] = g
        return g

    def _decoupled_mb_seed(self, mb: int) -> int:
        return ((self._step_rng_seed ^ 0x517CC1B727220A95) + 1000003 * (mb + 1)) & ((1 << 63) - 1)

    def _sync_step_rng_seed(self, tr: ReplicaTransport) -> None:
        """Synchronize a per-step 64-bit RNG seed across PP stages in the replica."""
        self._decoupled_rng.clear()
        seed_val = int(torch.randint(0, (1 << 62) - 1, (1,)).item())
        pp_group = getattr(tr, "pp_group", None)
        if dist.is_initialized() and pp_group is not None and getattr(tr, "P", 1) > 1:
            t = torch.tensor([seed_val], dtype=torch.int64, device=tr.dev)
            dist.broadcast(t, src=tr.ranks[0], group=pp_group)
            seed_val = int(t.item())
        self._step_rng_seed = seed_val

    @contextmanager
    def _decoupled_fwd_rng_ctx(self, mb: int, sp: Any):
        """Capture or seed RNG state for a decoupled no_grad forward pass."""
        tr = self.transport
        dev = tr.dev if tr is not None else None
        if not (sp.is_decoupled_bwd and self._encoder_trainable and sp.chunks == 1):
            yield
            return
        if sp.effective_bwd_owner == sp.owner:
            self._decoupled_rng[mb] = _capture_rng_state(dev)
            yield
        else:
            with _fork_rng_seed(self._decoupled_mb_seed(mb), dev):
                yield

    @contextmanager
    def _decoupled_bwd_rng_ctx(self, mb: int, sp: Any):
        """Replay the exact forward RNG state during decoupled backward recompute."""
        tr = self.transport
        dev = tr.dev if tr is not None else None
        saved = self._decoupled_rng.pop(mb, None)
        if saved is not None:
            outer = _capture_rng_state(dev)
            try:
                _restore_rng_state(saved, dev)
                yield
            finally:
                _restore_rng_state(outer, dev)
            return
        if sp.effective_bwd_owner != sp.owner:
            with _fork_rng_seed(self._decoupled_mb_seed(mb), dev):
                yield
            return
        yield

    def _encode_winplan_forward(
        self, mimo_model: Any, mod_inputs: dict, stage: int
    ) -> torch.Tensor:
        """Run no-grad Phase-1 WindowShardPlan forward (optionally sub-chunked by patch cap)."""
        rf = torch.profiler.record_function
        max_p = self.cfg.max_p1_win_patches
        total_p = _modality_total_patches(mod_inputs)
        found = _find_patch_packed_entry(mod_inputs, self.key)
        if max_p > 0 and total_p > max_p and found is not None:
            _ek, enc_dict = found
            g_rows = enc_dict["grid_thw"].tolist()
            x_parts: list[torch.Tensor] = []
            i = 0
            with rf(f"mimo_bubble/enc_p1_win_s{stage}"), torch.no_grad():
                while i < len(g_rows):
                    j_end = i
                    acc_p = 0
                    while j_end < len(g_rows):
                        t_e, h_e, w_e = (
                            int(g_rows[j_end][0]),
                            int(g_rows[j_end][1]),
                            int(g_rows[j_end][2]),
                        )
                        ep = t_e * h_e * w_e
                        if j_end > i and acc_p + ep > max_p:
                            break
                        acc_p += ep
                        j_end += 1
                    sub_mi, _p_lo, _p_hi = _slice_image_range_modality_inputs(
                        mod_inputs, self.key, i, j_end
                    )
                    out_sub = mimo_model.encode_and_communicate(sub_mi, input_ids=None)
                    x_parts.append(out_sub[self.key].detach())
                    i = j_end
            return torch.cat(x_parts, dim=0)
        with rf(f"mimo_bubble/enc_p1_win_s{stage}"), torch.no_grad():
            out_wp = mimo_model.encode_and_communicate(mod_inputs, input_ids=None)
        return out_wp[self.key].detach()

    # ── Phase 1: plan step, encode phase1 work, gather rows to stage 0 ────

    def _encode_phase1(
        self, mimo_model: Any, all_batches: list[dict], encoder_name: str
    ) -> tuple[list[dict], list[dict]]:
        rf = torch.profiler.record_function
        tr = self.transport
        assert tr is not None
        s, m = tr.stage, len(all_batches)
        step_num = self.step + 1

        # 1. Build and validate unified StepSchedule
        planner = self._get_planner(tr.P, m)
        sched = planner(all_batches, tr, step_num)
        validate_schedule(sched)
        self.schedule = sched
        self._sync_step_rng_seed(tr)

        if self.offloader is not None and hasattr(self.offloader, "configure_step_schedule"):
            self.offloader.configure_step_schedule(sched, s)

        self.model = mimo_model
        self.emb_dtype = _resolve_embedding_dtype(mimo_model, self.cfg)
        self.timer = StepTimer(enabled=self.cfg.record_timing)
        self.deferred = {}
        self.bwd_inputs = {}
        self.rows_store = {}
        self.keep = []
        self._reduced_stage0_grads = {}
        self._pending_b_sends = []
        self.n_b_recv = self.n_b_send = self.n_f_recv = self.n_f_send = self.n_cd = 0
        self.fwd_count = 0
        self.aw_done = False

        # Identify visual modality key and per-microbatch row counts
        err = list(self.errors)
        self.errors.clear()
        rows: list[int] = []
        keys: list[list[str]] = []
        packed_rows = sched.metadata.get("packed_rows")
        for j, batch in enumerate(all_batches):
            ids = batch.get("input_ids")
            mods = [k for k in (batch.get("modality_inputs") or {}) if k in tr.special_tokens]
            if not mods and encoder_name in tr.special_tokens:
                mods = [encoder_name]
            keys.append(mods)
            if packed_rows is not None and not sched.spec_of(j).empty:
                r_count = int(packed_rows[j])
                if self.step == 0 and ids is not None and mods:
                    actual_r = int((ids == tr.special_tokens[mods[0]]).sum().item())
                    if actual_r != r_count:
                        err.append(
                            f"mb {j}: input_ids visual tokens {actual_r} != planner rows {r_count}"
                        )
                rows.append(r_count)
            elif mods and ids is not None:
                rows.append(int((ids == tr.special_tokens[mods[0]]).sum().item()))
            else:
                rows.append(0)
        if any(len(k) != 1 for k in keys):
            err.append(f"Expected 1 visual modality per mb, got {keys[:3]}")
        self._check_global(err, "fetch", self.cfg.global_fetch_barrier)

        key = keys[0][0]
        self.key = key
        self.rows = rows
        self._encoder_trainable = _encoder_has_trainable_params(mimo_model, key)

        # Build per-stage P2P plans (skip gradient plans when encoder is frozen)
        self.emb_recv, self.emb_send = sched.plan_emb_wave(s)
        if self._encoder_trainable:
            self.grad_recv, self.grad_send = sched.plan_grad_wave(s)
            self.b_down_s0 = sched.plan_b_down(0) if s == 0 else {}
            self.cd_hooks = sched.cd_hook_tasks(s)
        else:
            self.grad_recv, self.grad_send = {}, {}
            self.b_down_s0 = {}
            self.cd_hooks = {}
        self.tasks = {
            sp.mb: TaskRuntimeState(ledger=ChunkLedger(sp.chunks))
            for sp in sched.specs
            if not sp.empty
        }

        # Resolve optional pre-sliced shards OR automatically slice from replica inputs
        self._p1_win_shard = all_batches[0].pop(P1_WIN_SHARD_KEY, None) if all_batches else None
        self._p3_win_shard = all_batches[0].pop(P3_WIN_SHARD_KEY, None) if all_batches else None
        if (
            self._p1_win_shard is None
            and sched.phase1_winplan is not None
            and sched.phase1_winplan.slot_rows[s] > 0
        ):
            self._p1_win_shard = _slice_winplan_modality_inputs(
                all_batches, key, sched.phase1_winplan, s
            )
        if (
            self._encoder_trainable
            and self._p3_win_shard is None
            and sched.phase3_winplan is not None
            and sched.phase3_winplan.slot_rows[s] > 0
        ):
            self._p3_win_shard = _slice_winplan_modality_inputs(
                all_batches, key, sched.phase3_winplan, s
            )
        self._p3_win_done = (
            (not self._encoder_trainable)
            or sched.phase3_winplan is None
            or sched.phase3_winplan.slot_rows[s] == 0
        )

        if self._encoder_trainable and _has_active_encoder_dropout(mimo_model, encoder_name):
            has_multi_chunk_decoupled = any(
                (not sp.empty and sp.is_decoupled_bwd and sp.chunks > 1) for sp in sched.specs
            )
            if (
                sched.phase1_winplan is not None
                or sched.phase3_winplan is not None
                or has_multi_chunk_decoupled
            ):
                raise ValueError(
                    "Decoupled WinPlan or multi-chunk recompute does not preserve RNG "
                    "equivalence for trainable encoders with active dropout; disable "
                    "encoder dropout or use single-chunk non-WinPlan scheduling."
                )

        # Retain modality_inputs refs for decoupled backward mbs owned by this stage
        p1_wp_mbs = sched.p1_winplan_mbs
        p3_wp_mbs = sched.p3_winplan_mbs
        if self._encoder_trainable:
            for j, batch in enumerate(all_batches):
                sp = sched.spec_of(j)
                if sp.empty or j in p3_wp_mbs:
                    continue
                if sp.effective_bwd_owner == s and sp.is_decoupled_bwd:
                    bwd_mi = batch.pop(DECOUPLED_BWD_INPUTS_KEY, None)
                    if bwd_mi is None:
                        bwd_mi = batch.get("modality_inputs")
                    self.bwd_inputs[j] = (bwd_mi, batch.get("input_ids"))
        else:
            for batch in all_batches:
                batch.pop(DECOUPLED_BWD_INPUTS_KEY, None)

        enc_outs: list[dict] = [{} for _ in range(m)]
        p1_win_local_out: Optional[torch.Tensor] = None

        with self._bypass_colocated_comms(mimo_model):
            if sched.phase1_winplan is not None:
                wp1 = sched.phase1_winplan
                my_rows = wp1.slot_rows[s]
                if my_rows > 0:
                    p1_mi = self._p1_win_shard
                    self._p1_win_shard = None
                    if p1_mi is None:
                        err.append(f"phase1_winplan stage {s}: missing shard for {my_rows} rows")
                    else:
                        self.timer.mark("enc")
                        x_wp = self._encode_winplan_forward(mimo_model, p1_mi, s)
                        self.timer.mark("enc_end")
                        if (
                            x_wp is None
                            or x_wp.ndim != 2
                            or tuple(x_wp.shape) != (my_rows, tr.hidden)
                            or x_wp.dtype != self.emb_dtype
                        ):
                            err.append(
                                f"phase1_winplan stage {s}: bad output shape/dtype "
                                f"{None if x_wp is None else (tuple(x_wp.shape), x_wp.dtype)} "
                                f"!= (({my_rows}, {tr.hidden}), {self.emb_dtype})"
                            )
                        else:
                            p1_win_local_out = x_wp.detach()
                        del p1_mi
                # Defer Phase-2 forward mbs owned by this stage
                for j, batch in enumerate(all_batches):
                    sp = sched.spec_of(j)
                    if sp.empty or sp.owner != s or not sp.is_phase2_forward:
                        continue
                    self.deferred[j] = (batch.get("modality_inputs"), batch.get("input_ids"))
            else:
                for j, batch in enumerate(all_batches):
                    sp = sched.spec_of(j)
                    if sp.empty or sp.owner != s:
                        continue
                    if sp.is_phase2_forward:
                        self.deferred[j] = (batch.get("modality_inputs"), batch.get("input_ids"))
                        continue
                    self.timer.mark("enc")
                    mi_j = batch.get("modality_inputs")
                    if sp.is_decoupled_bwd or not self._encoder_trainable:
                        with (
                            rf(f"mimo_bubble/enc_p1_ng_mb{j}"),
                            torch.no_grad(),
                            self._decoupled_fwd_rng_ctx(j, sp),
                        ):
                            out = mimo_model.encode_and_communicate(
                                mi_j, input_ids=batch.get("input_ids")
                            )
                    elif sp.chunks > 1:
                        with rf(f"mimo_bubble/enc_p1_chunked_mb{j}"):
                            out, parts, offs = encode_chunked(
                                mimo_model,
                                mi_j,
                                key,
                                batch.get("input_ids"),
                                sp.chunks,
                                offloader=self.offloader,
                                mb=j,
                                is_phase2=False,
                            )
                        self.tasks[j].parts = parts
                        self.tasks[j].offsets = offs
                    else:
                        ctx_off = (
                            self.offloader.capture(j, 0, is_phase2=False)
                            if (self.offloader is not None and not sp.keep_activations_on_device)
                            else nullcontext()
                        )
                        with rf(f"mimo_bubble/enc_p1_mb{j}"), ctx_off:
                            out = mimo_model.encode_and_communicate(
                                mi_j, input_ids=batch.get("input_ids")
                            )
                        self.tasks[j].parts = [out]
                        self.tasks[j].offsets = [0, rows[j]]
                    self.timer.mark("enc_end")
                    enc_outs[j] = out

        if sched.phase1_winplan is None:
            for j in range(m):
                sp = sched.spec_of(j)
                if sp.empty or sp.owner != s or sp.is_phase2_forward:
                    continue
                x = enc_outs[j].get(key)
                if (
                    x is None
                    or x.ndim != 2
                    or tuple(x.shape) != (rows[j], tr.hidden)
                    or x.dtype != self.emb_dtype
                ):
                    err.append(
                        f"mb {j}: bad owner output shape/dtype "
                        f"{None if x is None else (tuple(x.shape), x.dtype)} "
                        f"!= (({rows[j]}, {tr.hidden}), {self.emb_dtype})"
                    )
        self._check_global(err, "encode", self.cfg.global_encode_barrier)

        # Phase-1 rows -> stage 0 via dedicated g_up
        self.timer.mark("xfer_up")
        recv: dict[int, torch.Tensor] = {}
        if sched.phase1_winplan is not None:
            wp1 = sched.phase1_winplan
            ops, recv_slots, keep = [], {}, []
            for peer, kind, nrows in sched.plan_up_winplan(s):
                if kind == "recv":
                    recv_slots[peer] = torch.empty(
                        (nrows, tr.hidden), dtype=self.emb_dtype, device=tr.dev
                    )
                    ops.append(
                        dist.P2POp(dist.irecv, recv_slots[peer], tr.ranks[peer], group=tr.g_up)
                    )
                else:
                    assert p1_win_local_out is not None
                    t = p1_win_local_out.contiguous()
                    keep.append(t)
                    ops.append(dist.P2POp(dist.isend, t, tr.ranks[peer], group=tr.g_up))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            if s == 0:
                slot_tensors = []
                for st_idx in range(tr.P):
                    if wp1.slot_rows[st_idx] == 0:
                        continue
                    slot_tensors.append(p1_win_local_out if st_idx == 0 else recv_slots[st_idx])
                flat = (
                    torch.cat(slot_tensors, dim=0)
                    if slot_tensors
                    else torch.empty((0, tr.hidden), dtype=self.emb_dtype, device=tr.dev)
                )
                mb_offs = wp1.mb_row_offsets()
                for mb in wp1.mbs:
                    lo_r, hi_r = mb_offs[mb]
                    recv[mb] = flat[lo_r:hi_r].contiguous()
                    if tuple(recv[mb].shape) != (rows[mb], tr.hidden):
                        raise RuntimeError(
                            f"phase1_winplan stage 0 mb {mb}: sliced {tuple(recv[mb].shape)} "
                            f"!= ({rows[mb]}, {tr.hidden})"
                        )
            del p1_win_local_out
        else:
            ops, keep = [], []
            for peer, kind, j in sched.plan_up(s):
                if kind == "recv":
                    recv[j] = torch.empty((rows[j], tr.hidden), dtype=self.emb_dtype, device=tr.dev)
                    ops.append(dist.P2POp(dist.irecv, recv[j], tr.ranks[peer], group=tr.g_up))
                else:
                    t = enc_outs[j][key].detach().contiguous()
                    keep.append(t)
                    ops.append(dist.P2POp(dist.isend, t, tr.ranks[peer], group=tr.g_up))
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
        self.timer.mark("xfer_up_end")

        lm_data: list[dict] = []
        for j, batch in enumerate(all_batches):
            sp = sched.spec_of(j)
            if sp.empty or (s == 0 and sp.is_phase2_forward) or s != 0:
                emb: dict[str, torch.Tensor] = {}
            elif j in p1_wp_mbs:
                emb = {key: recv[j].detach().requires_grad_(self._encoder_trainable)}
            else:
                src = enc_outs[j][key] if sp.owner == 0 else recv[j]
                emb = {key: src.detach().requires_grad_(self._encoder_trainable)}
            lm_data.append(
                {
                    "encoder_embeddings": emb,
                    "input_ids": batch.get("input_ids"),
                    "labels": batch.get("labels"),
                    "loss_mask": batch.get("loss_mask"),
                    "position_ids": batch.get("position_ids"),
                    "attention_mask": batch.get("attention_mask"),
                    "packing_kwargs": batch.get("packing_kwargs"),
                    "cu_seqlens": batch.get("cu_seqlens"),
                    "cu_seqlens_padded": batch.get("cu_seqlens_padded"),
                    "max_seqlen": batch.get("max_seqlen"),
                }
            )
        self.enc_outs = enc_outs
        self.lm_data = lm_data
        return enc_outs, lm_data

    # ── Phase 2: bubble forward, row fill, piggyback P2P, cooldown hooks ──

    def _bubble_encode(self, j: int) -> None:
        rf = torch.profiler.record_function
        tr, sched = self.transport, self.schedule
        assert tr is not None and sched is not None
        sp = sched.spec_of(j)
        mi, ids = self.deferred.pop(j)
        model = self.model
        self.timer.mark("benc")
        with self._bypass_colocated_comms(model):
            if sp.is_decoupled_bwd or not self._encoder_trainable:
                if (
                    sp.is_decoupled_bwd
                    and self._encoder_trainable
                    and sp.chunks > 1
                    and _has_active_encoder_dropout(model, self.key)
                ):
                    raise ValueError(
                        "Decoupled multi-chunk recompute does not preserve RNG "
                        "equivalence for trainable encoders with active dropout."
                    )
                with (
                    rf(f"mimo_bubble/bubble_enc_ng_mb{j}"),
                    torch.no_grad(),
                    self._decoupled_fwd_rng_ctx(j, sp),
                ):
                    out = model.encode_and_communicate(mi, input_ids=ids)
            elif sp.chunks > 1:
                with rf(f"mimo_bubble/bubble_enc_chunked_mb{j}"):
                    out, parts, offs = encode_chunked(
                        model,
                        mi,
                        self.key,
                        ids,
                        sp.chunks,
                        offloader=self.offloader,
                        mb=j,
                        is_phase2=True,
                    )
                self.tasks[j].parts = parts
                self.tasks[j].offsets = offs
            else:
                ctx_off = (
                    self.offloader.capture(j, 0, is_phase2=True)
                    if self.offloader is not None
                    else nullcontext()
                )
                with rf(f"mimo_bubble/bubble_enc_mb{j}"), ctx_off:
                    out = model.encode_and_communicate(mi, input_ids=ids)
                self.tasks[j].parts = [out]
                self.tasks[j].offsets = [0, self.rows[j]]
        self.timer.mark("benc_end")
        x = out.get(self.key)
        if x is None or tuple(x.shape) != (self.rows[j], tr.hidden) or x.dtype != self.emb_dtype:
            raise RuntimeError(
                f"Bubble encode mb {j} produced unexpected shape/dtype "
                f"{None if x is None else (tuple(x.shape), x.dtype)} "
                f"!= (({self.rows[j]}, {tr.hidden}), {self.emb_dtype})"
            )
        self.enc_outs[j] = out
        if tr.stage == 0:
            self.rows_store[j] = x.detach()

    def _fill_rows(self, cached: dict) -> None:
        j = self.fwd_count
        self.fwd_count += 1
        assert self.schedule is not None and self.transport is not None
        sp = self.schedule.spec_of(j)
        if self.transport.stage != 0 or not sp.is_phase2_forward:
            return
        t = self.rows_store.pop(j, None)
        if t is None:
            raise RuntimeError(f"Phase-2 visual rows for mb {j} missing on stage 0 at F({j}, 0)")
        cached["encoder_embeddings"][self.key] = t.detach().requires_grad_(self._encoder_trainable)

    def _run_chunk_backward(self, j: int, chunk: int, label: str) -> None:
        rf = torch.profiler.record_function
        if self.offloader is not None and hasattr(self.offloader, "ensure_ready_for_backward"):
            self.offloader.ensure_ready_for_backward()
        assert self.schedule is not None and self.transport is not None
        st = self.tasks[j]
        sp = self.schedule.spec_of(j)
        if st.grad is None or chunk not in st.ledger.remaining():
            raise RuntimeError(f"Chunk backward mb {j} c{chunk} missing grad or already complete")

        with _hold_encoder_no_sync(self.model):
            if sp.is_decoupled_bwd:
                if sp.chunks == 1:
                    if chunk != 0:
                        raise RuntimeError(f"Decoupled backward mb {j} chunks=1 got chunk={chunk}")
                    mi_pair = self.bwd_inputs.pop(j, None)
                    if mi_pair is None:
                        raise RuntimeError(
                            f"Decoupled backward mb {j} missing bwd_inputs "
                            f"on stage {self.transport.stage}"
                        )
                    mi, ids = mi_pair
                    with (
                        self._bypass_colocated_comms(self.model),
                        rf(label),
                        self._decoupled_bwd_rng_ctx(j, sp),
                    ):
                        out = self.model.encode_and_communicate(mi, input_ids=ids)
                        torch.autograd.backward(out[self.key], grad_tensors=st.grad)
                        del out
                    st.ledger.complete(chunk)
                    st.grad = None
                    return

                mi_pair = self.bwd_inputs.get(j)
                if mi_pair is None:
                    raise RuntimeError(
                        f"Decoupled multi-chunk backward mb {j} c{chunk} missing bwd_inputs "
                        f"on stage {self.transport.stage}"
                    )
                mi, ids = mi_pair
                found = _find_patch_packed_entry(mi, self.key)
                if found is None:
                    raise RuntimeError(f"Decoupled multi-chunk backward mb {j} requires grid_thw")
                _ek, enc_dict = found
                n_img = int(enc_dict["grid_thw"].shape[0])
                if sp.chunk_cuts is not None:
                    img_lo, img_hi = sp.chunk_cuts[chunk], sp.chunk_cuts[chunk + 1]
                else:
                    img_lo = round(chunk * n_img / sp.chunks)
                    img_hi = round((chunk + 1) * n_img / sp.chunks)
                sub_mi, p_lo, p_hi = _slice_image_range_modality_inputs(
                    mi, self.key, img_lo, img_hi
                )
                merge_area = self.cfg.spatial_merge_size * self.cfg.spatial_merge_size
                r_lo, r_hi = p_lo // merge_area, p_hi // merge_area
                g_slice = st.grad[r_lo:r_hi].contiguous()
                with self._bypass_colocated_comms(self.model), rf(label):
                    out = self.model.encode_and_communicate(sub_mi, input_ids=ids)
                    x_sub = out[self.key]
                    if tuple(x_sub.shape) != tuple(g_slice.shape):
                        raise RuntimeError(
                            f"Decoupled chunk mb {j} c{chunk} out {tuple(x_sub.shape)} "
                            f"!= grad {tuple(g_slice.shape)}"
                        )
                    torch.autograd.backward(x_sub, grad_tensors=g_slice)
                    del out, x_sub
                st.ledger.complete(chunk)
                if not st.ledger.remaining():
                    self.bwd_inputs.pop(j, None)
                    st.grad = None
                return

            assert st.parts is not None and st.offsets is not None
            part = st.parts[chunk]
            offs = st.offsets
            g_slice = (
                st.grad
                if (len(st.parts) == 1 and offs[0] == 0 and offs[1] == st.grad.shape[0])
                else st.grad[offs[chunk] : offs[chunk + 1]].contiguous()
            )
            with rf(label):
                torch.autograd.backward(part[self.key], grad_tensors=g_slice)
            st.ledger.complete(chunk)
            st.parts[chunk] = None
            if self.offloader is not None and hasattr(self.offloader, "release_key"):
                self.offloader.release_key((j, chunk))
            if not st.ledger.remaining():
                st.grad = None

    def _stage0_b_send(self, hook: int) -> None:
        ops_spec = self.b_down_s0.get(hook, [])
        if not ops_spec:
            return
        tr = self.transport
        assert tr is not None
        ops, keep = [], []
        for owner, _kind, j in ops_spec:
            g = self._stage0_grad(j)
            keep.append(g)
            ops.append(dist.P2POp(dist.isend, g, tr.ranks[owner], group=tr.g_down))
            self.tasks[j].sent += 1
        self.timer.mark("b_send")
        with torch.profiler.record_function("mimo_bubble/b_send"):
            if self.cfg.async_b_send:
                if self._b_send_stream is None:
                    self._b_send_stream = torch.cuda.Stream()
                cur_stream = torch.cuda.current_stream()
                self._b_send_stream.wait_stream(cur_stream)
                for g in keep:
                    g.record_stream(self._b_send_stream)
                with torch.cuda.stream(self._b_send_stream):
                    reqs = dist.batch_isend_irecv(ops)
                self._pending_b_sends.append((reqs, keep))
            else:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
        self.timer.mark("b_send_end")

    def _drain_pending_b_sends(self) -> None:
        if not self._pending_b_sends:
            return
        with torch.profiler.record_function("mimo_bubble/b_send_drain"):
            for reqs, _keep in self._pending_b_sends:
                for req in reqs:
                    req.wait()
            if self._b_send_stream is not None:
                torch.cuda.current_stream().wait_stream(self._b_send_stream)
        self._pending_b_sends.clear()

    def _run_cd_hook(self, hook: int) -> None:
        tasks_at_hook = self.cd_hooks.get(hook, [])
        if not tasks_at_hook:
            return
        assert self.transport is not None
        s = self.transport.stage
        for j, chunk in tasks_at_hook:
            st = self.tasks[j]
            if s == 0 and st.ledger.received == 0:
                g = self._stage0_grad(j)
                st.ledger.receive()
                st.grad = g
            tag = (
                f"mimo_bubble/d0_bwd_mb{j}_c{chunk}"
                if s == 0
                else f"mimo_bubble/bd_bwd_mb{j}_c{chunk}"
            )
            self.timer.mark("cd_bwd")
            self._run_chunk_backward(j, chunk, tag)
            self.timer.mark("cd_bwd_end")

    def _owner_b_backward(self) -> None:
        if not self._encoder_trainable:
            return
        tr, sched = self.transport, self.schedule
        assert tr is not None and sched is not None
        s = tr.stage
        if s == 0:
            return
        groups = sched.plan_owner_b_groups(s)
        for _hook, items in groups:
            recvs: dict[int, torch.Tensor] = {}
            ops = []
            for j, needs_recv in items:
                if needs_recv:
                    recvs[j] = torch.empty(
                        (self.rows[j], tr.hidden), dtype=self.emb_dtype, device=tr.dev
                    )
                    ops.append(dist.P2POp(dist.irecv, recvs[j], tr.ranks[0], group=tr.g_down))
                else:
                    if self.tasks[j].ledger.received != 1:
                        raise RuntimeError(
                            f"Early gradient for mb {j} missing at owner_b on stage {s}"
                        )
            self.timer.mark("b_wait")
            if ops:
                for req in dist.batch_isend_irecv(ops):
                    req.wait()
            self.timer.mark("b_wait_end")
            for j, needs_recv in items:
                st = self.tasks[j]
                if needs_recv:
                    st.ledger.receive()
                    st.grad = recvs[j]
                self.timer.mark("b_bwd")
                sp = sched.spec_of(j)
                for c in st.ledger.remaining():
                    tag = (
                        f"mimo_bubble/owner_b_mb{j}"
                        if sp.chunks == 1
                        else f"mimo_bubble/bd_bwd_mb{j}_c{c}"
                    )
                    self._run_chunk_backward(j, c, tag)
                st.ledger.finish()
                self.timer.mark("b_bwd_end")

    def _p3_backward(self) -> None:
        if not self._encoder_trainable:
            self.lm_data.clear()
            self.keep.clear()
            return
        tr, sched = self.transport, self.schedule
        assert tr is not None and sched is not None
        s = tr.stage
        if s == 0:
            self._drain_pending_b_sends()
        self.timer.mark("xfer_down")

        p3_wp_mbs = sched.p3_winplan_mbs
        gs: dict[int, torch.Tensor] = {}
        if s == 0:
            for sp in sched.specs:
                if sp.empty or sp.mb in p3_wp_mbs:
                    continue
                bown = sp.effective_bwd_owner
                if bown == 0 and sp.uses_p3_compute:
                    g = self._stage0_grad(sp.mb)
                    st = self.tasks[sp.mb]
                    if st.ledger.received == 0:
                        st.ledger.receive()
                        st.grad = g
                elif bown != 0 and sp.grad_delivery.kind == "p3":
                    gs[sp.mb] = self._stage0_grad(sp.mb)

        keep: list[torch.Tensor] = []
        recvs: dict[int, torch.Tensor] = {}
        for batch in sched.plan_p3(s):
            dops = []
            for peer, kind, j in batch:
                if kind == "send":
                    t = gs[j]
                    keep.append(t)
                    dops.append(dist.P2POp(dist.isend, t, tr.ranks[peer], group=tr.g_down))
                    self.tasks[j].sent += 1
                else:
                    recvs[j] = torch.empty(
                        (self.rows[j], tr.hidden), dtype=self.emb_dtype, device=tr.dev
                    )
                    dops.append(dist.P2POp(dist.irecv, recvs[j], tr.ranks[peer], group=tr.g_down))
            for req in dist.batch_isend_irecv(dops):
                req.wait()
        for j, g in recvs.items():
            st = self.tasks[j]
            st.ledger.receive()
            st.grad = g

        # Phase-3 WinPlan scatter over g_down
        p3_win_grad: Optional[torch.Tensor] = None
        wp3 = sched.phase3_winplan
        if wp3 is not None:
            dops, keep_wp = [], []
            if s == 0:
                mb_grads = [self._stage0_grad(mb) for mb in wp3.mbs]
                flat_g = (
                    torch.cat(mb_grads, dim=0)
                    if mb_grads
                    else torch.empty((0, tr.hidden), dtype=self.emb_dtype, device=tr.dev)
                )
                s_offs = wp3.slot_row_offsets()
                if wp3.slot_rows[0] > 0:
                    lo0, hi0 = s_offs[0]
                    p3_win_grad = flat_g[lo0:hi0].contiguous()
                for peer, _kind, nrows in sched.plan_p3_winplan(0):
                    lo_p, hi_p = s_offs[peer]
                    sl = flat_g[lo_p:hi_p].contiguous()
                    if sl.shape[0] != nrows:
                        raise RuntimeError(
                            f"p3_winplan stage 0 -> {peer}: rows {sl.shape[0]} != {nrows}"
                        )
                    keep_wp.append(sl)
                    dops.append(dist.P2POp(dist.isend, sl, tr.ranks[peer], group=tr.g_down))
            else:
                for peer, _kind, nrows in sched.plan_p3_winplan(s):
                    p3_win_grad = torch.empty(
                        (nrows, tr.hidden), dtype=self.emb_dtype, device=tr.dev
                    )
                    dops.append(
                        dist.P2POp(dist.irecv, p3_win_grad, tr.ranks[peer], group=tr.g_down)
                    )
            if dops:
                for req in dist.batch_isend_irecv(dops):
                    req.wait()
            del keep_wp
        del keep, gs
        self.lm_data.clear()
        self.keep.clear()
        self.timer.mark("xfer_down_end")

        for j in sched.p3_compute_mbs(s):
            st = self.tasks[j]
            self.timer.mark("bwd")
            for c in st.ledger.remaining():
                self._run_chunk_backward(j, c, f"mimo_bubble/p3_bwd_mb{j}")
            st.ledger.finish()
            self.timer.mark("bwd_end")

        if wp3 is not None and wp3.slot_rows[s] > 0:
            if p3_win_grad is None:
                raise RuntimeError(f"p3_winplan grad missing on stage {s}")
            if self.offloader is not None and hasattr(self.offloader, "ensure_ready_for_backward"):
                self.offloader.ensure_ready_for_backward()
            p3_mi = self._p3_win_shard
            self._p3_win_shard = None
            if p3_mi is None:
                raise RuntimeError(
                    f"p3_winplan shard missing on stage {s} for {wp3.slot_rows[s]} rows"
                )
            total_patches = _modality_total_patches(p3_mi)
            max_wp = self.cfg.max_p3_win_patches
            merge_area = self.cfg.spatial_merge_size * self.cfg.spatial_merge_size
            self.timer.mark("bwd")
            with _hold_encoder_no_sync(self.model), self._bypass_colocated_comms(self.model):
                found = _find_patch_packed_entry(p3_mi, self.key)
                if max_wp > 0 and total_patches > max_wp and found is not None:
                    _ek, enc_dict = found
                    g_rows = enc_dict["grid_thw"].tolist()
                    cur_r = 0
                    sub_idx = 0
                    i = 0
                    while i < len(g_rows):
                        j_end = i
                        acc_p = 0
                        while j_end < len(g_rows):
                            t_e, h_e, w_e = (
                                int(g_rows[j_end][0]),
                                int(g_rows[j_end][1]),
                                int(g_rows[j_end][2]),
                            )
                            ep = t_e * h_e * w_e
                            if j_end > i and acc_p + ep > max_wp:
                                break
                            acc_p += ep
                            j_end += 1
                        acc_r = acc_p // merge_area
                        sub_mi, _p_lo, _p_hi = _slice_image_range_modality_inputs(
                            p3_mi, self.key, i, j_end
                        )
                        sub_g = p3_win_grad[cur_r : cur_r + acc_r].contiguous()
                        with torch.profiler.record_function(f"mimo_bubble/p3_win_s{s}_c{sub_idx}"):
                            out_sub = self.model.encode_and_communicate(sub_mi, input_ids=None)
                            x_sub = out_sub[self.key]
                            if tuple(x_sub.shape) != tuple(sub_g.shape):
                                raise RuntimeError(
                                    f"p3_winplan chunk {sub_idx} stage {s}: "
                                    f"out {tuple(x_sub.shape)} != grad {tuple(sub_g.shape)}"
                                )
                            torch.autograd.backward(x_sub, grad_tensors=sub_g)
                            del out_sub, x_sub
                        cur_r += acc_r
                        sub_idx += 1
                        i = j_end
                else:
                    with torch.profiler.record_function(f"mimo_bubble/p3_win_bwd_s{s}"):
                        out_wp = self.model.encode_and_communicate(p3_mi, input_ids=None)
                        x_wp = out_wp[self.key]
                        if tuple(x_wp.shape) != tuple(p3_win_grad.shape):
                            raise RuntimeError(
                                f"p3_winplan stage {s}: out {tuple(x_wp.shape)} "
                                f"!= grad {tuple(p3_win_grad.shape)}"
                            )
                        torch.autograd.backward(x_wp, grad_tensors=p3_win_grad)
                        del out_wp, x_wp
            del p3_mi, p3_win_grad
            self._p3_win_done = True
            self.timer.mark("bwd_end")

    def _build_extras(self, comm: Any, ctx: dict[str, Any]) -> list[Any]:
        """Append embedding-wave (bwd P2P) and early-gradient-wave (fwd P2P) ops to native batch."""
        tr, sched = self.transport, self.schedule
        assert tr is not None and sched is not None
        s = tr.stage
        ops = []

        # 1. Embedding wave riding LLM backward P2P (high stage -> stage 0)
        if ctx.get("recv_next", False):
            n = self.n_b_recv
            self.n_b_recv += 1
            for j in self.emb_recv.get(n, ()):
                buf = torch.empty((self.rows[j], tr.hidden), dtype=self.emb_dtype, device=tr.dev)
                self.rows_store[j] = buf
                ops.append(dist.P2POp(dist.irecv, buf, comm.next_rank, comm.pp_group))
        if ctx.get("tensor_send_prev") is not None:
            n = self.n_b_send
            self.n_b_send += 1
            for j in self.emb_send.get(n, ()):
                sp = sched.spec_of(j)
                t = self.enc_outs[j][self.key].detach() if sp.owner == s else self.rows_store.pop(j)
                t = t.contiguous()
                self.keep.append(t)
                ops.append(dist.P2POp(dist.isend, t, comm.prev_rank, comm.pp_group))

        # 2. Early gradient wave riding LLM forward P2P (stage 0 -> high stage)
        if ctx.get("recv_prev", False):
            c = self.n_f_recv
            self.n_f_recv += 1
            for j in self.grad_recv.get(c, ()):
                buf = torch.empty((self.rows[j], tr.hidden), dtype=self.emb_dtype, device=tr.dev)
                self.tasks[j].relay = buf
                ops.append(dist.P2POp(dist.irecv, buf, comm.prev_rank, comm.pp_group))
                ctx.setdefault("bubble_grad_recvs", []).append(j)
        if ctx.get("tensor_send_next") is not None:
            c = self.n_f_send
            self.n_f_send += 1
            for j in self.grad_send.get(c, ()):
                st = self.tasks[j]
                if s == 0:
                    g = self._stage0_grad(j)
                    if tuple(g.shape) != (self.rows[j], tr.hidden):
                        raise RuntimeError(
                            f"Visual gradient for mb {j} has shape {tuple(g.shape)} "
                            f"!= ({self.rows[j]}, {tr.hidden}) at forward carrier F({c})"
                        )
                    st.sent += 1
                else:
                    if st.relay is None or st.relay_received != 1:
                        raise RuntimeError(f"Relay send precedes receive for mb {j} on stage {s}")
                    g = st.relay
                    st.relay_sent += 1
                self.keep.append(g)
                ops.append(dist.P2POp(dist.isend, g, comm.next_rank, comm.pp_group))
        return ops

    def _finish_step(self) -> None:
        tr, sched = self.transport, self.schedule
        assert tr is not None and sched is not None
        s = tr.stage
        if self._encoder_trainable:
            p3_wp_mbs = sched.p3_winplan_mbs
            for sp in sched.specs:
                if sp.empty:
                    continue
                st = self.tasks[sp.mb]
                bown = sp.effective_bwd_owner
                if sp.mb not in p3_wp_mbs and bown == s:
                    st.ledger.finish()
                if sp.grad_delivery.kind == "fwd_relay":
                    expected = (int(s == 0), int(1 <= s <= bown), int(1 <= s < bown))
                    actual = (st.sent, st.relay_received, st.relay_sent)
                    if actual != expected:
                        raise RuntimeError(
                            f"Relay accounting mismatch for mb {sp.mb} on stage {s}: "
                            f"{actual} != {expected}"
                        )
            if not self._p3_win_done:
                raise RuntimeError(f"p3_winplan backward was not executed on stage {s}")
        if self.deferred or self.bwd_inputs or (s != 0 and self.rows_store):
            raise RuntimeError(
                f"Unconsumed phase-2 work on stage {s}: deferred={list(self.deferred)} "
                f"bwd_inputs={list(self.bwd_inputs)} rows={list(self.rows_store)}"
            )

        self.step += 1
        self.last_step_timings = (
            self.timer.spans() if (self.timer and self.cfg.record_timing) else None
        )
        self.timer = StepTimer(enabled=False)
        self._decoupled_rng.clear()
        self.schedule = None
        self.enc_outs.clear()
        self.lm_data.clear()
        self.tasks.clear()
        self.rows_store.clear()
        self._reduced_stage0_grads.clear()
        self.keep.clear()

    @contextmanager
    def _scoped_p2p_hooks(self):
        """Temporarily wire P2PCommunicator hooks for Phase 2 and always restore on exit."""
        from megatron.core.pipeline_parallel import p2p_communication as pc
        from megatron.core.pipeline_parallel import schedules as sch

        engine = self
        orig_comm = pc.P2PCommunicator._communicate
        orig_comm_shapes = pc.P2PCommunicator._communicate_shapes
        orig_batched = pc._batched_p2p_ops
        orig_sfrb = pc.P2PCommunicator.send_forward_recv_backward
        orig_rb = pc.P2PCommunicator.recv_backward
        orig_bwd_step = sch.backward_step

        @functools.wraps(orig_comm_shapes)
        def comm_shapes_hook(comm_self, *args, **kwargs):
            engine._in_shape_comm = True
            try:
                return orig_comm_shapes(comm_self, *args, **kwargs)
            finally:
                engine._in_shape_comm = False

        @functools.wraps(orig_comm)
        def communicate_hook(comm_self, *args, **kwargs):
            if engine.schedule is None:
                return orig_comm(comm_self, *args, **kwargs)
            if args or not comm_self.config.batch_p2p_comm:
                raise RuntimeError(
                    "BubbleScheduleEngine requires batched P2P communication (batch_p2p_comm=True)"
                )
            ctx = dict(kwargs)
            engine._comm_ctx.append(ctx)
            engine._extra_ops = engine._build_extras(comm_self, ctx)
            try:
                if engine.cfg.sync_mode == "stream" and comm_self.config.batch_p2p_sync:
                    comm_self.config.batch_p2p_sync = False
                    try:
                        out = orig_comm(comm_self, **kwargs)
                    finally:
                        comm_self.config.batch_p2p_sync = True
                    torch.cuda.current_stream().synchronize()
                else:
                    out = orig_comm(comm_self, **kwargs)
                if engine._extra_ops:
                    raise RuntimeError("Extra bubble P2P ops were not consumed by _batched_p2p_ops")
                for j in ctx.get("bubble_grad_recvs", ()):
                    assert engine.schedule is not None and engine.transport is not None
                    sp = engine.schedule.spec_of(j)
                    st = engine.tasks[j]
                    st.relay_received += 1
                    if engine.transport.stage == sp.effective_bwd_owner:
                        st.ledger.receive()
                        st.grad = st.relay
                        st.relay = None
                return out
            finally:
                engine._extra_ops = []
                engine._comm_ctx.pop()

        def batched_p2p_ops_hook(
            *,
            tensor_send_prev,
            tensor_recv_prev,
            tensor_send_next,
            tensor_recv_next,
            group,
            prev_pipeline_rank,
            next_pipeline_rank,
        ):
            # Preserve exact upstream op ordering (forward before backward for PP=2 safety).
            ops = []
            if tensor_send_next is not None:
                ops.append(dist.P2POp(dist.isend, tensor_send_next, next_pipeline_rank, group))
            if tensor_recv_prev is not None:
                ops.append(dist.P2POp(dist.irecv, tensor_recv_prev, prev_pipeline_rank, group))
            if tensor_send_prev is not None:
                ops.append(dist.P2POp(dist.isend, tensor_send_prev, prev_pipeline_rank, group))
            if tensor_recv_next is not None:
                ops.append(dist.P2POp(dist.irecv, tensor_recv_next, next_pipeline_rank, group))
            if not engine._in_shape_comm and engine._extra_ops:
                ops.extend(engine._extra_ops)
                engine._extra_ops = []
            return dist.batch_isend_irecv(ops) if ops else []

        @functools.wraps(orig_sfrb)
        def sfrb_hook(comm_self, *args, **kwargs):
            if engine.schedule is not None and not engine.aw_done:
                assert engine.transport is not None
                engine.aw_done = True
                engine.forward_slot = "aw0"
                for j in engine.schedule.aw0_mbs(engine.transport.stage):
                    engine._bubble_encode(j)
                if engine.offloader is not None and hasattr(
                    engine.offloader, "offload_params_after_last_forward"
                ):
                    engine.offloader.offload_params_after_last_forward()
            return orig_sfrb(comm_self, *args, **kwargs)

        @functools.wraps(orig_rb)
        def recv_backward_hook(comm_self, *args, **kwargs):
            if engine.schedule is not None:
                assert engine.transport is not None
                hook = engine.n_cd
                if engine.transport.stage == 0:
                    engine._stage0_b_send(hook)
                engine._run_cd_hook(hook)
                out = orig_rb(comm_self, *args, **kwargs)
                engine.n_cd += 1
                if engine.transport.stage == 0 and engine.n_cd == engine.transport.P - 1:
                    engine._stage0_b_send(engine.transport.P - 1)
                return out
            return orig_rb(comm_self, *args, **kwargs)

        @functools.wraps(orig_bwd_step)
        def bwd_step_hook(*a, **k):
            if engine.offloader is not None and hasattr(engine.offloader, "on_llm_backward_call"):
                engine.offloader.on_llm_backward_call()
            return orig_bwd_step(*a, **k)

        pc.P2PCommunicator._communicate_shapes = comm_shapes_hook
        pc.P2PCommunicator._communicate = communicate_hook
        pc._batched_p2p_ops = batched_p2p_ops_hook
        pc.P2PCommunicator.send_forward_recv_backward = sfrb_hook
        pc.P2PCommunicator.recv_backward = recv_backward_hook
        if engine.offloader is not None:
            sch.backward_step = bwd_step_hook
        try:
            yield
        finally:
            pc.P2PCommunicator._communicate_shapes = orig_comm_shapes
            pc.P2PCommunicator._communicate = orig_comm
            pc._batched_p2p_ops = orig_batched
            pc.P2PCommunicator.send_forward_recv_backward = orig_sfrb
            pc.P2PCommunicator.recv_backward = orig_rb
            if engine.offloader is not None:
                sch.backward_step = orig_bwd_step

    def forward_backward_step(
        self,
        mimo_model: Any,
        data_iterator: Any,
        num_microbatches: int,
        *,
        encoder_grid: Optional[Any] = None,
        llm_grid: Any,
        encoder_name: str = "images",
        lm_forward_step: Optional[Callable[[dict, Any], Any]] = None,
        **schedule_kwargs: Any,
    ) -> list[Any]:
        """Run one bubble-interleaved forward-backward step for colocated MIMO with PP>1."""
        from megatron.core.models.mimo import colocated_schedule as cs
        from megatron.core.pipeline_parallel import schedules as sch

        pp_group = llm_grid.get_pg("pp")
        if self.transport is None or self._transport_pp_group_id != id(pp_group):
            self.transport = ReplicaTransport.build(mimo_model, pp_group)
            self._transport_pp_group_id = id(pp_group)

        self._dest_cp_pg, self._replica_enc_dup = _extract_replica_scaling(encoder_grid, llm_grid)

        if self.offloader is not None and hasattr(self.offloader, "begin_step"):
            self.offloader.begin_step(mimo_model, forward_only=False)

        try:
            all_batches = [next(data_iterator) for _ in range(num_microbatches)]
            self._encode_phase1(mimo_model, all_batches, encoder_name)
            del all_batches
            if self.offloader is not None and hasattr(self.offloader, "mem_mark"):
                self.offloader.mem_mark("after_enc")

            sched = self.schedule
            assert sched is not None and self.transport is not None

            # Pre-LLM start-bubble encoder forwards
            self.forward_slot = "pre"
            for j in sched.pre_mbs(self.transport.stage):
                self._bubble_encode(j)
            if (
                self.offloader is not None
                and not sched.aw0_mbs(self.transport.stage)
                and hasattr(self.offloader, "offload_params_after_last_forward")
            ):
                self.offloader.offload_params_after_last_forward()
            if self.offloader is not None:
                if hasattr(self.offloader, "mem_mark"):
                    self.offloader.mem_mark("llm_start")
                self.offloader.in_llm = True

            cache_iter = iter(self.lm_data)

            def _default_lm_step(cached: dict, model: Any):
                forward_kwargs = dict(
                    input_ids=cached["input_ids"],
                    labels=cached["labels"],
                    loss_mask=cached["loss_mask"],
                    position_ids=cached["position_ids"],
                    attention_mask=cached["attention_mask"],
                    encoder_embeddings=cached["encoder_embeddings"],
                )
                if cached.get("cu_seqlens") is not None:
                    forward_kwargs["cu_seqlens"] = cached["cu_seqlens"]
                    if cached.get("cu_seqlens_padded") is not None:
                        forward_kwargs["cu_seqlens_padded"] = cached["cu_seqlens_padded"]
                    if cached.get("max_seqlen") is not None:
                        forward_kwargs["max_seqlen"] = cached["max_seqlen"]
                elif cached.get("packing_kwargs"):
                    pk = cached["packing_kwargs"]
                    cu = pk.get("cu_seqlens_q")
                    if cu is not None:
                        forward_kwargs["cu_seqlens"] = cu.unsqueeze(0) if cu.ndim == 1 else cu
                        cu_pad = pk.get("cu_seqlens_q_padded")
                        if cu_pad is not None:
                            forward_kwargs["cu_seqlens_padded"] = (
                                cu_pad.unsqueeze(0) if cu_pad.ndim == 1 else cu_pad
                            )
                        msq = pk.get("max_seqlen_q")
                        if msq is not None:
                            forward_kwargs["max_seqlen"] = (
                                msq
                                if isinstance(msq, torch.Tensor)
                                else torch.tensor([int(msq)], dtype=torch.int32, device=cu.device)
                            )
                output_tensor, loss_mask = model(**forward_kwargs)
                return output_tensor, functools.partial(cs._loss_func, loss_mask)

            step_fn = lm_forward_step if lm_forward_step is not None else _default_lm_step

            def _lm_step(_unused: Any, model: Any, *args: Any):
                cached = next(cache_iter)
                self._fill_rows(cached)
                return step_fn(cached, model)

            try:
                with (
                    self._scoped_p2p_hooks(),
                    cs._deferred_finalize(mimo_model.config) as (original_finalize, capture),
                ):
                    losses = sch.forward_backward_pipelining_without_interleaving(
                        forward_step_func=_lm_step,
                        data_iterator=cache_iter,
                        model=[mimo_model],
                        num_microbatches=num_microbatches,
                        forward_only=False,
                        **schedule_kwargs,
                    )
            finally:
                if self.offloader is not None:
                    self.offloader.in_llm = False

            if self.offloader is not None:
                if hasattr(self.offloader, "mem_mark"):
                    self.offloader.mem_mark("llm_end")
                if hasattr(self.offloader, "start_restore_for_backward"):
                    self.offloader.start_restore_for_backward()

            # Post-LLM end-of-pipeline bubble backwards (stages 1..P-1)
            self._owner_b_backward()

            # Phase 3 tail transfer & balanced backward
            self._p3_backward()

            # Ensure encoder buffers are GPU-resident before grad sync / finalize even
            # on stages with zero scheduled encoder backwards (e.g. text-only steps).
            if self.offloader is not None and hasattr(self.offloader, "ensure_ready_for_backward"):
                self.offloader.ensure_ready_for_backward()

            # Under overlap_grad_reduce=True, dispatch encoder grad sync explicitly now
            # that every stage's bubble and Phase-3 backward has finished.
            _start_pending_encoder_grad_sync(mimo_model, force_all_reduce=capture.force_all_reduce)

            if original_finalize is not None:
                original_finalize(
                    [mimo_model],
                    capture.num_tokens,
                    pg_collection=schedule_kwargs.get("pg_collection"),
                    force_all_reduce=capture.force_all_reduce,
                )
        finally:
            if self.offloader is not None and hasattr(self.offloader, "end_step"):
                self.offloader.end_step()
        self._finish_step()
        return losses
