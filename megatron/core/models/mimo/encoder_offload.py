# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Schedule-driven encoder activation, parameter, and gradient offloader for colocated MIMO.

Provides :class:`EncoderOffloadConfig` and :class:`BubbleEncoderOffload` to reclaim
vision/modality encoder device memory across the LLM 1F1B pipeline peak:

1. **Keyed activation offload (``(mb, chunk)``)**:
   Captures eligible autograd saved activations during Phase-1 and Phase-2 (``pre`` / ``aw0``)
   encoder forwards using ``torch.autograd.graph.saved_tensors_hooks``, copies them
   asynchronously onto a 1-MiB-bucketed pinned host arena via a dedicated D2H CUDA stream,
   and releases device storage immediately.
2. **Schedule-driven look-ahead prefetch**:
   Reads :class:`StepSchedule`'s exact per-stage backward execution order (cooldown hooks
   ``cd_hook`` -> ``owner_b`` -> ``p3_compute``) and prefetches the next ``prefetch_depth``
   keys onto a dedicated H2D CUDA stream so reloads overlap with compute.
3. **Mid-pipeline DDP parameter & gradient buffer offload (``offload_params=True``)**:
   - At ``begin_step`` (after ``zero_grad_buffer``): shrinks zeroed encoder ``grad_data``
     immediately and launches an asynchronous D2H shadow copy of ``param_data`` on the D2H
     stream overlapped with Phase-1 forward.
   - Right after the stage's last encoder forward (Phase 1 / ``pre`` / ``aw0``): shrinks
     ``param_data`` storage to 0 bytes so both parameter and gradient buffers stay off-device
     across the entire LLM 1F1B activation peak.
   - ``restore_lead`` LLM backwards before this stage's first encoder backward (strictly
     inside cooldown for remote stages after steady-state peak activations drop): regrows
     ``param_data`` / ``grad_data`` storage in-place, copies parameters back on the H2D
     stream, zeroes ``grad_data``, and prefetches the initial activation keys.
   - Guarantees all encoder buffers are restored on-device by ``end_step`` (and even on
     exceptions via ``try/finally``) so optimizer stepping and checkpointing always observe
     resident GPU tensors.
"""

from __future__ import annotations

import weakref
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import torch
from torch.autograd.graph import saved_tensors_hooks

_MIB = 1 << 20


def encoder_ddp_buffers(mimo_model: Any) -> list[Any]:
    """Return contiguous DDP parameter/gradient buffers of modality submodules."""
    buffers: list[Any] = []
    for submodule in mimo_model.modality_submodules.values():
        if submodule is None:
            continue
        if not hasattr(submodule, "buffers") or not hasattr(submodule, "expert_parallel_buffers"):
            raise ValueError(
                "Encoder offload requires DDP-wrapped modality submodules (their contiguous "
                f"parameter/gradient buffers), got {type(submodule).__name__}"
            )
        buffers.extend(submodule.buffers + submodule.expert_parallel_buffers)
    return buffers


def _is_dense_strided(tensor: torch.Tensor) -> bool:
    """Return True iff ``tensor`` occupies a dense, non-overlapping contiguous byte span."""
    if tensor.numel() == 0:
        return False
    expected = 1
    for stride, size in sorted(
        (st, sz) for sz, st in zip(tensor.shape, tensor.stride()) if sz != 1
    ):
        if stride != expected:
            return False
        expected *= size
    return True


class _OffloadHandle:
    """Internal handle returned by ``saved_tensors_hooks`` pack callback."""

    __slots__ = (
        "key",
        "kind",
        "tensor",
        "host_buf",
        "numel",
        "shape",
        "stride",
        "dtype",
        "device",
        "gpu",
        "nbytes",
        "__weakref__",
    )


class PinnedHostArena:
    """Pinned host byte arena bucketed to 1 MiB; reused across training steps."""

    def __init__(self) -> None:
        self.free: dict[int, list[torch.Tensor]] = defaultdict(list)
        self.used: list[tuple[int, torch.Tensor]] = []
        self.alloc_bytes: int = 0

    def get(self, nbytes: int) -> torch.Tensor:
        """Allocate or reuse a 1-MiB-aligned pinned uint8 buffer of at least ``nbytes``."""
        bucket = max(1, (nbytes + _MIB - 1) // _MIB) * _MIB
        free_list = self.free[bucket]
        if free_list:
            buf = free_list.pop()
        else:
            buf = torch.empty(bucket, dtype=torch.uint8, pin_memory=True)
            self.alloc_bytes += bucket
        self.used.append((bucket, buf))
        return buf

    def reset(self) -> None:
        """Return all step-used buffers to free lists without freeing pinned pages."""
        for bucket, buf in self.used:
            self.free[bucket].append(buf)
        self.used = []


@dataclass(frozen=True)
class EncoderOffloadConfig:
    """Configuration for :class:`BubbleEncoderOffload`."""

    offload_activations: bool = True
    offload_phase2_activations: bool = True
    offload_params: bool = True
    min_activation_mb: float = 0.25
    prefetch_depth: int = 2
    initial_prefetch_depth: int = 2
    restore_lead: int = 2
    record_memory_stats: bool = False


class BubbleEncoderOffload:
    """Schedule-driven encoder activation and DDP param/grad offloader for colocated MIMO."""

    def __init__(self, config: Optional[EncoderOffloadConfig] = None) -> None:
        self.cfg = config or EncoderOffloadConfig()
        self.act = self.cfg.offload_activations
        self.phase2_act = self.cfg.offload_phase2_activations
        self.params = self.cfg.offload_params
        self.min_bytes = max(1, int(self.cfg.min_activation_mb * _MIB))
        self.depth = max(1, self.cfg.prefetch_depth)
        self.depth0 = max(1, self.cfg.initial_prefetch_depth)
        self.lead = max(1, self.cfg.restore_lead)
        self.record_memory = self.cfg.record_memory_stats

        self.arena = PinnedHostArena()
        self.d2h_stream: Optional[torch.cuda.Stream] = None
        self.h2d_stream: Optional[torch.cuda.Stream] = None
        self.bufs: Optional[list[Any]] = None
        self._buf_model_id: Optional[int] = None
        self._param_cpu_shadows: dict[int, torch.Tensor] = {}
        self._shrunk_param_bytes: dict[int, int] = {}
        self._shrunk_grad_bytes: dict[int, int] = {}
        self.skip_ptrs: set[int] = set()
        self.step: int = 0
        self.active: bool = False
        self.last_step_stats: dict[str, float] = {}
        self.last_step_memory: dict[str, dict[str, float]] = {}
        self._reset_step_state()

    def _reset_step_state(self) -> None:
        self.cur_key: Optional[tuple[int, int]] = None
        self.pending: list[_OffloadHandle] = []
        self.seen: dict[tuple[Any, ...], _OffloadHandle] = {}
        self.key_handles: dict[tuple[int, int], list[weakref.ref]] = defaultdict(list)
        self.d2h_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self.h2d_events: dict[tuple[int, int], torch.cuda.Event] = {}
        self.loaded: set[tuple[int, int]] = set()
        self.waited: set[tuple[int, int]] = set()
        self.consumed: list[tuple[int, int]] = []
        self.bwd_plan_order: list[tuple[int, int]] = []
        self.restore_trigger_bwd: Optional[int] = None
        self.llm_bwd_count: int = 0
        self.in_llm: bool = False
        self.param_shadow_started: bool = False
        self.param_d2h_event: Optional[torch.cuda.Event] = None
        self.param_h2d_event: Optional[torch.cuda.Event] = None
        self.grad_shrunk: bool = False
        self.param_shrunk: bool = False
        self.restore_started: bool = False
        self.restore_finished: bool = False
        self.stats: dict[str, float] = defaultdict(float)
        self.mem: dict[str, dict[str, float]] = {}

    def _ensure_streams(self) -> None:
        if self.d2h_stream is None:
            self.d2h_stream = torch.cuda.Stream()
            self.h2d_stream = torch.cuda.Stream()

    def _setup_buffers(self, mimo_model: Any) -> None:
        model_id = id(mimo_model)
        if self.bufs is None or self._buf_model_id != model_id:
            if self.params:
                self.bufs = encoder_ddp_buffers(mimo_model)
            else:
                self.bufs = []
            self._buf_model_id = model_id
            self._param_cpu_shadows.clear()
            self._shrunk_param_bytes.clear()
            self._shrunk_grad_bytes.clear()
        self._refresh_skip_ptrs(mimo_model)

    def _refresh_skip_ptrs(self, mimo_model: Any) -> None:
        ptrs: set[int] = set()
        for sub in mimo_model.modality_submodules.values():
            if sub is None:
                continue
            for param in sub.parameters():
                ptrs.add(param.data.untyped_storage().data_ptr())
                main_grad = getattr(param, "main_grad", None)
                if main_grad is not None:
                    ptrs.add(main_grad.untyped_storage().data_ptr())
        for buf in self.bufs or ():
            for tensor in (buf.param_data, buf.grad_data):
                if tensor is not None and tensor.untyped_storage().nbytes() > 0:
                    ptrs.add(tensor.untyped_storage().data_ptr())
        ptrs.discard(0)
        self.skip_ptrs = ptrs

    # ── Optional Memory Marks ────────────────────────────────────────────

    def mem_mark(self, tag: str) -> None:
        """Record allocated/peak/reserved CUDA memory for ``tag`` when telemetry is enabled."""
        if not self.record_memory:
            return
        dev = torch.cuda.current_device()
        self.mem[tag] = {
            "alloc_GB": round(torch.cuda.memory_allocated(dev) / 1e9, 4),
            "peak_GB": round(torch.cuda.max_memory_allocated(dev) / 1e9, 4),
            "reserved_GB": round(torch.cuda.memory_reserved(dev) / 1e9, 4),
        }
        torch.cuda.reset_peak_memory_stats(dev)

    # ── Activation Offload (Keyed by (mb, chunk)) ────────────────────────

    def _eligible(self, tensor: torch.Tensor) -> bool:
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cuda"
            or tensor.layout != torch.strided
        ):
            return False
        if getattr(tensor, "_do_not_offload", False) or getattr(
            tensor, "_TE_do_not_offload", False
        ):
            return False
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes < self.min_bytes:
            return False
        if not _is_dense_strided(tensor):
            self.stats["skip_nondense_bytes"] += nbytes
            return False
        if tensor.untyped_storage().data_ptr() in self.skip_ptrs:
            self.stats["skip_buffer_bytes"] += nbytes
            return False
        return True

    def _pack(self, tensor: Any) -> Any:
        if (
            self.cur_key is None
            or not isinstance(tensor, torch.Tensor)
            or not self._eligible(tensor)
        ):
            return tensor
        dedup_key = (
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.dtype,
            tensor._version,
        )
        existing = self.seen.get(dedup_key)
        if existing is not None:
            return existing
        handle = _OffloadHandle()
        handle.key = self.cur_key
        handle.kind = 0
        handle.tensor = tensor
        handle.host_buf = None
        handle.gpu = None
        handle.numel = tensor.numel()
        handle.shape = tuple(tensor.shape)
        handle.stride = tuple(tensor.stride())
        handle.dtype = tensor.dtype
        handle.device = tensor.device
        handle.nbytes = handle.numel * tensor.element_size()
        self.seen[dedup_key] = handle
        self.pending.append(handle)
        return handle

    def _unpack(self, handle: Any) -> Any:
        if not isinstance(handle, _OffloadHandle):
            return handle
        if handle.kind == 0:
            return handle.tensor
        if handle.gpu is None or handle.key not in self.waited:
            self._ensure_loaded(handle.key, first_use=True)
        return handle.gpu

    @contextmanager
    def capture(self, mb: int, chunk: int = 0, *, is_phase2: bool = False) -> Iterator[None]:
        """Capture and asynchronously offload saved activations for ``(mb, chunk)``."""
        enabled = self.active and self.act and (self.phase2_act if is_phase2 else True)
        if not enabled:
            yield
            return
        self.cur_key = (mb, chunk)
        try:
            with saved_tensors_hooks(self._pack, self._unpack):
                yield
        finally:
            self.cur_key = None
            self._commit_key((mb, chunk))

    def _commit_key(self, key: tuple[int, int]) -> None:
        pending, self.pending, self.seen = self.pending, [], {}
        if not pending:
            return
        self._ensure_streams()
        assert self.d2h_stream is not None
        cur_stream = torch.cuda.current_stream()
        self.d2h_stream.wait_stream(cur_stream)
        with torch.cuda.stream(self.d2h_stream):
            for handle in pending:
                tensor = handle.tensor
                assert tensor is not None
                flat = tensor.as_strided((handle.numel,), (1,), tensor.storage_offset())
                host_buf = self.arena.get(handle.nbytes)
                host_buf.narrow(0, 0, handle.nbytes).view(handle.dtype).copy_(
                    flat, non_blocking=True
                )
                handle.host_buf = host_buf
                tensor.record_stream(self.d2h_stream)
                handle.tensor = None
                handle.kind = 1
                self.key_handles[key].append(weakref.ref(handle))
                self.stats["act_bytes"] += handle.nbytes
                self.stats["act_tensors"] += 1
            ev = torch.cuda.Event()
            ev.record(self.d2h_stream)
        self.d2h_events[key] = ev

    def prefetch_key(self, key: tuple[int, int]) -> None:
        """Asynchronously copy offloaded activations for ``key`` back to GPU on H2D stream."""
        if not self.active or not self.act or key in self.loaded:
            return
        handles = [
            h
            for h in (ref() for ref in self.key_handles.get(key, ()))
            if h is not None and h.kind == 1
        ]
        if not handles:
            self.loaded.add(key)
            return
        self._ensure_streams()
        assert self.h2d_stream is not None
        cur_stream = torch.cuda.current_stream()
        flats = [torch.empty(h.numel, dtype=h.dtype, device=h.device) for h in handles]
        ev0 = torch.cuda.Event()
        ev0.record(cur_stream)
        with torch.cuda.stream(self.h2d_stream):
            self.h2d_stream.wait_event(ev0)
            if key in self.d2h_events:
                self.h2d_stream.wait_event(self.d2h_events[key])
            for handle, flat in zip(handles, flats):
                assert handle.host_buf is not None
                flat.copy_(
                    handle.host_buf.narrow(0, 0, handle.nbytes).view(handle.dtype),
                    non_blocking=True,
                )
                flat.record_stream(self.h2d_stream)
                handle.gpu = flat.as_strided(handle.shape, handle.stride, 0)
                self.stats["reload_bytes"] += handle.nbytes
            ev = torch.cuda.Event()
            ev.record(self.h2d_stream)
        self.h2d_events[key] = ev
        self.loaded.add(key)

    def _ensure_loaded(self, key: tuple[int, int], first_use: bool = False) -> None:
        if key not in self.loaded:
            if first_use:
                self.stats["sync_reload_keys"] += 1
            self.prefetch_key(key)
        if key not in self.waited:
            ev = self.h2d_events.get(key)
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
            self.waited.add(key)
            self.consumed.append(key)
            self._lookahead(key)

    def _lookahead(self, key: tuple[int, int]) -> None:
        if not self.bwd_plan_order or key not in self.bwd_plan_order:
            return
        idx = self.bwd_plan_order.index(key)
        for nxt in self.bwd_plan_order[idx + 1 : idx + 1 + self.depth]:
            self.prefetch_key(nxt)

    def release_key(self, key: tuple[int, int]) -> None:
        """Drop GPU references held by handles of ``key`` right after backward finishes."""
        if not self.active or not self.act:
            return
        for ref in self.key_handles.pop(key, ()):
            handle = ref()
            if handle is not None:
                handle.gpu = None
                handle.tensor = None
        self.h2d_events.pop(key, None)
        self.d2h_events.pop(key, None)

    def prefetch_first(self) -> None:
        """Prefetch the first ``initial_prefetch_depth`` scheduled backward keys."""
        if not self.active or not self.act:
            return
        for key in self.bwd_plan_order[: self.depth0]:
            self.prefetch_key(key)

    # ── Mid-Pipeline DDP Parameter & Gradient Buffer Offload ─────────────

    def start_step_param_grad_offload(self) -> None:
        """Shrink zeroed encoder ``grad_data`` and start async D2H shadow of ``param_data``."""
        if not self.active or not self.params or not self.bufs:
            return
        self._ensure_streams()
        assert self.d2h_stream is not None
        cur_stream = torch.cuda.current_stream()

        if not self.grad_shrunk:
            for buf in self.bufs:
                if buf.grad_data is not None:
                    storage = buf.grad_data.untyped_storage()
                    if storage.nbytes() > 0:
                        self._shrunk_grad_bytes[id(buf)] = storage.nbytes()
                        storage.resize_(0)
                        self.stats["grad_bytes"] += self._shrunk_grad_bytes[id(buf)]
            self.grad_shrunk = True

        if not self.param_shadow_started:
            self.d2h_stream.wait_stream(cur_stream)
            with torch.cuda.stream(self.d2h_stream):
                for buf in self.bufs:
                    pdata = buf.param_data
                    if pdata is None or pdata.untyped_storage().nbytes() == 0:
                        continue
                    bid = id(buf)
                    cpu = self._param_cpu_shadows.get(bid)
                    if cpu is None or cpu.shape != pdata.shape or cpu.dtype != pdata.dtype:
                        cpu = torch.empty(pdata.shape, dtype=pdata.dtype, pin_memory=True)
                        self._param_cpu_shadows[bid] = cpu
                    cpu.copy_(pdata, non_blocking=True)
                    pdata.record_stream(self.d2h_stream)
                    self.stats["param_bytes"] += pdata.numel() * pdata.element_size()
                ev = torch.cuda.Event()
                ev.record(self.d2h_stream)
            self.param_d2h_event = ev
            self.param_shadow_started = True

    def offload_params_after_last_forward(self) -> None:
        """Shrink encoder ``param_data`` storage after this stage's last encoder forward."""
        if not self.active or not self.params or self.param_shrunk or not self.bufs:
            return
        if self.restore_started:
            return
        cur_stream = torch.cuda.current_stream()
        if self.param_d2h_event is not None:
            cur_stream.wait_event(self.param_d2h_event)
        for buf in self.bufs:
            if buf.param_data is not None and id(buf) in self._param_cpu_shadows:
                storage = buf.param_data.untyped_storage()
                if storage.nbytes() > 0:
                    self._shrunk_param_bytes[id(buf)] = storage.nbytes()
                    storage.resize_(0)
        self.param_shrunk = True

    def start_restore_for_backward(self) -> None:
        """Asynchronously regrow encoder param/grad buffers and prefetch initial activations."""
        if not self.active or self.restore_started:
            return
        self.restore_started = True
        if self.params and self.bufs:
            self._ensure_streams()
            assert self.h2d_stream is not None
            cur_stream = torch.cuda.current_stream()
            for buf in self.bufs:
                bid = id(buf)
                gn = self._shrunk_grad_bytes.get(bid, 0)
                if gn > 0 and buf.grad_data is not None:
                    buf.grad_data.untyped_storage().resize_(gn)
                pn = self._shrunk_param_bytes.get(bid, 0)
                if pn > 0 and buf.param_data is not None:
                    buf.param_data.untyped_storage().resize_(pn)
            ev0 = torch.cuda.Event()
            ev0.record(cur_stream)
            with torch.cuda.stream(self.h2d_stream):
                self.h2d_stream.wait_event(ev0)
                for buf in self.bufs:
                    bid = id(buf)
                    pn = self._shrunk_param_bytes.get(bid, 0)
                    if pn > 0 and buf.param_data is not None:
                        buf.param_data.copy_(self._param_cpu_shadows[bid], non_blocking=True)
                        buf.param_data.record_stream(self.h2d_stream)
                        self._shrunk_param_bytes[bid] = 0
                ev = torch.cuda.Event()
                ev.record(self.h2d_stream)
            self.param_h2d_event = ev
            for buf in self.bufs:
                bid = id(buf)
                gn = self._shrunk_grad_bytes.get(bid, 0)
                if gn > 0 and buf.grad_data is not None:
                    buf.grad_data.zero_()
                    self._shrunk_grad_bytes[bid] = 0
            self.grad_shrunk = False
            self.param_shrunk = False
        if self.act:
            self.prefetch_first()

    def ensure_ready_for_backward(self) -> None:
        """Synchronize restored encoder params/grads onto compute stream before backward or step."""
        if not self.active:
            return
        if not self.restore_started:
            self.start_restore_for_backward()
        if self.params and not self.restore_finished:
            if self.param_h2d_event is not None:
                torch.cuda.current_stream().wait_event(self.param_h2d_event)
            self.restore_finished = True

    # ── Schedule Integration ─────────────────────────────────────────────

    def configure_step_schedule(self, sched: Any, stage: int) -> None:
        """Derive exact backward order and LLM-backward restore trigger from ``StepSchedule``."""
        if not self.active:
            return
        order: list[tuple[int, int]] = []
        cd = sched.cd_hook_tasks(stage)
        first_cd_hook: Optional[int] = None
        for hook in sorted(cd):
            if first_cd_hook is None:
                first_cd_hook = hook
            for mb, chunk in cd[hook]:
                order.append((mb, chunk))
        for _hook, items in sched.plan_owner_b_groups(stage):
            for mb, _needs_recv in items:
                sp = sched.spec_of(mb)
                for chunk in range(sp.chunks):
                    if (mb, chunk) not in order:
                        order.append((mb, chunk))
        for mb in sched.p3_compute_mbs(stage):
            sp = sched.spec_of(mb)
            for chunk in range(sp.chunks):
                if (mb, chunk) not in order:
                    order.append((mb, chunk))
        self.bwd_plan_order = order

        has_p3_win = sched.phase3_winplan is not None and sched.phase3_winplan.slot_rows[stage] > 0
        has_any_bwd = bool(order) or has_p3_win

        # In 1F1B: stage s runs (m - w) steady backwards before cooldown, where w = min(P - s - 1,
        # m).
        # Triggering restore strictly inside cooldown (after steady peak activations drop) prevents
        # regrowing encoder buffers at the LLM activation peak.
        stages, microbatches = sched.stages, sched.microbatches
        warmup = min(stages - stage - 1, microbatches)
        if not has_any_bwd:
            self.restore_trigger_bwd = None
        elif first_cd_hook is not None:
            eff_lead = 1 if first_cd_hook == 0 else min(self.lead, first_cd_hook)
            target_bwd = (microbatches - warmup) + first_cd_hook - eff_lead + 1
            self.restore_trigger_bwd = max(2, target_bwd)
        elif warmup == 0:
            self.restore_trigger_bwd = None
        else:
            eff_lead = min(self.lead, warmup)
            self.restore_trigger_bwd = max(2, microbatches - eff_lead + 1)

    def on_llm_backward_call(self) -> None:
        """Notify offloader that one LLM ``backward_step`` is starting in Phase 2."""
        if not self.active or not self.in_llm:
            return
        self.llm_bwd_count += 1
        if self.restore_trigger_bwd is not None and self.llm_bwd_count == self.restore_trigger_bwd:
            self.start_restore_for_backward()

    # ── Step Lifecycle ───────────────────────────────────────────────────

    def begin_step(self, mimo_model: Any, forward_only: bool = False) -> None:
        """Prepare offloader for a new training step and start param/grad offload."""
        self.step += 1
        self._reset_step_state()
        self.active = not forward_only
        if not self.active:
            return
        self._setup_buffers(mimo_model)
        self.arena.reset()
        self.mem_mark("step_start")
        self.start_step_param_grad_offload()

    def end_step(self) -> None:
        """Ensure all encoder buffers are GPU-resident and finalize step statistics."""
        if not self.active:
            return
        self.ensure_ready_for_backward()
        # Release any remaining activation handle GPU references
        for key in list(self.key_handles):
            self.release_key(key)
        self.mem_mark("bwd_end")
        self.last_step_stats = dict(self.stats)
        self.last_step_stats["arena_alloc_bytes"] = float(self.arena.alloc_bytes)
        self.last_step_memory = dict(self.mem)
        self.active = False
