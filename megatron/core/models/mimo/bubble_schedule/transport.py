# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dedicated P2P transport, ChunkLedger, and device timing helpers for bubble-interleaved MIMO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ChunkLedger:
    """Tracks independent gradient arrival vs per-chunk backward completion.

    Separates transport receipts (at most once) from compute completion (exact once
    per chunk), enabling safe deferred execution or fallback from cooldown hooks to
    the end-of-pipeline owner backward without duplicate transport or compute.
    """

    __slots__ = ("k", "received", "done")

    def __init__(self, k: int) -> None:
        if type(k) is not int or k < 1:
            raise ValueError(f"ChunkLedger requires k >= 1, got {k!r}")
        self.k = k
        self.received = 0
        self.done: set[int] = set()

    def receive(self) -> None:
        """Mark this microbatch's visual gradient as received (at most once)."""
        if self.received:
            raise RuntimeError("Duplicate visual-gradient receipt")
        self.received = 1

    def complete(self, chunk: int) -> None:
        """Mark chunk ``chunk`` backward complete after gradient receipt."""
        if not self.received:
            raise RuntimeError("Chunk backward executed before gradient arrival")
        if not 0 <= chunk < self.k or chunk in self.done:
            raise RuntimeError(
                f"Duplicate or invalid chunk {chunk} (k={self.k}, done={sorted(self.done)})"
            )
        self.done.add(chunk)

    def remaining(self) -> list[int]:
        """Return ordered chunk indices whose backward has not yet run."""
        return [c for c in range(self.k) if c not in self.done]

    def is_complete(self) -> bool:
        """Return True when gradient has arrived and all chunks completed backward."""
        return self.received == 1 and len(self.done) == self.k

    def finish(self) -> None:
        """Assert that gradient arrived and every chunk completed backward."""
        if not self.is_complete():
            raise RuntimeError(
                f"Incomplete microbatch backward: received={self.received}, "
                f"remaining={self.remaining()}"
            )


@dataclass
class TaskRuntimeState:
    """Per-microbatch runtime state held during a single step."""

    ledger: ChunkLedger
    parts: list[Any] | None = None
    offsets: list[int] | None = None
    grad: Any = None
    relay: Any = None
    sent: int = 0
    relay_received: int = 0
    relay_sent: int = 0


class StepTimer:
    """Optional CUDA event span recorder (no-op when disabled)."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.events: list[tuple[str, Any]] = []

    def mark(self, name: str) -> None:
        """Record a named CUDA event boundary."""
        if not self.enabled:
            return
        import torch

        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.events.append((name, ev))

    def spans(self) -> dict[str, list[float]]:
        """Synchronize events and return elapsed milliseconds per span name."""
        out: dict[str, list[float]] = {}
        for (n0, e0), (_n1, e1) in zip(self.events[::2], self.events[1::2]):
            e1.synchronize()
            out.setdefault(n0, []).append(round(e0.elapsed_time(e1), 2))
        return out


@dataclass
class ReplicaTransport:
    """Per-pipeline dedicated NCCL process groups (g_up, g_down) and topology info.

    Supports arbitrary LLM ``(TP, CP, PP, DP)`` grids: every unique pipeline chain
    (the ranks in ``pp_group``) receives a dedicated pair of communicators so visual
    feature/gradient P2P traffic never contends with LLM activation P2P.
    """

    P: int
    stage: int
    replica: int
    ranks: list[int]
    dev: Any
    g_up: Any
    g_down: Any
    hidden: int
    special_tokens: dict[str, int]

    @property
    def token(self) -> dict[str, int]:
        """Alias for ``special_tokens``."""
        return self.special_tokens

    @classmethod
    def build(cls, mimo_model: Any, pp_group: Any) -> "ReplicaTransport":
        """Construct dedicated up/down communicators for all PP chains in the world."""
        import torch
        import torch.distributed as dist

        world = dist.get_world_size()
        P = pp_group.size()
        stage = pp_group.rank()
        ranks = list(dist.get_process_group_ranks(pp_group))
        if len(ranks) != P:
            raise RuntimeError(f"PP group size mismatch: len({ranks}) != {P}")

        # Gather every rank's PP chain so dist.new_group is called in identical order
        # across the entire world (works for TP>1, CP>1, PP>1, DP>=1).
        all_chains: list[list[int]] = [None] * world  # type: ignore[list-item]
        dist.all_gather_object(all_chains, ranks)
        unique_chains: list[tuple[int, ...]] = sorted({tuple(c) for c in all_chains})
        my_key = tuple(ranks)
        replica = unique_chains.index(my_key)

        dev = (
            torch.device("cpu")
            if dist.get_backend() == "gloo"
            else torch.device("cuda", torch.cuda.current_device())
        )
        g_up = None
        g_down = None
        for chain in unique_chains:
            rk = list(chain)
            up_pg = dist.new_group(rk)
            down_pg = dist.new_group(rk)
            if chain == my_key:
                g_up = up_pg
                g_down = down_pg

        # Warm up communicators up front so NCCL buffer allocation does not fragment Phase 2.
        for grp in (g_up, g_down):
            t = torch.ones(1, device=dev)
            dist.all_reduce(t, group=grp)
        if dev.type != "cpu":
            torch.cuda.synchronize()
        return cls(
            P=P,
            stage=stage,
            replica=replica,
            ranks=ranks,
            dev=dev,
            g_up=g_up,
            g_down=g_down,
            hidden=int(mimo_model.language_model.config.hidden_size),
            special_tokens=dict(mimo_model.special_token_ids),
        )
