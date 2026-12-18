# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified, pure-Python StepSchedule IR and deadlock/conservation validator.

Replaces the fragmented static env vars (VB_OWNERS, VB_A_SET, VB_BPLAN, VB_D0,
VB_D0_MBS, VB_P3_ORDER) and separate Plan/PackedStep/ForwardWindow schemas with a
single, general (arbitrary P, m) immutable step specification.

Every PP rank derives identical per-channel P2P send/recv queues from the same
``StepSchedule``, and ``validate_schedule()`` verifies exact 1-to-1 pairing,
causality, and exact-once chunk execution on CPU before any collective runs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

VALID_FORWARD_SLOTS = frozenset({"phase1", "pre", "aw0"})
VALID_GRAD_KINDS = frozenset({"empty", "local", "fwd_relay", "b_hook", "p3"})
VALID_BWD_LOCATIONS = frozenset({"cd_hook", "owner_b", "p3"})


@dataclass(frozen=True)
class GradDelivery:
    """How visual embedding gradients travel from stage 0 back to ``owner``."""

    kind: str  # "empty" | "local" | "fwd_relay" | "b_hook" | "p3"
    carrier: int | None = None  # LLM forward ordinal F(carrier) for "fwd_relay"
    b_hook: int | None = None  # stage-0 cooldown hook 0..P-1 for "b_hook" (or grouping for owner_b)

    def __post_init__(self) -> None:
        if self.kind not in VALID_GRAD_KINDS:
            raise ValueError(f"Invalid GradDelivery.kind={self.kind!r}")
        if self.kind == "fwd_relay":
            if type(self.carrier) is not int or self.carrier < 0:
                raise ValueError(
                    f"fwd_relay requires non-negative int carrier, got {self.carrier!r}"
                )
        elif self.carrier is not None:
            raise ValueError(f"{self.kind} must not specify carrier={self.carrier!r}")
        if self.kind == "b_hook":
            if type(self.b_hook) is not int or self.b_hook < 0:
                raise ValueError(f"b_hook requires non-negative int b_hook, got {self.b_hook!r}")
        elif self.kind != "fwd_relay" and self.b_hook is not None:
            raise ValueError(f"{self.kind} must not specify b_hook={self.b_hook!r}")


@dataclass(frozen=True)
class BackwardPlacement:
    """Execution point for one visual backward chunk (0 <= chunk < chunks)."""

    chunk: int
    where: str  # "cd_hook" | "owner_b" | "p3"
    hook: int | None = None  # required when where == "cd_hook"; optional group key for "owner_b"

    def __post_init__(self) -> None:
        if type(self.chunk) is not int or self.chunk < 0:
            raise ValueError(f"Invalid chunk index {self.chunk!r}")
        if self.where not in VALID_BWD_LOCATIONS:
            raise ValueError(f"Invalid BackwardPlacement.where={self.where!r}")
        if self.where == "cd_hook":
            if type(self.hook) is not int or self.hook < 0:
                raise ValueError(
                    f"cd_hook placement requires non-negative int hook, got {self.hook!r}"
                )


@dataclass(frozen=True)
class MicrobatchSpec:
    """Complete forward, transport, and backward schedule for one logical microbatch.

    Supports both coupled (``bwd_owner == owner``, ``decoupled=False``) and decoupled
    (``bwd_owner`` may differ from ``owner``, ``decoupled=True``: ``owner`` runs
    ``no_grad`` forward and ``bwd_owner`` runs local ``F + B`` in its backward bubble).
    """

    mb: int
    owner: int
    empty: bool = False
    forward_slot: str = "phase1"  # "phase1" | "pre" | "aw0"
    # LLM backward ordinal B(emb_carrier) carrying embeddings to stage 0
    emb_carrier: int | None = None
    grad_delivery: GradDelivery = field(default_factory=lambda: GradDelivery("p3"))
    chunks: int = 1
    chunk_placements: tuple[BackwardPlacement, ...] = ()
    # optional image cut indices (len == chunks + 1) for balanced micro-chunks
    chunk_cuts: tuple[int, ...] | None = None
    keep_activations_on_device: bool = False
    bwd_owner: int | None = None  # None -> coupled (same as ``owner``)
    decoupled: bool = False  # True -> forward runs no_grad, backward runs fresh F+B on bwd_owner

    def __post_init__(self) -> None:
        if type(self.mb) is not int or self.mb < 0:
            raise ValueError(f"Invalid mb={self.mb!r}")
        if type(self.owner) is not int or self.owner < 0:
            raise ValueError(f"Invalid owner={self.owner!r}")
        if self.bwd_owner is not None and (type(self.bwd_owner) is not int or self.bwd_owner < 0):
            raise ValueError(f"Invalid bwd_owner={self.bwd_owner!r}")
        if self.forward_slot not in VALID_FORWARD_SLOTS:
            raise ValueError(f"Invalid forward_slot={self.forward_slot!r}")
        if not self.empty:
            if type(self.chunks) is not int or not (1 <= self.chunks <= 8):
                raise ValueError(f"mb {self.mb}: unsupported chunks={self.chunks!r}")
            if self.chunk_cuts is not None:
                if (
                    len(self.chunk_cuts) != self.chunks + 1
                    or any(type(x) is not int for x in self.chunk_cuts)
                    or self.chunk_cuts[0] != 0
                    or any(b <= a for a, b in zip(self.chunk_cuts[:-1], self.chunk_cuts[1:]))
                ):
                    raise ValueError(
                        f"mb {self.mb}: invalid chunk_cuts={self.chunk_cuts!r} "
                        f"for chunks={self.chunks}"
                    )
            if not self.chunk_placements:
                # Default single-chunk placement follows grad_delivery.
                default_where = "owner_b" if self.grad_delivery.kind == "b_hook" else "p3"
                object.__setattr__(
                    self,
                    "chunk_placements",
                    tuple(
                        BackwardPlacement(c, default_where, self.grad_delivery.b_hook)
                        for c in range(self.chunks)
                    ),
                )

    @property
    def effective_bwd_owner(self) -> int:
        """Return effective bwd owner."""
        return self.owner if self.bwd_owner is None else self.bwd_owner

    @property
    def is_decoupled_bwd(self) -> bool:
        """Return is decoupled bwd."""
        return self.decoupled or (self.bwd_owner is not None and self.bwd_owner != self.owner)

    @property
    def is_phase2_forward(self) -> bool:
        """Return is phase2 forward."""
        return (not self.empty) and self.forward_slot != "phase1"

    @property
    def uses_owner_b(self) -> bool:
        """Return uses owner b."""
        return (not self.empty) and any(p.where == "owner_b" for p in self.chunk_placements)

    @property
    def uses_p3_compute(self) -> bool:
        """Return uses p3 compute."""
        return (not self.empty) and any(p.where == "p3" for p in self.chunk_placements)


@dataclass(frozen=True)
class StepSchedule:
    """Immutable, self-contained ViT-in-PP-bubble schedule for one training step.

    All P stages in a language DP replica construct (or receive) an identical
    ``StepSchedule`` and derive matching per-channel P2P op lists locally.
    """

    stages: int
    microbatches: int
    specs: tuple[MicrobatchSpec, ...]
    p3_peer_order: tuple[int, ...] = ()
    ready_first_owner_b: bool = False
    phase1_winplan: Any = None  # Optional WindowShardPlan for balanced Phase-1 forward
    phase3_winplan: Any = None  # Optional WindowShardPlan for balanced Phase-3 tail backward
    metadata: dict[str, Any] = field(default_factory=dict)

    def spec_of(self, mb: int) -> MicrobatchSpec:
        """Return spec of."""
        return self.specs[mb]

    @property
    def owners(self) -> tuple[int, ...]:
        """Return owners."""
        return tuple(s.owner for s in self.specs)

    @property
    def empty_mbs(self) -> frozenset[int]:
        """Return empty mbs."""
        return frozenset(s.mb for s in self.specs if s.empty)

    @property
    def phase2_mbs(self) -> frozenset[int]:
        """Return phase2 mbs."""
        return frozenset(s.mb for s in self.specs if s.is_phase2_forward)

    # ── Per-stage compute queues ────────────────────────────────────────

    @property
    def p1_winplan_mbs(self) -> frozenset[int]:
        """Return p1 winplan mbs."""
        return (
            frozenset(self.phase1_winplan.mbs) if self.phase1_winplan is not None else frozenset()
        )

    @property
    def p3_winplan_mbs(self) -> frozenset[int]:
        """Return p3 winplan mbs."""
        return (
            frozenset(self.phase3_winplan.mbs) if self.phase3_winplan is not None else frozenset()
        )

    def phase1_mbs(self, stage: int) -> list[int]:
        """Return phase1 mbs."""
        if self.phase1_winplan is not None:
            return []
        return [
            s.mb
            for s in self.specs
            if (not s.empty) and s.owner == stage and s.forward_slot == "phase1"
        ]

    def pre_mbs(self, stage: int) -> list[int]:
        """Return pre mbs."""
        return [
            s.mb
            for s in self.specs
            if (not s.empty) and s.owner == stage and s.forward_slot == "pre"
        ]

    def aw0_mbs(self, stage: int) -> list[int]:
        """Return aw0 mbs."""
        return [
            s.mb
            for s in self.specs
            if (not s.empty) and s.owner == stage and s.forward_slot == "aw0"
        ]

    def cd_hook_tasks(self, stage: int) -> dict[int, list[tuple[int, int]]]:
        """Map ``hook -> [(mb, chunk), ...]`` for cooldown-inserted ViT backward chunks."""
        out: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for s in self.specs:
            if s.empty or s.effective_bwd_owner != stage:
                continue
            for p in s.chunk_placements:
                if p.where == "cd_hook":
                    out[p.hook].append((s.mb, p.chunk))
        return dict(out)

    # ── Per-channel deterministic P2P plans (pure Python) ───────────────

    def plan_up(self, stage: int) -> list[tuple[int, str, int]]:
        """Phase-1 embedding transfers to stage 0 on ``g_up``: ``[(peer, 'send'|'recv', mb)]``.

        When ``phase1_winplan`` is active, returns empty (handled by ``plan_up_winplan``).
        """
        if self.phase1_winplan is not None:
            return []
        if stage == 0:
            return [
                (s.owner, "recv", s.mb)
                for s in self.specs
                if (not s.empty) and s.forward_slot == "phase1" and s.owner != 0
            ]
        return [
            (0, "send", s.mb)
            for s in self.specs
            if (not s.empty) and s.forward_slot == "phase1" and s.owner == stage
        ]

    def plan_up_winplan(self, stage: int) -> list[tuple[int, str, int]]:
        """Phase-1 winplan transfers on ``g_up``: ``[(peer, 'send'|'recv', rows)]``."""
        wp = self.phase1_winplan
        if wp is None:
            return []
        if stage == 0:
            return [
                (st, "recv", wp.slot_rows[st])
                for st in range(1, self.stages)
                if wp.slot_rows[st] > 0
            ]
        r = wp.slot_rows[stage]
        return [(0, "send", r)] if r > 0 else []

    def plan_emb_wave(self, stage: int) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        """Phase-2 embedding hops piggybacking on LLM backward P2P.

        Returns ``(recv_plan, send_plan)`` keyed by backward P2P call ordinal ``k``.
        Each value is an ordered list of microbatch indices (ascending by ``mb``) so
        both endpoints always append ``P2POp`` entries in identical order.
        """
        recv_plan: dict[int, list[int]] = defaultdict(list)
        send_plan: dict[int, list[int]] = defaultdict(list)
        for s in self.specs:
            if not s.is_phase2_forward or s.owner == 0:
                continue
            k = s.emb_carrier
            if stage == s.owner:
                send_plan[k].append(s.mb)
            elif 0 < stage < s.owner:
                recv_plan[k].append(s.mb)
                send_plan[k].append(s.mb)
            elif stage == 0:
                recv_plan[k].append(s.mb)
        return dict(recv_plan), dict(send_plan)

    def plan_grad_wave(self, stage: int) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
        """Early gradient hops piggybacking on LLM forward P2P (``fwd_relay``).

        Returns ``(recv_plan, send_plan)`` keyed by forward P2P call ordinal ``carrier``.
        """
        recv_plan: dict[int, list[int]] = defaultdict(list)
        send_plan: dict[int, list[int]] = defaultdict(list)
        for s in self.specs:
            if s.empty or s.grad_delivery.kind != "fwd_relay":
                continue
            c = s.grad_delivery.carrier
            bown = s.effective_bwd_owner
            if stage == 0:
                send_plan[c].append(s.mb)
            elif 1 <= stage < bown:
                recv_plan[c].append(s.mb)
                send_plan[c].append(s.mb)
            elif stage == bown:
                recv_plan[c].append(s.mb)
        return dict(recv_plan), dict(send_plan)

    def plan_b_down(
        self, stage: int
    ) -> dict[int, list[tuple[int, str, int]]] | list[tuple[int, list[tuple[int, str, int]]]]:
        """Cooldown ``g_down`` rendezvous for ``b_hook`` gradients.

        - ``stage == 0`` -> ``{hook: [(owner, 'send', mb), ...]}`` (ordered by owner then mb)
        - ``stage > 0``  -> ``[(hook, [(0, 'recv', mb), ...]), ...]`` (sorted by hook then mb)
        """
        if stage == 0:
            by_owner_hook: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
            for s in self.specs:
                if s.empty or s.grad_delivery.kind != "b_hook":
                    continue
                by_owner_hook[s.effective_bwd_owner][s.grad_delivery.b_hook].append(s.mb)
            out: dict[int, list[tuple[int, str, int]]] = {}
            for owner in sorted(by_owner_hook):
                for hook in sorted(by_owner_hook[owner]):
                    out.setdefault(hook, []).extend(
                        (owner, "send", j) for j in sorted(by_owner_hook[owner][hook])
                    )
            return out
        by_hook: dict[int, list[int]] = defaultdict(list)
        for s in self.specs:
            if s.empty or s.effective_bwd_owner != stage or s.grad_delivery.kind != "b_hook":
                continue
            by_hook[s.grad_delivery.b_hook].append(s.mb)
        return [(h, [(0, "recv", j) for j in sorted(mbs)]) for h, mbs in sorted(by_hook.items())]

    def plan_owner_b_groups(self, stage: int) -> list[tuple[int | None, list[tuple[int, bool]]]]:
        """Ordered execution groups for ``stage > 0`` in its post-LLM end-of-pipeline bubble.

        Each group is ``(hook_or_none, [(mb, needs_g_down_recv), ...])``.
        - When ``ready_first_owner_b=False`` (legacy parity): groups by each task's
          ``grad_delivery.b_hook`` (or placement hook) per ``owner_backward``.
        - When ``ready_first_owner_b=True``: emits one leading group ``(None, [...])`` of
          all already-received ``fwd_relay`` ``owner_b`` microbatches FIRST so the GPU
          never idles behind a slow ``b_hook`` receive before computing ready work!
        """
        if stage == 0:
            return []
        ready_mbs: list[int] = []
        hooked: dict[int, list[tuple[int, bool]]] = defaultdict(list)
        for s in self.specs:
            if not s.uses_owner_b or s.effective_bwd_owner != stage:
                continue
            needs_recv = s.grad_delivery.kind == "b_hook"
            if self.ready_first_owner_b and not needs_recv:
                ready_mbs.append(s.mb)
            else:
                grp_hook = s.grad_delivery.b_hook
                if grp_hook is None:
                    grp_hook = next(
                        (
                            p.hook
                            for p in s.chunk_placements
                            if p.where == "owner_b" and p.hook is not None
                        ),
                        0,
                    )
                hooked[grp_hook].append((s.mb, needs_recv))
        groups: list[tuple[int | None, list[tuple[int, bool]]]] = []
        if ready_mbs:
            groups.append((None, [(mb, False) for mb in sorted(ready_mbs)]))
        for hook in sorted(hooked):
            groups.append((hook, sorted(hooked[hook], key=lambda pair: pair[0])))
        return groups

    def plan_p3(self, stage: int) -> list[list[tuple[int, str, int]]]:
        """Phase-3 ``g_down`` gradient transfer batches (one blocking batch per remote peer).

        Excludes mbs covered by ``phase3_winplan`` (which use ``plan_p3_winplan``).
        """
        p3_wp_mbs = self.p3_winplan_mbs
        if stage == 0:
            per: dict[int, list[tuple[int, str, int]]] = {}
            for s in self.specs:
                bown = s.effective_bwd_owner
                if s.empty or s.mb in p3_wp_mbs or bown == 0 or s.grad_delivery.kind != "p3":
                    continue
                per.setdefault(bown, []).append((bown, "send", s.mb))
            if self.p3_peer_order:
                order = [p for p in self.p3_peer_order if p in per]
            else:
                b_counts = defaultdict(int)
                for s in self.specs:
                    if s.uses_owner_b:
                        b_counts[s.effective_bwd_owner] += 1
                order = sorted(per, key=lambda o: (b_counts[o] > 0, b_counts[o], -o))
            return [per[o] for o in order]
        ops = [
            (0, "recv", s.mb)
            for s in self.specs
            if (not s.empty)
            and s.mb not in p3_wp_mbs
            and s.effective_bwd_owner == stage
            and s.grad_delivery.kind == "p3"
        ]
        return [ops] if ops else []

    def plan_p3_winplan(self, stage: int) -> list[tuple[int, str, int]]:
        """Phase-3 winplan gradient scatter on ``g_down``: ``[(peer, 'send'|'recv', rows)]``."""
        wp = self.phase3_winplan
        if wp is None:
            return []
        if stage == 0:
            return [
                (st, "send", wp.slot_rows[st])
                for st in range(1, self.stages)
                if wp.slot_rows[st] > 0
            ]
        r = wp.slot_rows[stage]
        return [(0, "recv", r)] if r > 0 else []

    def p3_compute_mbs(self, stage: int) -> list[int]:
        """Non-winplan microbatches with remaining ``p3`` backward compute on ``stage``."""
        p3_wp_mbs = self.p3_winplan_mbs
        return [
            s.mb
            for s in self.specs
            if s.uses_p3_compute and s.mb not in p3_wp_mbs and s.effective_bwd_owner == stage
        ]


def validate_schedule(sched: StepSchedule) -> None:
    """Pure-CPU validation of causality, exact-once execution, and P2P matching."""
    P, m = sched.stages, sched.microbatches
    if type(P) is not int or P < 1:
        raise ValueError(f"stages must be int >= 1, got {P!r}")
    if type(m) is not int or m < 1:
        raise ValueError(f"microbatches must be int >= 1, got {m!r}")
    if len(sched.specs) != m:
        raise ValueError(f"Expected {m} specs, got {len(sched.specs)}")
    if sched.p3_peer_order:
        if sorted(sched.p3_peer_order) != list(range(1, P)):
            raise ValueError(
                f"p3_peer_order must be a permutation of 1..{P - 1}, got {sched.p3_peer_order}"
            )

    occupied_cd: set[tuple[int, int]] = set()
    for idx, s in enumerate(sched.specs):
        if s.mb != idx:
            raise ValueError(f"specs[{idx}].mb == {s.mb}, expected {idx}")
        if not 0 <= s.owner < P:
            raise ValueError(f"mb {s.mb}: owner {s.owner} out of [0, {P})")
        bown = s.effective_bwd_owner
        if not 0 <= bown < P:
            raise ValueError(f"mb {s.mb}: bwd_owner {bown} out of [0, {P})")
        if s.empty:
            if s.grad_delivery.kind != "empty" or s.chunk_placements:
                raise ValueError(
                    f"Empty mb {s.mb} must have grad_delivery='empty' and no placements"
                )
            continue

        # 1. Forward slot & embedding carrier causality
        if s.forward_slot == "phase1":
            if s.emb_carrier is not None:
                raise ValueError(f"mb {s.mb}: phase1 forward must not set emb_carrier")
        else:
            if s.owner == 0:
                if s.forward_slot == "pre":
                    raise ValueError(f"mb {s.mb}: stage 0 has no pre-LLM start bubble")
                if s.emb_carrier is not None:
                    raise ValueError(f"mb {s.mb}: stage 0 local forward must not set emb_carrier")
                # Stage 0 executes aw0 right after warmup F(P-1, 0), before F(P, 0)
                if s.mb < P:
                    raise ValueError(f"mb {s.mb}: stage 0 aw0 forward cannot precede F({s.mb}, 0)")
            else:
                if s.owner == P - 1 and s.forward_slot == "aw0":
                    raise ValueError(f"mb {s.mb}: last stage {P - 1} has no aw0 wait-for-B(0) gap")
                if type(s.emb_carrier) is not int or not (0 <= s.emb_carrier <= s.mb - P):
                    raise ValueError(
                        f"mb {s.mb}: emb_carrier={s.emb_carrier} must satisfy "
                        f"0 <= k <= mb - P ({s.mb - P}) "
                        f"so rows arrive at stage 0 before F({s.mb}, 0)"
                    )

        # 2. Gradient delivery causality (always keyed by backward owner ``bown``)
        gd = s.grad_delivery
        if bown == 0:
            if gd.kind != "local":
                raise ValueError(
                    f"mb {s.mb}: stage 0 bwd_owner must use grad_delivery='local', got {gd.kind!r}"
                )
        else:
            if gd.kind == "local" or gd.kind == "empty":
                raise ValueError(
                    f"mb {s.mb}: remote bwd_owner {bown} cannot use grad_delivery={gd.kind!r}"
                )
            elif gd.kind == "fwd_relay":
                # In non-interleaved 1F1B on stage 0, B(mb, 0) completes after F(mb + P - 1, 0).
                # Its first legal forward carrier is F(mb + P, 0).
                if gd.carrier is None or not (s.mb + P <= gd.carrier < m):
                    raise ValueError(
                        f"mb {s.mb}: fwd_relay carrier={gd.carrier} must be in [{s.mb + P}, {m})"
                    )
            elif gd.kind == "b_hook":
                if gd.b_hook is None or not (0 <= gd.b_hook <= P - 1):
                    raise ValueError(f"mb {s.mb}: b_hook={gd.b_hook} out of [0, {P - 1}]")
                # Deadlock-free 1F1B rendezvous rule:
                # Stage `bown` only exits LLM cooldown (and calls `irecv` on `g_down`) AFTER
                # sending B(m-1) to stage `bown - 1`. Stage 0 receives B(m-1) at `orig_rb` of
                # cooldown hook `P - 2`, AFTER hook `P - 2`'s pre-rb `_stage0_b_send`.
                # Specifically, stage `bown` has finished B(m-1) strictly before stage 0 enters
                # hook `h` iff `h >= P - bown`! (Equivalently: S1 requires `h == P - 1`,
                # S2 requires `h >= P - 2`, ..., S(P-1) requires `h >= 1`.)
                if gd.b_hook < P - bown:
                    raise ValueError(
                        f"mb {s.mb}: b_hook={gd.b_hook} < P - bwd_owner ({P - bown}) "
                        f"would deadlock "
                        f"stage 0 waiting on stage {bown} before stage {bown} exits 1F1B cooldown"
                    )
                lim = m - 1 if gd.b_hook == P - 1 else m - (P - 1) + gd.b_hook
                if s.mb >= lim:
                    raise ValueError(
                        f"mb {s.mb}: B({s.mb}, 0) has not completed before stage-0 "
                        f"cooldown hook {gd.b_hook} (lim={lim})"
                    )

        # 3. Exact-once backward chunk coverage and hook validity
        chunks_seen = [p.chunk for p in s.chunk_placements]
        if sorted(chunks_seen) != list(range(s.chunks)):
            raise ValueError(
                f"mb {s.mb}: chunk_placements cover {chunks_seen}, expected 0..{s.chunks - 1}"
            )
        has_owner_b = False
        has_p3 = False
        for p in s.chunk_placements:
            if p.where == "cd_hook":
                max_hooks = (P - 1) if bown == 0 else (P - bown - 1)
                if p.hook is None or not (0 <= p.hook < max_hooks):
                    raise ValueError(
                        f"mb {s.mb}: cd_hook {p.hook} out of [0, {max_hooks}) for stage {bown}"
                    )
                if (bown, p.hook) in occupied_cd:
                    raise ValueError(f"stage {bown} cd_hook {p.hook} occupied more than once")
                occupied_cd.add((bown, p.hook))
                if bown == 0:
                    lim = m - (P - 1) + p.hook
                    if s.mb >= lim:
                        raise ValueError(
                            f"mb {s.mb}: D0 chunk {p.chunk} at hook {p.hook} precedes B({s.mb}, 0)"
                        )
                else:
                    if gd.kind != "fwd_relay":
                        raise ValueError(
                            f"mb {s.mb}: remote cd_hook requires fwd_relay early gradient"
                        )
            elif p.where == "owner_b":
                if bown == 0:
                    raise ValueError(f"mb {s.mb}: stage 0 has no post-LLM owner_b bubble")
                if gd.kind == "p3":
                    raise ValueError(f"mb {s.mb}: owner_b compute cannot wait for p3 gradient")
                has_owner_b = True
            elif p.where == "p3":
                if gd.kind == "b_hook":
                    raise ValueError(
                        f"mb {s.mb}: b_hook gradient should be consumed in owner_b, not p3"
                    )
                has_p3 = True
        if has_owner_b and has_p3:
            raise ValueError(f"mb {s.mb}: mixing owner_b and p3 chunks for one mb is unsupported")

    # 3b. Validate optional Phase-1 and Phase-3 WindowShardPlans
    if sched.phase1_winplan is not None:
        wp1 = sched.phase1_winplan
        if (
            wp1.stages != P
            or sum(wp1.slot_rows) != wp1.total_rows
            or sum(wp1.mb_rows) != wp1.total_rows
        ):
            raise ValueError("phase1_winplan failed row conservation")
        for mb in wp1.mbs:
            sp = sched.spec_of(mb)
            if sp.empty or sp.forward_slot != "phase1":
                raise ValueError(f"phase1_winplan mb {mb} must be non-empty phase1")
    if sched.phase3_winplan is not None:
        wp3 = sched.phase3_winplan
        if (
            wp3.stages != P
            or sum(wp3.slot_rows) != wp3.total_rows
            or sum(wp3.mb_rows) != wp3.total_rows
        ):
            raise ValueError("phase3_winplan failed row conservation")
        for mb in wp3.mbs:
            sp = sched.spec_of(mb)
            if sp.empty or not sp.uses_p3_compute or sp.uses_owner_b:
                raise ValueError(f"phase3_winplan mb {mb} must be non-empty P3-only")

    # 4. End-to-end 1-to-1 P2P matching verification across all channels
    _verify_p2p_pairing(sched)


def _verify_p2p_pairing(sched: StepSchedule) -> None:
    P = sched.stages

    # Channel 1: g_up (phase-1 embeddings -> stage 0)
    up_sends, up_recvs = [], []
    for st in range(P):
        for peer, kind, mb in sched.plan_up(st):
            if kind == "send":
                up_sends.append((st, peer, mb))
            else:
                up_recvs.append((peer, st, mb))
    if sorted(up_sends) != sorted(up_recvs):
        raise ValueError(f"g_up mismatch: sends={up_sends} recvs={up_recvs}")

    # Channel 2: pp backward wave (embeddings riding B(k) from stage+1 -> stage)
    emb_recv = [sched.plan_emb_wave(st)[0] for st in range(P)]
    emb_send = [sched.plan_emb_wave(st)[1] for st in range(P)]
    for st in range(P - 1):
        # Link between stage st (receiver) and stage st+1 (sender)
        keys = set(emb_recv[st]) | set(emb_send[st + 1])
        for k in keys:
            if emb_recv[st].get(k, []) != emb_send[st + 1].get(k, []):
                raise ValueError(
                    f"emb_wave mismatch link {st + 1}->{st} at B({k}): "
                    f"send={emb_send[st + 1].get(k)} recv={emb_recv[st].get(k)}"
                )
    if emb_send[0] or emb_recv[P - 1]:
        raise ValueError("emb_wave has boundary send on stage 0 or recv on stage P-1")

    # Channel 3: pp forward wave (early gradients riding F(c) from stage -> stage+1)
    grad_recv = [sched.plan_grad_wave(st)[0] for st in range(P)]
    grad_send = [sched.plan_grad_wave(st)[1] for st in range(P)]
    for st in range(P - 1):
        keys = set(grad_send[st]) | set(grad_recv[st + 1])
        for c in keys:
            if grad_send[st].get(c, []) != grad_recv[st + 1].get(c, []):
                raise ValueError(
                    f"grad_wave mismatch link {st}->{st + 1} at F({c}): "
                    f"send={grad_send[st].get(c)} recv={grad_recv[st + 1].get(c)}"
                )
    if grad_recv[0] or grad_send[P - 1]:
        raise ValueError("grad_wave has boundary recv on stage 0 or send on stage P-1")

    # Channel 4: g_down cooldown B rendezvous (stage 0 -> stage s)
    s0_b = sched.plan_b_down(0)
    assert isinstance(s0_b, dict)
    for st in range(1, P):
        owner_batches = sched.plan_b_down(st)
        assert isinstance(owner_batches, list)
        expected_by_hook = defaultdict(list)
        for h, ops in s0_b.items():
            for peer, _kind, mb in ops:
                if peer == st:
                    expected_by_hook[h].append(mb)
        actual_by_hook = {h: [mb for _, _, mb in ops] for h, ops in owner_batches}
        if dict(expected_by_hook) != actual_by_hook:
            raise ValueError(
                f"g_down B rendezvous mismatch for stage {st}: "
                f"s0={dict(expected_by_hook)} owner={actual_by_hook}"
            )

    # Channel 5: g_down P3 batches (stage 0 -> stage s, ordered per peer)
    s0_p3 = sched.plan_p3(0)
    s0_by_peer = {}
    for batch in s0_p3:
        peers = {peer for peer, _, _ in batch}
        if len(peers) != 1:
            raise ValueError(f"P3 stage0 batch spans multiple peers: {batch}")
        peer = peers.pop()
        if peer in s0_by_peer:
            raise ValueError(f"P3 stage0 has duplicate batch for peer {peer}")
        s0_by_peer[peer] = [mb for _, _, mb in batch]
    for st in range(1, P):
        owner_p3 = sched.plan_p3(st)
        owner_mbs = [mb for _, _, mb in owner_p3[0]] if owner_p3 else []
        if s0_by_peer.get(st, []) != owner_mbs:
            raise ValueError(
                f"g_down P3 mismatch for stage {st}: s0={s0_by_peer.get(st, [])} owner={owner_mbs}"
            )

    # Channel 1b & 5b: winplan g_up / g_down exact row-count pairing
    for label, fn in (
        ("g_up_winplan", sched.plan_up_winplan),
        ("g_down_winplan", sched.plan_p3_winplan),
    ):
        sends, recvs = [], []
        for st in range(P):
            for peer, kind, nrows in fn(st):
                if kind == "send":
                    sends.append((st, peer, nrows))
                else:
                    recvs.append((peer, st, nrows))
        if sorted(sends) != sorted(recvs):
            raise ValueError(f"{label} mismatch: sends={sends} recvs={recvs}")
