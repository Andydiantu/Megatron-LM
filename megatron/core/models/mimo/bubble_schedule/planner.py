# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decoupled Forward/Backward + Phase-1/3 WinPlan scheduler for bubble colocated MIMO.

Key architectural insight (validated by Step-0 single-GPU benchmark & 18-step Trace):
  - In 1F1B PP, forward bubbles (``aw0``) are LARGEST on early stages (S0: 3.5s, S1: 3.0s,
    S2: 2.5s) and smallest on late stages (S7: 0ms), while backward bubbles (``owner_b``)
    are LARGEST on late stages (S7: 3.9s, S6: 3.4s, S5: 2.9s) and zero on S0!
  - Because stock ViT already runs full recompute (``2x F + 1x B`` total FLOPs), decoupling
    ``fwd_owner != bwd_owner`` costs ZERO extra FLOPs:
      * ``fwd_owner`` runs ``with torch.no_grad()`` (zero saved activations, ~0.6 GB peak!)
      * ``bwd_owner`` runs local ``F + B`` in its post-LLM bubble (~36–39 GB free VRAM!)
        with adaptive ViT recompute (``no-rc`` for <= 26K patches, ``block`` for huge packs).
  - Phase 1 (``mb 0..P-1``): sharded across ALL ``P`` stages via exact ``partition_minmax``
    (``WindowShardPlan``) -> zero straggler skew across image packs and video workloads alike.
  - Phase 2 Forward (``mb P..m-1``): placed greedily into ``S0 -> S1 -> S2 -> ...`` huge
    ``aw0`` bubbles (zero ``pre-ViT`` warmup delay on S3..S7; S0 owns ~12–14 mbs with 0 hops!).
  - Phase 2 Backward (``mb 0..m-1``): bubble-capacity bin-packing into ``S7 -> S6 -> ... -> S1``
    (``fwd_relay`` for ``mb < m - P``, ``b_hook >= min_b_hook`` for ``mb 24..m-1-p3_n``).
  - Phase 3 Tail (only the final ``p3_tail_count`` mbs, e.g. ``mb 30, 31`` or ``mb 31``):
    sharded across ALL ``P`` stages via exact ``partition_minmax`` (``WindowShardPlan``) ->
    compresses the ~500 ms P3 tail down to ~100–160 ms!

Pure CPU deterministic function of host ``grid_thw`` (< 0.5 ms per step, zero communication).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from megatron.core.models.mimo.bubble_schedule.ir import (
    BackwardPlacement,
    GradDelivery,
    MicrobatchSpec,
    StepSchedule,
    validate_schedule,
)
from megatron.core.models.mimo.colocated_winplan import (
    WindowShardPlan,
    partition_minmax,
    plan_window_subset,
)

# Default calibrated bubble capacities (ms) for Qwen3.8-27B PP=8 (with safety margin).
# Default bubble-window budget ratios (empirically calibrated for PP=8 VLM training):
#   - measured pre_win = [0, 174, 359, 541, 725, 908, 1111, 1436] ms
#   - measured aw0_win = [3537, 2996, 2472, 1976, 1506, 960, 346, 0] ms
#   - measured ob_win  = [0, 516, 1036, 1560, 2061, 2535, 3061, 3540] ms
DEFAULT_PRE_CAP_MS_P8: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 350.0, 480.0, 620.0, 780.0)
DEFAULT_AW0_CAP_MS_P8: tuple[float, ...] = (
    2600.0,
    2150.0,
    1800.0,
    1450.0,
    1100.0,
    700.0,
    250.0,
    0.0,
)
DEFAULT_BWD_CAP_MS_P8: tuple[float, ...] = (
    0.0,
    500.0,
    1000.0,
    1500.0,
    2000.0,
    2480.0,
    2980.0,
    3460.0,
)
# Max post-hook-7 (`b_hook`) backward compute allowed on any single stage so it finishes
# BEFORE S0 completes B(m-1, 0) (~516ms) and enters Phase-3 WinPlan with zero NCCL spin.
DEFAULT_LATE_BWD_CAP_MS = 500.0

# Linear variable-length encoder cost predictors (ms vs patches):
#   - forward (no_grad / recompute, GPU+host): ~7.4 ms / kpatch
#   - coupled recompute backward (B-only):     ~20.8 ms / kpatch
#   - decoupled fresh no-recompute (F+B):      ~22.6 ms / kpatch wall time
DEFAULT_FWD_MS_PER_KPATCH = 7.40
DEFAULT_COUPLED_BWD_MS_PER_KPATCH = 20.80
DEFAULT_BWD_MS_PER_KPATCH = 22.60


def _mb_patches(grids: Sequence[tuple[int, int, int]]) -> int:
    return sum(int(t) * int(h) * int(w) for t, h, w in grids)


def _mb_rows(grids: Sequence[tuple[int, int, int]]) -> int:
    return _mb_patches(grids) // 4


@dataclass(frozen=True)
class DecoupledPlannerConfig:
    """Configuration knobs for ``DecoupledWinPlanPlanner``."""

    stages: int = 8
    microbatches: int = 32
    phase1_winplan: bool = True
    phase3_winplan: bool = True
    # Couple Phase-2 mbs whose fwd (pre/aw0) & bwd fit on same stage!
    hybrid_coupled_p2: bool = True
    p3_tail_count: int = 1  # Number of trailing mbs (e.g. mb 31) sharded in P3 winplan
    min_b_hook: int = 7  # Hook P-1 (=7, after S0 receives B31) is deadlock-free for ALL S1..S7!
    balance_mode: str = "patches"  # "patches" | "cost" | "images"
    fwd_ms_per_kpatch: float = DEFAULT_FWD_MS_PER_KPATCH
    coupled_bwd_ms_per_kpatch: float = DEFAULT_COUPLED_BWD_MS_PER_KPATCH
    bwd_ms_per_kpatch: float = DEFAULT_BWD_MS_PER_KPATCH
    pre_cap_ms: tuple[float, ...] | None = None
    aw0_cap_ms: tuple[float, ...] | None = None
    bwd_cap_ms: tuple[float, ...] | None = None
    late_bwd_cap_ms: float | None = None
    # Max forward mbs placed on S0 (limits S0 aw0 queue cleanly; default None -> capacity driven)
    s0_max_aw0_mbs: int | None = None
    # P1 cooldown micro-chunk backward inside free recv_backward gaps:
    #   - enable_s0_d0:     S0 hooks 0..P-2 (~180-238ms gaps, local grad)
    # - enable_remote_bd: S1..S(P-3) hooks remote_cd_min_hook..P-s-2 (~175-190ms pure recv_bwd gaps,
    # fwd_relay)
    enable_s0_d0: bool = False
    enable_remote_bd: bool = False
    cd_hook_cap_ms_s0: float = 160.0
    cd_hook_cap_ms_remote: float = 150.0
    cd_chunk_ms_per_kpatch: float = 24.50
    remote_cd_min_hook: int = 1
    # S1 carries 5 live LLM activations at hook 1 (reserved hit 80.18 GB on S1 when starting at hook
    # 1);
    # starting S1 cooldown chunks at hook >= 2 keeps S1 reserved <= 77.5 GB with 4+ GB safety
    # headroom!
    s1_cd_min_hook: int = 2
    # P0 exact 0/1 knapsack bin-packing for owner_b + zero-spin dynamic b_hook selection
    owner_b_knapsack: bool = True
    norc_max_patches: int = 29000
    # S7 (stage P-1) shares S0's heavy 42.6 GB static weight/optimizer baseline; capping S7
    # decoupled norc
    # at <= 25K patches keeps S7 bwd_end <= 73.5 GB (eliminates S7 empty_cache & OOM margin
    # tightening).
    s7_norc_max_patches: int = 25000
    # Allow excess Phase-2 forwards that do not fit in aw0_caps / pre_caps to spill cleanly back to
    # Phase 1 (parallelized across all P stages) instead of piling up onto stage P-1 `pre`.
    allow_p1_spill: bool = True
    # When True, force WindowShardPlan on Phase 1 / Phase 3 even when whole-mb coupled balancing
    # looks slightly cheaper (useful for pure WinPlan-only / zero-bubble ablations).
    force_winplan_sharding: bool = False

    def resolved_pre_caps(self) -> tuple[float, ...]:
        """Return resolved pre caps."""
        if self.pre_cap_ms is not None:
            if len(self.pre_cap_ms) != self.stages:
                raise ValueError(f"pre_cap_ms len {len(self.pre_cap_ms)} != stages {self.stages}")
            return self.pre_cap_ms
        if self.stages == 8:
            return DEFAULT_PRE_CAP_MS_P8
        return tuple(max(0.0, (s - self.stages // 2) * 350.0) for s in range(self.stages))

    def resolved_aw0_caps(self) -> tuple[float, ...]:
        """Return resolved aw0 caps."""
        if self.aw0_cap_ms is not None:
            if len(self.aw0_cap_ms) != self.stages:
                raise ValueError(f"aw0_cap_ms len {len(self.aw0_cap_ms)} != stages {self.stages}")
            return self.aw0_cap_ms
        if self.stages == 8:
            return DEFAULT_AW0_CAP_MS_P8
        # Generic linear scaling for arbitrary P (stage s has (P - 1 - s) round-trip gaps)
        return tuple(max(0.0, (self.stages - 1 - s) * 420.0) for s in range(self.stages))

    def resolved_bwd_caps(self) -> tuple[float, ...]:
        """Return resolved bwd caps."""
        if self.bwd_cap_ms is not None:
            if len(self.bwd_cap_ms) != self.stages:
                raise ValueError(f"bwd_cap_ms len {len(self.bwd_cap_ms)} != stages {self.stages}")
            return self.bwd_cap_ms
        if self.stages == 8:
            return DEFAULT_BWD_CAP_MS_P8
        return tuple(s * 480.0 for s in range(self.stages))

    def resolved_late_bwd_cap(self, bwd_caps: Sequence[float]) -> float:
        """Return resolved late bwd cap."""
        if self.late_bwd_cap_ms is not None:
            return float(self.late_bwd_cap_ms)
        if self.stages >= 2:
            return float(bwd_caps[1])
        return DEFAULT_LATE_BWD_CAP_MS


class DecoupledWinPlanPlanner:
    """Builds a hybrid coupled/decoupled + WinPlan ``StepSchedule`` from ``grid_thw``."""

    def __init__(self, cfg: DecoupledPlannerConfig | None = None) -> None:
        self.cfg = cfg or DecoupledPlannerConfig()
        self.P = self.cfg.stages
        self.m = self.cfg.microbatches
        # informational only
        self.owners: tuple[int, ...] = tuple(i % self.P for i in range(self.m))

    def _est_fwd_ms(self, patches: int) -> float:
        return (patches / 1000.0) * self.cfg.fwd_ms_per_kpatch

    def _est_coupled_bwd_ms(self, patches: int) -> float:
        return (patches / 1000.0) * self.cfg.coupled_bwd_ms_per_kpatch

    def _est_bwd_ms(self, patches: int) -> float:
        return (patches / 1000.0) * self.cfg.bwd_ms_per_kpatch

    def build_schedule(
        self, *, stage: int, grids_by_mb: Sequence[Sequence[tuple[int, int, int]]]
    ) -> StepSchedule:
        """Pure deterministic planner: identical output on every stage ``0..P-1``."""
        P, m = self.P, self.m
        if len(grids_by_mb) != m:
            raise ValueError(f"Expected {m} microbatch grids, got {len(grids_by_mb)}")

        patches_by_mb = [_mb_patches(g) for g in grids_by_mb]
        rows_by_mb = [p // 4 for p in patches_by_mb]
        empty_mbs = {j for j in range(m) if patches_by_mb[j] == 0}

        # ── 1. Phase 1 Forward (mb 0..P-1) ──────────────────────────────────
        # Auto-select between balanced WindowShardPlan (when Phase-1 packs have >5% skew, e.g.
        # variable-resolution image packs
        # or variable-length video) vs coupled whole-mb Phase 1 (when Phase-1 packs are already
        # uniform across all P stages — avoids extra forward recompute in end-of-pipeline
        # backward!).
        p1_mbs = [j for j in range(min(P, m)) if j not in empty_mbs]
        p1_skew = 1.0
        if len(p1_mbs) == P:
            p1_p = [patches_by_mb[j] for j in p1_mbs]
            p1_skew = max(p1_p) * P / sum(p1_p)
        elif p1_mbs:
            p1_skew = float(P)
        use_p1_winplan = bool(
            self.cfg.phase1_winplan
            and p1_mbs
            and (
                self.cfg.force_winplan_sharding or p1_skew > 1.05 or not self.cfg.hybrid_coupled_p2
            )
        )
        phase1_winplan: WindowShardPlan | None = None
        if use_p1_winplan:
            phase1_winplan = plan_window_subset(
                grids_by_mb, p1_mbs, P, balance_mode=self.cfg.balance_mode
            )

        # ── 2. Hybrid Coupled/Decoupled Phase-2 Backward + Forward Packing ──
        # Key performance insight (validated across skewed image and uniform video workloads):
        # - Coupled Phase-2 mb (fwd_owner == bwd_owner on S1..S7 using free `pre`/`aw0` + Offload v2
        # act):
        # consumes only ~18.5 ms/kpatch inside the precious `owner_b` bubble (saves -25% vs 24.5
        # ms/kpatch)!
        # - Decoupled mb (Phase-1 WinPlan mb 0..P-1, or Phase-2 mb whose fwd didn't fit on
        # bwd_owner):
        # runs `no_grad` F in S0/S1 `aw0` and fresh local `F+B` (~24.5 ms/kpatch) in `owner_b` or
        # 8-way P3!
        #   - Placing Phase-2 mbs (mb P..m-2) FIRST as coupled into S1..S7 maximizes bubble capacity
        # while keeping Phase-1 WinPlan (0..P-1) & Phase-3 WinPlan (trailing / overflow) 100%
        # balanced!
        pre_caps = list(self.cfg.resolved_pre_caps())
        aw0_caps = list(self.cfg.resolved_aw0_caps())
        bwd_caps = list(self.cfg.resolved_bwd_caps())
        late_cap = self.cfg.resolved_late_bwd_cap(bwd_caps)
        pre_used = [0.0] * P
        aw0_used = [0.0] * P
        aw0_count = [0] * P
        early_bwd_used = [0.0] * P
        late_bwd_used = [0.0] * P

        def _bwd_used(stage_idx: int) -> float:
            return early_bwd_used[stage_idx] + late_bwd_used[stage_idx]

        fwd_owner_p2: dict[int, int] = {}
        fwd_slot_p2: dict[int, str] = {}
        bwd_owner_by_mb: dict[int, int] = {}
        bwd_delivery_by_mb: dict[int, GradDelivery] = {}
        is_coupled_mb: dict[int, bool] = {}
        overflow_p3: list[int] = []

        non_empty_mbs = [j for j in range(m) if j not in empty_mbs]
        min_p3 = max(1, self.cfg.p3_tail_count)
        forced_p3: set[int] = set()
        for j in reversed(non_empty_mbs):
            if len(forced_p3) < min_p3 or j == m - 1:
                forced_p3.add(j)

        # Effective b_hook for non-early mbs on stage `target_stage`:
        # Must satisfy BOTH:
        #   1) S0 causality: B(mb_idx, 0) has completed before hook h (lim > mb_idx), AND
        # 2) Deadlock-free 1F1B exit: target_stage exited cooldown before S0 hook h (h >= P -
        # target_stage)!
        # Note: With dedicated non-blocking `_b_send_stream`, sending each late mb at its EARLIEST
        # safe hook `max(min_causal, P - target_stage)` (instead of clumping all 7 stages onto hook
        # 7)
        # lets S2..S7 receive their late gradient BEFORE S0 even starts B(31, 0), giving them
        # 1,000-2,500ms of extra overlap window while NEVER blocking S0!
        def _legal_b_hook(mb_idx: int, target_stage: int) -> int | None:
            if mb_idx >= m - 1:
                return None
            min_causal = max(0, mb_idx - m + P)
            min_exit = P - target_stage
            h = max(min_causal, min_exit, self.cfg.min_b_hook)
            if h > P - 1:
                return None
            lim = m - 1 if h == P - 1 else m - (P - 1) + h
            return h if mb_idx < lim else None

        # Available time after `b_hook = h` until `S0_llm_end`:
        # Each S0 cooldown backward B(k, 0) takes ~540 ms, so hook h has `(P - h) * 540 ms`
        # remaining!
        def _late_window_ms(h: int) -> float:
            return late_cap * max(1, P - h)

        def _fit_fwd_slot(stage_idx: int, f_ms: float) -> str | None:
            if stage_idx > 0 and pre_used[stage_idx] + f_ms <= pre_caps[stage_idx]:
                return "pre"
            if stage_idx < P - 1 and aw0_used[stage_idx] + f_ms <= aw0_caps[stage_idx]:
                return "aw0"
            return None

        def _hook_lead_ms(h: int) -> float:
            """Time (ms) remaining from S0 cooldown hook `h` until `S0_llm_end`."""
            if h >= P - 1:
                return late_cap
            return late_cap * (1.36 + 1.40 * (P - 2 - h))

        # Keep track of the LATEST hook assigned to each stage so `_late_window_ms(max_hook)` is
        # exact.
        stage_max_hook = [0] * P
        # P1 decoupled cooldown micro-chunk assignments:
        #   mb -> (bwd_owner, chunks, chunk_cuts, placements, grad_delivery)
        cd_specs_by_mb: dict[
            int, tuple[int, int, tuple[int, ...], tuple[BackwardPlacement, ...], GradDelivery]
        ] = {}

        # Step 2.0 (P1): Pack decoupled micro-chunks into free cooldown recv_backward gaps!
        # - S0 (`enable_s0_d0`): hooks 0..P-2 (local grad; S0 LLM peak ~58 GB has 23+ GB headroom).
        #   - S1..S(P-3) (`enable_remote_bd`): hooks remote_cd_min_hook..P-s-2 (fwd_relay grad;
        #     skipping hook 0 keeps ViT restore strictly inside cooldown after steady peak drops,
        #     and stage P-2 / S6 has only hook 0 so S6 stays at 0 cd_hooks!).
        if (self.cfg.enable_s0_d0 or self.cfg.enable_remote_bd) and sum(bwd_caps) > 0.0 and m > P:
            cd_pool = {
                j
                for j in non_empty_mbs
                if j < m - P
                and j not in forced_p3
                and len(grids_by_mb[j]) >= 1
                and patches_by_mb[j] <= self.cfg.norc_max_patches
                and not (phase1_winplan is None and self.cfg.hybrid_coupled_p2 and 1 <= j < P)
            }

            def _balanced_chunks(
                mb_idx: int, k_chunks: int
            ) -> tuple[tuple[int, ...], list[float]] | None:
                weights = [int(t) * int(h) * int(w) for t, h, w in grids_by_mb[mb_idx]]
                if len(weights) < k_chunks:
                    return None
                cuts = partition_minmax(weights, k_chunks)
                c_ms = [
                    (sum(weights[cuts[i] : cuts[i + 1]]) / 1000.0) * self.cfg.cd_chunk_ms_per_kpatch
                    for i in range(k_chunks)
                ]
                return tuple(cuts), c_ms

            def _fill_stage_cd(
                st_idx: int, slots: list[tuple[int, float]], *, allow_partial_ob: bool
            ) -> None:
                idx = 0
                while idx < len(slots) and cd_pool:
                    rem_h = len(slots) - idx
                    best_whole = None
                    for j in sorted(cd_pool):
                        for k_c in (1, 2, 3, 4):
                            if k_c > rem_h:
                                continue
                            res = _balanced_chunks(j, k_c)
                            if res is None:
                                continue
                            cuts, c_ms = res
                            if all(c_ms[k] <= slots[idx + k][1] for k in range(k_c)):
                                fill_ratio = sum(c_ms) / sum(slots[idx + k][1] for k in range(k_c))
                                # When partial owner_b fallback is disabled (S0, S1), avoid
                                # stranding a single
                                # orphan hook (rem_h - k_c == 1) so 7-hook S0 and 5-hook S1 achieve
                                # 100% fill!
                                avoid_orphan = 1 if (allow_partial_ob or (rem_h - k_c != 1)) else 0
                                score = (avoid_orphan, fill_ratio, sum(c_ms), -j)
                                if best_whole is None or score > best_whole[0]:
                                    best_whole = (score, j, k_c, cuts)
                    if best_whole is not None:
                        _, j, k_c, cuts = best_whole
                        pls = tuple(
                            BackwardPlacement(k, "cd_hook", slots[idx + k][0]) for k in range(k_c)
                        )
                        gd = (
                            GradDelivery("local")
                            if st_idx == 0
                            else GradDelivery("fwd_relay", carrier=j + P)
                        )
                        cd_specs_by_mb[j] = (st_idx, k_c, cuts, pls, gd)
                        cd_pool.remove(j)
                        idx += k_c
                        continue
                    if allow_partial_ob and st_idx >= 1 and rem_h >= 1:
                        best_part = None
                        for j in sorted(cd_pool):
                            for k_c in (2, 3, 4):
                                if k_c <= rem_h:
                                    continue
                                res = _balanced_chunks(j, k_c)
                                if res is None:
                                    continue
                                cuts, c_ms = res
                                rem_ob_ms = sum(c_ms[rem_h:])
                                if (
                                    all(c_ms[k] <= slots[idx + k][1] for k in range(rem_h))
                                    and early_bwd_used[st_idx] + rem_ob_ms <= bwd_caps[st_idx]
                                ):
                                    score = (sum(c_ms[:rem_h]), -rem_ob_ms, -j)
                                    if best_part is None or score > best_part[0]:
                                        best_part = (score, j, k_c, cuts, rem_ob_ms)
                        if best_part is not None:
                            _, j, k_c, cuts, rem_ob_ms = best_part
                            pls = tuple(
                                (
                                    BackwardPlacement(k, "cd_hook", slots[idx + k][0])
                                    if k < rem_h
                                    else BackwardPlacement(k, "owner_b", None)
                                )
                                for k in range(k_c)
                            )
                            gd = GradDelivery("fwd_relay", carrier=j + P)
                            cd_specs_by_mb[j] = (st_idx, k_c, cuts, pls, gd)
                            early_bwd_used[st_idx] += rem_ob_ms
                            cd_pool.remove(j)
                            idx += rem_h
                    break

            if self.cfg.enable_s0_d0 and P >= 2:
                _fill_stage_cd(
                    0,
                    [(h, self.cfg.cd_hook_cap_ms_s0) for h in range(P - 1)],
                    allow_partial_ob=False,
                )
            if self.cfg.enable_remote_bd and P >= 4:
                min_h = max(1, self.cfg.remote_cd_min_hook)
                for st_idx in range(1, P - 2):
                    min_h_s = max(min_h, self.cfg.s1_cd_min_hook) if st_idx == 1 else min_h
                    max_h = P - st_idx - 1
                    if min_h_s >= max_h:
                        continue
                    cap_s = (
                        min(self.cfg.cd_hook_cap_ms_remote, 140.0)
                        if st_idx == P - 3
                        else self.cfg.cd_hook_cap_ms_remote
                    )
                    # Keep S1's tight 500ms owner_b unfragmented (whole-mb cd_hooks only on S1)
                    _fill_stage_cd(
                        st_idx,
                        [(h, cap_s) for h in range(min_h_s, max_h)],
                        allow_partial_ob=(st_idx >= 2),
                    )

        use_knapsack_p0 = bool(
            self.cfg.owner_b_knapsack and P >= 4 and sum(bwd_caps) > 0.0 and m > P
        )

        if use_knapsack_p0:
            # Step 2A-1b (uniform Phase-1): reserve coupled Phase-1 mbs j in 1..P-1 first
            if phase1_winplan is None and self.cfg.hybrid_coupled_p2:
                for j in range(1, min(P, m)):
                    if j in empty_mbs or j in forced_p3 or j in cd_specs_by_mb or j + P >= m:
                        continue
                    bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                    if early_bwd_used[j] + bc_ms <= bwd_caps[j]:
                        bwd_owner_by_mb[j] = j
                        is_coupled_mb[j] = True
                        early_bwd_used[j] += bc_ms
                        bwd_delivery_by_mb[j] = GradDelivery("fwd_relay", carrier=j + P)

            rem_early = {
                j
                for j in non_empty_mbs
                if j < m - P
                and j not in forced_p3
                and j not in cd_specs_by_mb
                and j not in bwd_owner_by_mb
            }

            def _knapsack_pick(cands: list[int], cap_ms: float, max_norc_p: int) -> list[int]:
                if cap_ms < 50.0 or not cands:
                    return []
                cap_int = int(math.floor(cap_ms))
                if cap_int <= 0:
                    return []
                # Prefer norc-safe packs (<= max_norc_p) so oversized packs go to P3 WinPlan <=24K
                # chunking.
                # Ceiling weights (`math.ceil(cost)`) guarantee exact sum(cost) <= cap_int <= cap_ms
                # with ZERO
                # post-hoc item drops (no wasted ~480ms holes from rounding!).
                items = [
                    (j, int(math.ceil(self._est_bwd_ms(patches_by_mb[j]))))
                    for j in cands
                    if patches_by_mb[j] <= max_norc_p
                    and self._est_bwd_ms(patches_by_mb[j]) <= cap_ms
                ]
                if not items:
                    items = [
                        (j, int(math.ceil(self._est_bwd_ms(patches_by_mb[j]))))
                        for j in cands
                        if self._est_bwd_ms(patches_by_mb[j]) <= cap_ms
                    ]
                # Fast Python integer bitset 0/1 knapsack DP (< 0.1 ms for cap <= 3500, n <= 128)
                mask = (1 << (cap_int + 1)) - 1
                dp_bits = 1
                parent: dict[int, tuple[int, int]] = {}
                for idx_i, (_j, w) in enumerate(items):
                    if w <= 0 or w > cap_int:
                        continue
                    newly = ((dp_bits << w) & mask) & ~dp_bits
                    if newly:
                        dp_bits |= newly
                        # Record predecessor for every newly reachable sum
                        tmp = newly
                        while tmp:
                            lsb = tmp & -tmp
                            cur = lsb.bit_length() - 1
                            parent[cur] = (cur - w, idx_i)
                            tmp ^= lsb
                best_w = dp_bits.bit_length() - 1
                chosen: list[int] = []
                cur = best_w
                while cur > 0:
                    prev_w, idx_i = parent[cur]
                    chosen.append(items[idx_i][0])
                    cur = prev_w
                chosen.sort()
                return chosen

            early_tot_ms = sum(self._est_bwd_ms(patches_by_mb[j]) for j in rem_early)
            tot_rem_ob = sum(max(0.0, bwd_caps[s] - early_bwd_used[s]) for s in range(1, P))
            # Large-m (GBS 128/256): pack tightest stage S1 first so S1 hits ~99.5% fill with pure
            # fwd_relay!
            # Small-m (GBS 64): pack S(P-1)..S2 first so S1 stays open for late b_hook mbs (mb
            # m-P..m-2)!
            stage_order = (
                list(range(1, P)) if early_tot_ms >= tot_rem_ob else list(range(P - 1, 0, -1))
            )
            for s in stage_order:
                rem_cap = bwd_caps[s] - early_bwd_used[s]
                stage_norc_cap = (
                    min(self.cfg.norc_max_patches, self.cfg.s7_norc_max_patches)
                    if s == P - 1
                    else self.cfg.norc_max_patches
                )
                picked = _knapsack_pick(sorted(rem_early), rem_cap, stage_norc_cap)
                picked_tot_bd = sum(self._est_bwd_ms(patches_by_mb[j]) for j in picked)
                slack_for_couple = bwd_caps[s] - (early_bwd_used[s] + picked_tot_bd)
                for j in picked:
                    bd_ms = self._est_bwd_ms(patches_by_mb[j])
                    bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                    f_ms = self._est_fwd_ms(patches_by_mb[j])
                    delta_c = bc_ms - bd_ms
                    coupled = False
                    if self.cfg.hybrid_coupled_p2 and j >= P and delta_c <= slack_for_couple + 1e-6:
                        sl = _fit_fwd_slot(s, f_ms)
                        if sl == "pre" or (sl == "aw0" and (bc_ms <= bd_ms or s >= P // 2)):
                            coupled = True
                            slack_for_couple -= delta_c
                            fwd_owner_p2[j] = s
                            fwd_slot_p2[j] = sl
                            if sl == "pre":
                                pre_used[s] += f_ms
                            else:
                                aw0_used[s] += f_ms
                                aw0_count[s] += 1
                    early_bwd_used[s] += bc_ms if coupled else bd_ms
                    bwd_owner_by_mb[j] = s
                    is_coupled_mb[j] = coupled
                    bwd_delivery_by_mb[j] = GradDelivery("fwd_relay", carrier=j + P)
                    rem_early.remove(j)

            # Pack late b_hook candidates (m-P..m-2) into any remaining owner_b capacity via
            # ZERO-SPIN dynamic hook!
            late_candidates = sorted(
                [j for j in non_empty_mbs if (j + P >= m) and j not in forced_p3],
                key=lambda j: (-patches_by_mb[j], j),
            )
            for j in late_candidates:
                f_ms = self._est_fwd_ms(patches_by_mb[j])
                bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                bd_ms = self._est_bwd_ms(patches_by_mb[j])
                min_causal = max(0, j - m + P)
                best_choice = None
                for s in range(1, P):
                    if _bwd_used(s) + bd_ms > bwd_caps[s]:
                        continue
                    h_lo = max(min_causal, P - s, self.cfg.min_b_hook)
                    for h in range(h_lo, P):
                        if h == P - 1:
                            lim = m - 1
                        else:
                            lim = m - (P - 1) + h
                        if j >= lim:
                            continue
                        eff_h = max(stage_max_hook[s], h)
                        # Zero-spin invariant: stage s finishes its early work BEFORE S0 reaches
                        # hook h,
                        # and total late work finishes BEFORE S0_LLM_end!
                        if (
                            early_bwd_used[s] <= bwd_caps[s] - _hook_lead_ms(h) + 20.0
                            and late_bwd_used[s] + bd_ms <= _hook_lead_ms(eff_h) - 10.0
                        ):
                            rem = bwd_caps[s] - (_bwd_used(s) + bd_ms)
                            key = (rem, h, s)
                            if best_choice is None or key < best_choice[0]:
                                best_choice = (key, s, h)
                            break
                if best_choice is not None:
                    _, s, h = best_choice
                    coupled = False
                    if (
                        self.cfg.hybrid_coupled_p2
                        and j >= P
                        and _bwd_used(s) + bc_ms <= bwd_caps[s]
                        and late_bwd_used[s] + bc_ms
                        <= _hook_lead_ms(max(stage_max_hook[s], h)) - 10.0
                    ):
                        sl = _fit_fwd_slot(s, f_ms)
                        if sl == "pre" or (sl == "aw0" and (bc_ms <= bd_ms or s >= P // 2)):
                            coupled = True
                            fwd_owner_p2[j] = s
                            fwd_slot_p2[j] = sl
                            if sl == "pre":
                                pre_used[s] += f_ms
                            else:
                                aw0_used[s] += f_ms
                                aw0_count[s] += 1
                    late_bwd_used[s] += bc_ms if coupled else bd_ms
                    stage_max_hook[s] = max(stage_max_hook[s], h)
                    bwd_owner_by_mb[j] = s
                    is_coupled_mb[j] = coupled
                    bwd_delivery_by_mb[j] = GradDelivery("b_hook", b_hook=h)
                else:
                    overflow_p3.append(j)

            overflow_p3.extend(sorted(rem_early))
        else:
            # Legacy small-P / zero-bubble path (PP=2 35B, zero-bubble WinPlan,
            # owner_b_knapsack=False)
            late_candidates = [j for j in non_empty_mbs if (j + P >= m) and j not in forced_p3]
            late_candidates.sort(key=lambda j: (-patches_by_mb[j], j))

            for j in late_candidates:
                f_ms = self._est_fwd_ms(patches_by_mb[j])
                bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                bd_ms = self._est_bwd_ms(patches_by_mb[j])
                eligible_stages = [s for s in range(1, P) if _legal_b_hook(j, s) is not None]
                if not eligible_stages:
                    overflow_p3.append(j)
                    continue

                chosen: int | None = None
                coupled = False
                if self.cfg.hybrid_coupled_p2 and j >= P:
                    coupled_feas = []
                    for s in eligible_stages:
                        h_s = _legal_b_hook(j, s)
                        assert h_s is not None
                        eff_h = max(stage_max_hook[s], h_s)
                        if (
                            late_bwd_used[s] + bc_ms <= _late_window_ms(eff_h)
                            and _bwd_used(s) + bc_ms <= bwd_caps[s]
                        ):
                            sl = _fit_fwd_slot(s, f_ms)
                            if sl is not None:
                                coupled_feas.append((s, sl, h_s))
                    if coupled_feas:
                        chosen, sl, chosen_h = min(
                            coupled_feas, key=lambda triple: (triple[2], triple[0])
                        )
                        coupled = True
                        fwd_owner_p2[j] = chosen
                        fwd_slot_p2[j] = sl
                        if sl == "pre":
                            pre_used[chosen] += f_ms
                        else:
                            aw0_used[chosen] += f_ms
                            aw0_count[chosen] += 1
                        late_bwd_used[chosen] += bc_ms
                        stage_max_hook[chosen] = max(stage_max_hook[chosen], chosen_h)

                if chosen is None:
                    dec_feas = []
                    for s in eligible_stages:
                        h_s = _legal_b_hook(j, s)
                        assert h_s is not None
                        eff_h = max(stage_max_hook[s], h_s)
                        if (
                            late_bwd_used[s] + bd_ms <= _late_window_ms(eff_h)
                            and _bwd_used(s) + bd_ms <= bwd_caps[s]
                        ):
                            dec_feas.append((s, h_s))
                    if dec_feas:
                        chosen, chosen_h = min(dec_feas, key=lambda pair: (pair[1], pair[0]))
                        late_bwd_used[chosen] += bd_ms
                        stage_max_hook[chosen] = max(stage_max_hook[chosen], chosen_h)
                    else:
                        overflow_p3.append(j)
                        continue

                bwd_owner_by_mb[j] = chosen
                is_coupled_mb[j] = coupled
                b_hook = _legal_b_hook(j, chosen)
                assert b_hook is not None
                bwd_delivery_by_mb[j] = GradDelivery("b_hook", b_hook=b_hook)

            def _early_cap_ms(stage_idx: int) -> float:
                if late_bwd_used[stage_idx] > 0.0:
                    reserve = max(late_bwd_used[stage_idx], late_cap)
                    return max(0.0, bwd_caps[stage_idx] - reserve)
                return bwd_caps[stage_idx]

            if phase1_winplan is None and self.cfg.hybrid_coupled_p2:
                for j in range(1, min(P, m)):
                    if (
                        j in empty_mbs
                        or j in forced_p3
                        or j in bwd_owner_by_mb
                        or j in cd_specs_by_mb
                        or j + P >= m
                    ):
                        continue
                    bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                    if early_bwd_used[j] + bc_ms <= _early_cap_ms(j):
                        bwd_owner_by_mb[j] = j
                        is_coupled_mb[j] = True
                        early_bwd_used[j] += bc_ms
                        bwd_delivery_by_mb[j] = GradDelivery("fwd_relay", carrier=j + P)

            early_p2_candidates = [
                j
                for j in non_empty_mbs
                if P <= j < m - P and j not in forced_p3 and j not in cd_specs_by_mb
            ]
            early_p2_candidates.sort(key=lambda j: (-patches_by_mb[j], j))

            for j in early_p2_candidates:
                f_ms = self._est_fwd_ms(patches_by_mb[j])
                bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                bd_ms = self._est_bwd_ms(patches_by_mb[j])

                chosen = None
                coupled = False
                if self.cfg.hybrid_coupled_p2:
                    coupled_feas = []
                    for s in range(1, P):
                        if early_bwd_used[s] + bc_ms <= _early_cap_ms(s):
                            sl = _fit_fwd_slot(s, f_ms)
                            if sl is not None:
                                coupled_feas.append((s, sl))
                    if coupled_feas:
                        chosen, sl = min(
                            coupled_feas,
                            key=lambda pair: (
                                _early_cap_ms(pair[0]) - (early_bwd_used[pair[0]] + bc_ms),
                                -pair[0],
                            ),
                        )
                        coupled = True
                        fwd_owner_p2[j] = chosen
                        fwd_slot_p2[j] = sl
                        if sl == "pre":
                            pre_used[chosen] += f_ms
                        else:
                            aw0_used[chosen] += f_ms
                            aw0_count[chosen] += 1
                        early_bwd_used[chosen] += bc_ms

                if chosen is None:
                    dec_feas = [
                        s for s in range(1, P) if early_bwd_used[s] + bd_ms <= _early_cap_ms(s)
                    ]
                    if dec_feas:
                        chosen = min(
                            dec_feas,
                            key=lambda s: (_early_cap_ms(s) - (early_bwd_used[s] + bd_ms), -s),
                        )
                        early_bwd_used[chosen] += bd_ms
                    else:
                        best_s = max(
                            range(1, P),
                            key=lambda s: (_early_cap_ms(s) - (early_bwd_used[s] + bd_ms), s),
                        )
                        overflow_ms = (early_bwd_used[best_s] + bd_ms) - _early_cap_ms(best_s)
                        if late_bwd_used[best_s] == 0.0 and overflow_ms <= bd_ms / P:
                            chosen = best_s
                            early_bwd_used[chosen] += bd_ms
                        else:
                            overflow_p3.append(j)
                            continue

                bwd_owner_by_mb[j] = chosen
                is_coupled_mb[j] = coupled
                bwd_delivery_by_mb[j] = GradDelivery("fwd_relay", carrier=j + P)

            p1_candidates = [
                j
                for j in non_empty_mbs
                if j < P
                and j not in forced_p3
                and j not in bwd_owner_by_mb
                and j not in cd_specs_by_mb
            ]
            p1_candidates.sort(key=lambda j: (-patches_by_mb[j], j))

            for j in p1_candidates:
                bc_ms = self._est_coupled_bwd_ms(patches_by_mb[j])
                bd_ms = self._est_bwd_ms(patches_by_mb[j])
                if phase1_winplan is None and self.cfg.hybrid_coupled_p2 and 1 <= j < P:
                    if early_bwd_used[j] + bc_ms <= _early_cap_ms(j):
                        bwd_owner_by_mb[j] = j
                        is_coupled_mb[j] = True
                        early_bwd_used[j] += bc_ms
                        bwd_delivery_by_mb[j] = GradDelivery("fwd_relay", carrier=j + P)
                        continue
                dec_feas = [s for s in range(1, P) if early_bwd_used[s] + bd_ms <= _early_cap_ms(s)]
                if dec_feas:
                    chosen = min(
                        dec_feas, key=lambda s: (_early_cap_ms(s) - (early_bwd_used[s] + bd_ms), -s)
                    )
                else:
                    best_s = max(
                        range(1, P),
                        key=lambda s: (_early_cap_ms(s) - (early_bwd_used[s] + bd_ms), s),
                    )
                    overflow_ms = (early_bwd_used[best_s] + bd_ms) - _early_cap_ms(best_s)
                    if late_bwd_used[best_s] == 0.0 and overflow_ms <= bd_ms / P:
                        chosen = best_s
                    else:
                        overflow_p3.append(j)
                        continue
                bwd_owner_by_mb[j] = chosen
                is_coupled_mb[j] = False
                early_bwd_used[chosen] += bd_ms
                bwd_delivery_by_mb[j] = GradDelivery("fwd_relay", carrier=j + P)

        bwd_used = [_bwd_used(s) for s in range(P)]

        # Step 2C: Place remaining unplaced Phase-2 forwards (decoupled + forced P3 mbs >= P) into
        # aw0/pre!
        # Balance across BOTH `aw0` (S0..S(P-2)) and `pre` (S1..S(P-1) with pre_cap > 0) by MAX
        # REMAINING
        # HEADROOM (`cap - (used + cost)`, tie-breaking toward `aw0` and smaller `s` for fewer
        # embedding hops).
        # This uses free S4..S7 `pre` bubbles (~2.2s total) without activation offload, keeps S0/S1
        # `aw0` well
        # below 88% utilization, and spills cleanly to Phase 1 whenever total bubble capacity is
        # exceeded.
        spilled_p1_mbs: list[int] = []
        allow_p1_spill = self.cfg.allow_p1_spill
        step2c_placed: list[tuple[int, int, str, float]] = []
        for j in range(P, m):
            if j in empty_mbs or j in fwd_owner_p2:
                continue
            cost = self._est_fwd_ms(patches_by_mb[j])
            chosen_slot: tuple[int, str] | None = None
            best_key: tuple[float, int, int] | None = None
            for s in range(P - 1):
                if aw0_caps[s] <= 0.0:
                    continue
                if (
                    s == 0
                    and self.cfg.s0_max_aw0_mbs is not None
                    and aw0_count[0] >= self.cfg.s0_max_aw0_mbs
                ):
                    continue
                new_u = aw0_used[s] + cost
                if new_u <= aw0_caps[s]:
                    # Lowest post-placement utilization across all aw0 & pre buckets (tie-break: aw0
                    # first, smaller s)
                    key = (new_u / aw0_caps[s], 0, s)
                    if best_key is None or key < best_key:
                        best_key = key
                        chosen_slot = (s, "aw0")
            if self.cfg.hybrid_coupled_p2:
                for s in range(1, P):
                    if pre_caps[s] <= 0.0:
                        continue
                    new_u = pre_used[s] + cost
                    if new_u <= pre_caps[s]:
                        key = (new_u / pre_caps[s], 1, s)
                        if best_key is None or key < best_key:
                            best_key = key
                            chosen_slot = (s, "pre")
            if chosen_slot is None:
                # Fallback to free `pre` bubbles only if all `aw0` bubbles are full
                for s in range(1, P):
                    if pre_caps[s] > 0.0 and pre_used[s] + cost <= pre_caps[s]:
                        chosen_slot = (s, "pre")
                        break
            if chosen_slot is not None:
                chosen_s, sl_name = chosen_slot
                fwd_owner_p2[j] = chosen_s
                fwd_slot_p2[j] = sl_name
                if sl_name == "aw0":
                    aw0_used[chosen_s] += cost
                    aw0_count[chosen_s] += 1
                else:
                    pre_used[chosen_s] += cost
                step2c_placed.append((j, chosen_s, sl_name, cost))
                continue
            if allow_p1_spill:
                spilled_p1_mbs.append(j)
            else:
                best_aw0 = max(range(P - 1), key=lambda s: aw0_caps[s] - aw0_used[s])
                if aw0_caps[best_aw0] - aw0_used[best_aw0] > -200.0:
                    fwd_owner_p2[j] = best_aw0
                    fwd_slot_p2[j] = "aw0"
                    aw0_used[best_aw0] += cost
                    aw0_count[best_aw0] += 1
                else:
                    fwd_owner_p2[j] = P - 1
                    fwd_slot_p2[j] = "pre"
                    pre_used[P - 1] += cost

        # For small-P uniform workloads (e.g., PP=2 uniform video), if spilling left an odd count of
        # Phase-1+Phase-3 mbs so whole-mb coupled balancing would fail by 1 mb, returning the last
        # decoupled Step-2C bubble forward to Phase 1 makes BOTH Phase 1 and Phase 3 100% balanced
        # AND coupled (saving ~5.5 ms/kpatch * 10+ mbs >> 1 bubble forward)!
        if spilled_p1_mbs and self.cfg.hybrid_coupled_p2 and step2c_placed:
            p3_set_chk = forced_p3 | set(overflow_p3)
            cur_p1_all = sorted(set(p1_mbs) | set(spilled_p1_mbs))
            cur_p1_p3 = [j for j in cur_p1_all if j in p3_set_chk]
            all_uniform = len({patches_by_mb[j] for j in non_empty_mbs}) == 1
            if all_uniform and (len(cur_p1_all) % P != 0 or len(cur_p1_p3) % P != 0):
                # Pop at most (P - 1) Step-2C placements until both counts are multiples of P
                while step2c_placed and (len(cur_p1_all) % P != 0 or len(cur_p1_p3) % P != 0):
                    j_pop, s_pop, sl_pop, c_pop = step2c_placed.pop()
                    fwd_owner_p2.pop(j_pop, None)
                    fwd_slot_p2.pop(j_pop, None)
                    if sl_pop == "aw0":
                        aw0_used[s_pop] = max(0.0, aw0_used[s_pop] - c_pop)
                        aw0_count[s_pop] = max(0, aw0_count[s_pop] - 1)
                    else:
                        pre_used[s_pop] = max(0.0, pre_used[s_pop] - c_pop)
                    spilled_p1_mbs.append(j_pop)
                    cur_p1_all = sorted(set(p1_mbs) | set(spilled_p1_mbs))
                    cur_p1_p3 = [j for j in cur_p1_all if j in p3_set_chk]

        # Recompute Phase-1 & Phase-3 coupled/winplan decisions when mbs spilled into Phase 1.
        # For small-P uniform batches (e.g. PP=2 uniform video), keeping spilled (Phase-1 + Phase-3)
        # mbs
        # COUPLED (`fwd_owner == bwd_owner`, balanced across `0..P-1`) eliminates redundant ViT
        # forward
        # recompute in Phase 3 while still hiding bubble mbs in `aw0`/`pre`/`owner_b`!
        all_p1_mbs = sorted(set(p1_mbs) | set(spilled_p1_mbs))
        p3_mbs = sorted(forced_p3 | set(overflow_p3))
        p1_and_p3_coupled: dict[int, int] = {}
        if spilled_p1_mbs:
            # Check if whole-mb greedy load balance across P stages achieves <= 5% skew on
            # all_p1_mbs
            p1_stage_load = [0] * P
            fixed_p1_own: dict[int, int] = {}
            for j in all_p1_mbs:
                if j in bwd_owner_by_mb and is_coupled_mb.get(j, False):
                    fixed_p1_own[j] = bwd_owner_by_mb[j]
                    p1_stage_load[bwd_owner_by_mb[j]] += patches_by_mb[j]
            free_p1 = [j for j in all_p1_mbs if j not in fixed_p1_own]
            free_p1.sort(key=lambda j: (-patches_by_mb[j], j))
            cand_own = dict(fixed_p1_own)
            for j in free_p1:
                best_st = min(range(P), key=lambda st: (p1_stage_load[st], st))
                cand_own[j] = best_st
                p1_stage_load[best_st] += patches_by_mb[j]
            tot_p1_p = sum(p1_stage_load)
            whole_p1_skew = (max(p1_stage_load) * P / tot_p1_p) if tot_p1_p > 0 else 1.0

            p3_set = set(p3_mbs)
            p1_p3_mbs = [j for j in all_p1_mbs if j in p3_set]
            p3_only_mbs = [j for j in p3_mbs if j not in cand_own]
            if self.cfg.hybrid_coupled_p2 and not self.cfg.force_winplan_sharding:
                p3_load = [0] * P
                for j in p1_p3_mbs:
                    p3_load[cand_own[j]] += patches_by_mb[j]
                tot_p3_coupled = sum(p3_load)
                p3_coupled_skew = (max(p3_load) * P / tot_p3_coupled) if tot_p3_coupled > 0 else 1.0
                p3_only_p = sum(patches_by_mb[j] for j in p3_only_mbs)
                # Exact time comparison: coupled avoids re-running ViT F inside Phase 3
                # (`coupled_bwd` 18.5
                # vs decoupled `bwd` 24.0 ms/kpatch), so whole-mb coupled is strictly faster
                # whenever its
                # P1+P3 makespan beats WinPlan's decoupled makespan!
                coupled_ms = (
                    (max(p1_stage_load) / 1000.0) * self.cfg.fwd_ms_per_kpatch
                    + (max(p3_load) / 1000.0) * self.cfg.coupled_bwd_ms_per_kpatch
                    + ((p3_only_p / max(1, P)) / 1000.0) * self.cfg.bwd_ms_per_kpatch
                )
                winplan_ms = ((tot_p1_p / max(1, P)) / 1000.0) * self.cfg.fwd_ms_per_kpatch + (
                    ((tot_p3_coupled + p3_only_p) / max(1, P)) / 1000.0
                ) * self.cfg.bwd_ms_per_kpatch
                all_uniform_batch = len({patches_by_mb[j] for j in non_empty_mbs}) == 1
                # Only force whole-mb coupled P1->P3 over WinPlan when either:
                #   1) batch is 100% uniform (e.g. PP=2 fixed-frame video, zero skew), OR
                #   2) coupled makespan strictly beats WinPlan decoupled norc makespan!
                # Avoids non-uniform large-GBS batches forcing slower Phase-1->Phase-3 recompute.
                use_coupled = (
                    all_uniform_batch and whole_p1_skew <= 1.05 and p3_coupled_skew <= 1.05
                ) or (coupled_ms <= winplan_ms)
                if use_coupled:
                    phase1_winplan = None
                    p1_and_p3_coupled = cand_own
                    p3_win_mbs = p3_only_mbs
                else:
                    phase1_winplan = (
                        plan_window_subset(
                            grids_by_mb, all_p1_mbs, P, balance_mode=self.cfg.balance_mode
                        )
                        if self.cfg.phase1_winplan
                        else None
                    )
                    p3_win_mbs = p3_mbs
            else:
                phase1_winplan = (
                    plan_window_subset(
                        grids_by_mb, all_p1_mbs, P, balance_mode=self.cfg.balance_mode
                    )
                    if self.cfg.phase1_winplan
                    else None
                )
                p3_win_mbs = p3_mbs
        else:
            p3_win_mbs = p3_mbs

        phase3_winplan: WindowShardPlan | None = None
        if self.cfg.phase3_winplan and p3_win_mbs:
            phase3_winplan = plan_window_subset(
                grids_by_mb, p3_win_mbs, P, balance_mode=self.cfg.balance_mode
            )

        # ── 4. Assemble MicrobatchSpecs + StepSchedule ──────────────────────
        p1_set = set(all_p1_mbs)
        p3_wp_set = set(phase3_winplan.mbs) if phase3_winplan is not None else set()
        specs: list[MicrobatchSpec] = []
        for j in range(m):
            if j in empty_mbs:
                specs.append(
                    MicrobatchSpec(mb=j, owner=0, empty=True, grad_delivery=GradDelivery("empty"))
                )
                continue

            is_p1 = j in p1_set
            if is_p1:
                fwd_slot = "phase1"
                if phase1_winplan is not None:
                    fwd_own = 0
                elif j in p1_and_p3_coupled:
                    fwd_own = p1_and_p3_coupled[j]
                else:
                    fwd_own = j % P
                emb_carrier = None
            else:
                fwd_slot = fwd_slot_p2[j]
                fwd_own = fwd_owner_p2[j]
                emb_carrier = None if fwd_own == 0 else (j - P)

            k_chunks = 1
            c_cuts: tuple[int, ...] | None = None
            if j in cd_specs_by_mb:
                b_own, k_chunks, c_cuts, placements, gd = cd_specs_by_mb[j]
                is_decoupled = True
            elif j in bwd_owner_by_mb:
                b_own = bwd_owner_by_mb[j]
                gd = bwd_delivery_by_mb[j]
                placements = (BackwardPlacement(0, "owner_b", gd.b_hook),)
                is_decoupled = not is_coupled_mb.get(j, False)
            elif j not in p3_wp_set and is_p1 and j in p1_and_p3_coupled:
                # Coupled Phase-1 forward + Phase-3 backward (Offload v2 saves activations, zero F
                # recompute!)
                b_own = fwd_own
                gd = GradDelivery("local") if b_own == 0 else GradDelivery("p3")
                placements = (BackwardPlacement(0, "p3"),)
                is_decoupled = False
            else:
                # Phase 3 decoupled microbatch (handled via phase3_winplan if enabled, else single
                # owner = j % P)
                b_own = 0 if j in p3_wp_set else (j % P)
                gd = GradDelivery("local") if b_own == 0 else GradDelivery("p3")
                placements = (BackwardPlacement(0, "p3"),)
                is_decoupled = True

            specs.append(
                MicrobatchSpec(
                    mb=j,
                    owner=fwd_own,
                    bwd_owner=b_own,
                    decoupled=is_decoupled,
                    forward_slot=fwd_slot,
                    emb_carrier=emb_carrier,
                    grad_delivery=gd,
                    chunks=k_chunks,
                    chunk_placements=placements,
                    chunk_cuts=c_cuts,
                    keep_activations_on_device=False,
                )
            )

        sched = StepSchedule(
            stages=P,
            microbatches=m,
            specs=tuple(specs),
            p3_peer_order=tuple(range(1, P)),
            ready_first_owner_b=True,
            phase1_winplan=phase1_winplan,
            phase3_winplan=phase3_winplan,
            metadata={
                "planner": "decoupled_winplan",
                "packed_rows": tuple(rows_by_mb),
                "pre_used_ms": [round(x, 1) for x in pre_used],
                "aw0_used_ms": [round(x, 1) for x in aw0_used],
                "bwd_used_ms": [round(x, 1) for x in bwd_used],
                "late_bwd_used_ms": [round(x, 1) for x in late_bwd_used],
                "coupled_mbs": sorted(j for j, c in is_coupled_mb.items() if c),
                "cd_hook_mbs": sorted(cd_specs_by_mb),
                "cd_hook_chunks": sum(
                    sum(1 for pl in vals[3] if pl.where == "cd_hook")
                    for vals in cd_specs_by_mb.values()
                ),
                "p3_mbs": list(p3_mbs),
            },
        )
        validate_schedule(sched)
        return sched

    def __call__(self, all_batches: list[dict], transport: Any, step_num: int) -> StepSchedule:
        """Build a validated :class:`StepSchedule` from per-microbatch visual metadata."""
        grids_by_mb: list[tuple[tuple[int, int, int], ...]] = []
        for b in all_batches:
            # 1. Explicit host-side visual grid geometry (avoids D2H sync)
            host_grids = b.get("visual_grids")
            if host_grids is not None:
                grids_by_mb.append(tuple(tuple(int(x) for x in g) for g in host_grids))
                continue
            # 2. Extract grid_thw from modality_inputs dict (or derive unit grids from tensor rows)
            mi = b.get("modality_inputs") or {}
            found: tuple[tuple[int, int, int], ...] = ()
            for mod in mi.values():
                if not mod:
                    continue
                for v in mod.values():
                    if isinstance(v, dict) and v.get("grid_thw") is not None:
                        g_tensor = v["grid_thw"]
                        g_list = (
                            g_tensor.tolist() if hasattr(g_tensor, "tolist") else list(g_tensor)
                        )
                        found = tuple(tuple(int(x) for x in g) for g in g_list)
                        break
                    if hasattr(v, "shape") and v.ndim >= 2:
                        # Generic fixed-size image tensor (e.g. [B, C, H, W] or [N, rows, D])
                        n_items = int(v.shape[0])
                        found = tuple((1, 2, 2) for _ in range(n_items))
                        break
            grids_by_mb.append(found)
        return self.build_schedule(stage=transport.stage, grids_by_mb=grids_by_mb)
