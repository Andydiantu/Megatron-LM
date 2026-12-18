# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python window-level visual sharding primitives (shared by image packs and video frames).

Partitions all visual entries across a chosen subset of microbatches (e.g., Phase 1
``mb 0..P-1`` or Phase 3 tail microbatches) into ``P`` balanced contiguous segments
using exact ``partition_minmax`` (binary search + greedy fill).

- For image packs (``t == 1`` per image), each image is atomic.
- For video samples (``t > 1`` temporal patches), a video may be cut cleanly
  at any temporal-patch boundary because Qwen3-VL ViT attention is per-frame and
  spatial-merged output rows are contiguous along ``t``.

Every PP rank sees the exact same host ``grid_thw`` metadata for its replica, so all
``P`` ranks derive an identical ``WindowShardPlan`` with zero control-plane communication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

MERGE_SIZE = 2  # Qwen3-VL 2x2 spatial patch merger: output_rows = t*h*w // 4


def frame_weight(h: int, w: int, mode: str = "patches") -> int:
    """Return load weight of a single temporal frame (``t == 1``) with ``h * w`` patches."""
    p = int(h) * int(w)
    if mode == "patches":
        return p
    if mode == "cost":
        return p + (p * p) // 6600
    if mode == "images":
        return 1
    raise ValueError(f"Unknown winplan balance mode: {mode!r}")


def partition_minmax(weights: Sequence[int], parts: int) -> list[int]:
    """Exact contiguous ``parts``-way partition minimizing the maximum part weight.

    Returns cut indices ``cuts[0]=0 <= cuts[1] <= ... <= cuts[parts]=len(weights)``.
    Deterministic pure function of ``(weights, parts)``.
    """
    n = len(weights)
    if parts <= 0:
        raise ValueError(f"parts must be >= 1, got {parts}")
    if n == 0:
        return [0] * (parts + 1)

    def _split(cap: int) -> list[int] | None:
        cuts = [0]
        i = 0
        for p in range(parts):
            rem_parts = parts - p - 1
            if i == n:
                cuts.append(n)
                continue
            acc = 0
            start = i
            while i < n:
                # Preserve non-empty parts when enough items remain and we already took >= 1
                if i > start and (n - i) <= rem_parts:
                    break
                w = weights[i]
                if i > start and acc + w > cap:
                    break
                if i == start and w > cap:
                    return None
                acc += w
                i += 1
            cuts.append(i)
        return cuts if i == n else None

    lo = max(weights)
    hi = sum(weights)
    best: list[int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        res = _split(mid)
        if res is not None:
            best = res
            hi = mid - 1
        else:
            lo = mid + 1
    assert best is not None
    return best


@dataclass(frozen=True)
class WinSegment:
    """One contiguous slice of a single ``grid_thw`` entry belonging to a stage's window shard."""

    mb: int
    entry_idx: int  # index into that microbatch's grid_thw list
    t_lo: int
    t_hi: int
    h: int
    w: int
    patch_lo: int  # start patch offset inside mb's flattened pixel_values
    patch_hi: int  # end patch offset inside mb's flattened pixel_values
    row_lo: int  # start embedding-row offset inside mb's flattened visual embeddings
    row_hi: int  # end embedding-row offset inside mb's flattened visual embeddings

    @property
    def t(self) -> int:
        """Return t."""
        return self.t_hi - self.t_lo

    @property
    def patches(self) -> int:
        """Return patches."""
        return self.patch_hi - self.patch_lo

    @property
    def rows(self) -> int:
        """Return rows."""
        return self.row_hi - self.row_lo


@dataclass(frozen=True)
class WindowShardPlan:
    """Complete, validated window partition across ``stages`` ranks for a subset of microbatches."""

    stages: int
    mbs: tuple[int, ...]  # ordered microbatch indices covered by this window
    mb_rows: tuple[int, ...]  # output embedding rows per mb in ``mbs`` (same order)
    slot_segments: tuple[tuple[WinSegment, ...], ...]  # length == stages
    slot_rows: tuple[int, ...]  # output embedding rows per stage (sum == sum(mb_rows))
    slot_patches: tuple[int, ...]  # input patch rows per stage
    slot_weights: tuple[int, ...]  # load weight per stage
    total_rows: int

    def mb_row_offsets(self) -> dict[int, tuple[int, int]]:
        """Map each ``mb`` in ``self.mbs`` to its ``[start, end)`` window slice."""
        out: dict[int, tuple[int, int]] = {}
        cur = 0
        for mb, r in zip(self.mbs, self.mb_rows):
            out[mb] = (cur, cur + r)
            cur += r
        return out

    def slot_row_offsets(self) -> list[tuple[int, int]]:
        """Map each stage ``0..stages-1`` to its ``[start, end)`` window slice."""
        out: list[tuple[int, int]] = []
        cur = 0
        for r in self.slot_rows:
            out.append((cur, cur + r))
            cur += r
        return out

    def max_over_ideal(self) -> float:
        """Return max over ideal."""
        tot = sum(self.slot_weights)
        if tot == 0:
            return 1.0
        return max(self.slot_weights) * self.stages / tot


def plan_window_subset(
    grids_by_mb: Sequence[Sequence[tuple[int, int, int]]],
    mbs: Sequence[int],
    num_stages: int,
    *,
    balance_mode: str = "patches",
    spatial_merge_size: int = MERGE_SIZE,
) -> WindowShardPlan:
    """Partition visual entries of ``mbs`` across ``num_stages`` into balanced segments.

    Args:
        grids_by_mb: For every logical microbatch ``0..m-1`` in this replica, a sequence of
            ``(t, h, w)`` tuples (may be empty for text-only microbatches).
        mbs: Ordered microbatch indices to include in this window (e.g. ``range(8)`` for Phase 1
            or ``(29, 30, 31)`` for Phase 3).
        num_stages: Number of PP stages (``P``).
        balance_mode: ``"patches"`` | ``"cost"`` | ``"images"``.
    """
    ordered_mbs = tuple(int(j) for j in mbs)
    if num_stages <= 0:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    if len(set(ordered_mbs)) != len(ordered_mbs):
        raise ValueError(f"Duplicate microbatch in window subset: {ordered_mbs}")

    # Expand every (mb, entry) into frame-level atomic units (t == 1 each)
    # Each unit stores (mb, entry_idx, t_idx, h, w, p_lo, p_hi, r_lo, r_hi, weight)
    units: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    mb_rows_list: list[int] = []
    for mb in ordered_mbs:
        g_list = grids_by_mb[mb]
        p_off = 0
        r_off = 0
        for e_idx, (t, h, w) in enumerate(g_list):
            t, h, w = int(t), int(h), int(w)
            if (
                t <= 0
                or h <= 0
                or w <= 0
                or (h % spatial_merge_size) != 0
                or (w % spatial_merge_size) != 0
            ):
                raise ValueError(f"Invalid grid_thw {(t, h, w)} at mb={mb} entry={e_idx}")
            frame_p = h * w
            frame_r = frame_p // (spatial_merge_size * spatial_merge_size)
            wt = frame_weight(h, w, balance_mode)
            for ti in range(t):
                units.append(
                    (mb, e_idx, ti, h, w, p_off, p_off + frame_p, r_off, r_off + frame_r, wt)
                )
                p_off += frame_p
                r_off += frame_r
        mb_rows_list.append(r_off)

    weights = [u[9] for u in units]
    cuts = partition_minmax(weights, num_stages)

    slot_segs: list[tuple[WinSegment, ...]] = []
    slot_rows: list[int] = []
    slot_patches: list[int] = []
    slot_weights: list[int] = []

    for s in range(num_stages):
        lo, hi = cuts[s], cuts[s + 1]
        segs: list[WinSegment] = []
        s_rows = 0
        s_patches = 0
        s_wt = 0
        for u in units[lo:hi]:
            mb, e_idx, ti, h, w, p_lo, p_hi, r_lo, r_hi, wt = u
            if segs and segs[-1].mb == mb and segs[-1].entry_idx == e_idx and segs[-1].t_hi == ti:
                prev = segs[-1]
                segs[-1] = WinSegment(
                    mb=mb,
                    entry_idx=e_idx,
                    t_lo=prev.t_lo,
                    t_hi=ti + 1,
                    h=h,
                    w=w,
                    patch_lo=prev.patch_lo,
                    patch_hi=p_hi,
                    row_lo=prev.row_lo,
                    row_hi=r_hi,
                )
            else:
                segs.append(
                    WinSegment(
                        mb=mb,
                        entry_idx=e_idx,
                        t_lo=ti,
                        t_hi=ti + 1,
                        h=h,
                        w=w,
                        patch_lo=p_lo,
                        patch_hi=p_hi,
                        row_lo=r_lo,
                        row_hi=r_hi,
                    )
                )
            s_rows += r_hi - r_lo
            s_patches += p_hi - p_lo
            s_wt += wt
        slot_segs.append(tuple(segs))
        slot_rows.append(s_rows)
        slot_patches.append(s_patches)
        slot_weights.append(s_wt)

    total_rows = sum(mb_rows_list)
    if sum(slot_rows) != total_rows:
        raise RuntimeError(
            f"WindowShardPlan row conservation failed: {sum(slot_rows)} != {total_rows}"
        )

    return WindowShardPlan(
        stages=num_stages,
        mbs=ordered_mbs,
        mb_rows=tuple(mb_rows_list),
        slot_segments=tuple(slot_segs),
        slot_rows=tuple(slot_rows),
        slot_patches=tuple(slot_patches),
        slot_weights=tuple(slot_weights),
        total_rows=total_rows,
    )


def slice_visual_tensors_for_slot(
    pixel_values_by_mb: Sequence, grid_thw_by_mb: Sequence, plan: WindowShardPlan, slot: int
) -> tuple[Any, Any]:
    """Slice and concatenate visual inputs assigned to ``slot`` by a :class:`WindowShardPlan`.

    Works on CPU or CUDA tensors with patch-packed layout ``(total_patches, ...)`` and
    ``grid_thw`` of shape ``(num_images, 3)``. Returns ``(pixel_values, grid_thw)`` where
    empty slots yield zero-row tensors preserving dtype/device and trailing dimensions.
    """
    import torch

    segs = plan.slot_segments[slot]
    if not segs:
        ref_pv = next((t for t in pixel_values_by_mb if t is not None and t.numel() > 0), None)
        ref_g = next((g for g in grid_thw_by_mb if g is not None and g.numel() > 0), None)
        pv_tail = tuple(ref_pv.shape[1:]) if ref_pv is not None else (1,)
        pv_dtype = ref_pv.dtype if ref_pv is not None else torch.float32
        pv_dev = ref_pv.device if ref_pv is not None else torch.device("cpu")
        g_dtype = ref_g.dtype if ref_g is not None else torch.long
        g_dev = ref_g.device if ref_g is not None else pv_dev
        return (
            torch.empty((0, *pv_tail), dtype=pv_dtype, device=pv_dev),
            torch.empty((0, 3), dtype=g_dtype, device=g_dev),
        )

    pv_parts = []
    g_parts = []
    for seg in segs:
        pv_parts.append(pixel_values_by_mb[seg.mb][seg.patch_lo : seg.patch_hi])
        g_parts.append((seg.t, seg.h, seg.w))
    pv_out = torch.cat(pv_parts, dim=0) if len(pv_parts) > 1 else pv_parts[0].contiguous()
    ref_g = grid_thw_by_mb[segs[0].mb]
    g_out = torch.tensor(g_parts, dtype=ref_g.dtype, device=ref_g.device)
    return pv_out, g_out
