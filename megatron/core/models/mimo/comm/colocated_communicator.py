# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from megatron.core.hyper_comm_grid import HyperCommGrid


@dataclass
class SliceInfo:
    """Batch dimension slice information for a rank's data partition."""

    start: int
    size: int


class BridgeDirection(str, Enum):
    """Which side of the bridge scales up, if any.

    ``FAN_IN`` — src has more DP replicas than dest; forward all-gathers
    src outputs along the batch dim, backward narrows the sibling dest
    gradient down to this src rank's slot.

    ``FAN_OUT`` — dest has more DP replicas; forward narrows, backward
    all-gathers across the sibling dest DP ranks (the adjoint of narrow
    is not zero-pad-and-scatter because every dest rank consumes a
    different slice of the same src activation).

    ``EQUAL`` — matching DP; the bridge is a pure passthrough.
    """

    FAN_IN = "fan_in"
    FAN_OUT = "fan_out"
    EQUAL = "equal"


class ColocatedBridgeCommunicator:
    """Bridges tensors between colocated modules with different TP/DP layouts.

    Default ``dim_mapping`` assumes 3D ``(b, s, h)``. Callers bridging
    ``MimoModel``'s pre-flattened ``(s*b, h)`` encoder output should pass
    ``dim_mapping={'b': 0, 'h': 1}``; this relies on a uniform token count per
    sample so dim 0 divides evenly by the DP scale.

    Precondition: the input must be TP-replicated across the src TP group —
    i.e. all TP ranks inside a src DP replica hold the same tensor on the
    batch dim. The bridge never gathers along TP; violating this silently
    produces wrong results.
    """

    def __init__(
        self,
        src_grid: HyperCommGrid,
        dest_grid: HyperCommGrid,
        src_module_name: str = "src",
        dest_module_name: str = "dest",
        dim_mapping: Optional[Dict[str, int]] = None,
    ):
        self.src_grid = src_grid
        self.dest_grid = dest_grid
        self.src_module_name = src_module_name
        self.dest_module_name = dest_module_name
        self.dim_mapping = dim_mapping or {'b': 0, 's': 1, 'h': 2}
        self.current_rank = dist.get_rank()

        self._validate_grids()
        self._extract_parallelism_info()
        self._build_rank_mappings()

        # At most one direction is active; fan-in and fan-out are mutually
        # exclusive (one of ``src_dp / dest_dp`` is >1, the other is 1).
        # Equal DP uses no collective at all. Unify behind a single
        # ``gather_pg`` + ``direction`` + ``scale`` rather than a fan-in
        # and fan-out pair of attributes.
        self.gather_pg: Optional[dist.ProcessGroup] = None
        self.gather_group_ranks: List[List[int]] = []
        # Every CP rank of a dest DP replica consumes the same rows but
        # back-propagates only its own sequence chunk; the row gradient is the sum
        # over the dest CP group.
        self.dest_cp_pg: Optional[dist.ProcessGroup] = (
            self.dest_grid.get_pg('cp') if self.dest_cp_size > 1 else None
        )

        if self.src_dp_size > self.dest_dp_size:
            self.direction = BridgeDirection.FAN_IN
            self.scale = self.src_dp_size // self.dest_dp_size
        elif self.dest_dp_size > self.src_dp_size:
            self.direction = BridgeDirection.FAN_OUT
            self.scale = self.dest_dp_size // self.src_dp_size
        else:
            self.direction = BridgeDirection.EQUAL
            self.scale = 1
        # Validate before creating subgroups: a misaligned layout raises on every
        # rank (the check is global) without leaving half-built process groups.
        self._validate_sample_alignment()

        if self.direction is BridgeDirection.FAN_IN:
            self.gather_group_ranks = self._build_gather_groups(
                iter_size=self.dest_dp_size,
                sibling_tp_size=self.src_tp_size,
                scale=self.scale,
                rank_to_pos=self.rank_to_src_pos,
            )
        elif self.direction is BridgeDirection.FAN_OUT:
            self.gather_group_ranks = self._build_fan_out_gather_groups()
        if self.gather_group_ranks:
            backend = 'gloo' if dist.get_backend() == 'gloo' else 'nccl'
            self.gather_pg, _ = dist.new_subgroups_by_enumeration(
                self.gather_group_ranks, backend=backend
            )
            self._validate_gather_order()

        logging.info(
            f"[Rank {self.current_rank}] ColocatedBridgeCommunicator: "
            f"{src_module_name}({self.src_tp_size}TP/{self.src_dp_size}DP) -> "
            f"{dest_module_name}({self.dest_tp_size}TP/{self.dest_dp_size}DP), "
            f"direction={self.direction.value}, scale={self.scale}"
        )

    def _validate_grids(self):
        if self.src_grid.size != self.dest_grid.size:
            raise ValueError(
                f"Grids must span same number of ranks: "
                f"src={self.src_grid.size}, dest={self.dest_grid.size}"
            )

        if self.src_grid.rank_offset != self.dest_grid.rank_offset:
            raise ValueError(
                f"Grids must have same rank offset: "
                f"src={self.src_grid.rank_offset}, dest={self.dest_grid.rank_offset}"
            )

        # Per-grid dim checks: tp/dp required; cp (if present) must be 1.
        # Src PP must be 1; dest PP>1 is allowed. CP>1 corrupts dp_idx when
        # iterating get_rank_enum(['tp']) groups.
        for name, grid in [("src", self.src_grid), ("dest", self.dest_grid)]:
            for required in ('tp', 'dp'):
                if required not in grid.dim_names:
                    raise ValueError(
                        f"{name} grid must have '{required}' dimension, "
                        f"got dim_names={grid.dim_names}"
                    )
            # The dest (language) grid may use CP: every CP rank of a dest DP replica
            # receives that replica's full rows and the language model shards the
            # sequence afterwards. The src (encoder) must not shard its sequence.
            if name == "src" and 'cp' in grid.dim_names:
                cp_size = grid.shape[grid.dim_names.index('cp')]
                if cp_size != 1:
                    raise ValueError(
                        f"{name} CP must be 1 for ColocatedBridgeCommunicator, got {cp_size}"
                    )
            # ep / expt_dp interleave into the get_rank_enum group ordering exactly
            # like cp, so a value > 1 would conflate the DP index in _build_rank_mappings
            # and silently build wrong fan-in/fan-out gather groups (wrong-batch gather
            # or NCCL hang). Reject them explicitly rather than corrupt rank mappings.
            for forbidden in ('ep', 'expt_dp'):
                if forbidden in grid.dim_names:
                    sz = grid.shape[grid.dim_names.index(forbidden)]
                    if sz != 1:
                        raise ValueError(
                            f"{name} {forbidden} must be 1 for "
                            f"ColocatedBridgeCommunicator, got {sz}"
                        )
        if 'pp' in self.src_grid.dim_names:
            src_pp = self.src_grid.shape[self.src_grid.dim_names.index('pp')]
            if src_pp != 1:
                raise ValueError(f"src PP must be 1 for ColocatedBridgeCommunicator, got {src_pp}")

        src_dp = self.src_grid.shape[self.src_grid.dim_names.index('dp')]
        dest_dp = self.dest_grid.shape[self.dest_grid.dim_names.index('dp')]
        if src_dp % dest_dp != 0 and dest_dp % src_dp != 0:
            raise ValueError(
                f"DP sizes must be evenly divisible: src_dp={src_dp}, dest_dp={dest_dp}"
            )

    def _extract_parallelism_info(self):
        self.src_tp_size = self.src_grid.shape[self.src_grid.dim_names.index('tp')]
        self.src_dp_size = self.src_grid.shape[self.src_grid.dim_names.index('dp')]
        self.dest_tp_size = self.dest_grid.shape[self.dest_grid.dim_names.index('tp')]
        self.dest_dp_size = self.dest_grid.shape[self.dest_grid.dim_names.index('dp')]
        self.dest_pp_size = (
            self.dest_grid.shape[self.dest_grid.dim_names.index('pp')]
            if 'pp' in self.dest_grid.dim_names
            else 1
        )
        self.dest_cp_size = (
            self.dest_grid.shape[self.dest_grid.dim_names.index('cp')]
            if 'cp' in self.dest_grid.dim_names
            else 1
        )
        # Ranks of one dest DP replica (TP x CP x PP) all consume the same rows.
        self.dest_replica_size = self.dest_tp_size * self.dest_cp_size * self.dest_pp_size

    def _build_rank_mappings(self):
        self.rank_to_src_pos: Dict[int, Tuple[int, int]] = {}
        self.rank_to_dest_pos: Dict[int, Tuple[int, int]] = {}

        src_tp_groups = self.src_grid.get_rank_enum(['tp'])
        for dp_idx, tp_group in enumerate(src_tp_groups):
            for tp_idx, rank in enumerate(tp_group):
                self.rank_to_src_pos[rank] = (dp_idx, tp_idx)

        # Enumerate whole dest DP replicas (TP x CP x PP) so dp_idx is the true DP
        # index; local_idx is the rank's position inside its replica, the same
        # enumeration order for every replica.
        dest_replica_dims = [d for d in ('tp', 'cp', 'pp') if d in self.dest_grid.dim_names]
        self.dest_replicas: List[List[int]] = self.dest_grid.get_rank_enum(dest_replica_dims)
        for dp_idx, replica in enumerate(self.dest_replicas):
            for local_idx, rank in enumerate(replica):
                self.rank_to_dest_pos[rank] = (dp_idx, local_idx)

    @staticmethod
    def _build_gather_groups(
        iter_size: int, sibling_tp_size: int, scale: int, rank_to_pos: Dict[int, Tuple[int, int]]
    ) -> List[List[int]]:
        """Build ``iter_size * sibling_tp_size`` gather groups of ``scale`` ranks.

        For each slot on the "iterating" side and each TP shard on the
        sibling side, collect the ``scale`` sibling ranks whose DP indices
        map into that slot. Append order equals group-local-rank order,
        which ``all_gather_into_tensor`` uses to concatenate outputs — do
        not sort.
        """
        groups: List[List[int]] = []
        for iter_idx in range(iter_size):
            sibling_dp_indices = range(iter_idx * scale, (iter_idx + 1) * scale)
            for sibling_tp_idx in range(sibling_tp_size):
                group_ranks = []
                for sibling_dp_idx in sibling_dp_indices:
                    for rank, (dp, tp) in rank_to_pos.items():
                        if dp == sibling_dp_idx and tp == sibling_tp_idx:
                            group_ranks.append(rank)
                            break
                groups.append(group_ranks)
        return groups

    def _build_fan_out_gather_groups(self) -> List[List[int]]:
        """Dest-side fan-out gather groups: sibling replicas, same position inside them.

        Each group holds, for one position inside a dest DP replica (TP x CP x PP),
        the ranks of the ``scale`` sibling replicas fed by one src DP replica, in
        DP order (= the all-gather concat order).
        """
        groups: List[List[int]] = []
        for src_dp_idx in range(self.src_dp_size):
            siblings = range(src_dp_idx * self.scale, (src_dp_idx + 1) * self.scale)
            for local_idx in range(self.dest_replica_size):
                groups.append([self.dest_replicas[d][local_idx] for d in siblings])
        return groups

    def _validate_sample_alignment(self) -> None:
        """Check that every rank's src and dest DP replicas cover the same samples.

        Each module slices the global batch by its own DP index, so the
        colocated transform is purely local only if, on every rank, the dest
        replica's samples are a slot of the src replica's samples (fan-out),
        the src replica's samples are a slot of the dest replica's (fan-in),
        or both coincide (equal DP). Grid layouts that break this (e.g. a
        destination with PP > 1 whose DP replicas are not contiguous rank
        blocks, as with dim order ``[tp, cp, dp, pp]``) would otherwise bridge
        rows between unrelated samples without any error.
        """
        for rank, (src_dp, _) in self.rank_to_src_pos.items():
            dest_dp = self.rank_to_dest_pos[rank][0]
            if self.direction is BridgeDirection.FAN_IN:
                aligned = src_dp // self.scale == dest_dp
            elif self.direction is BridgeDirection.FAN_OUT:
                aligned = dest_dp // self.scale == src_dp
            else:
                aligned = src_dp == dest_dp
            if not aligned:
                raise ValueError(
                    f"ColocatedBridgeCommunicator: rank {rank} is src DP {src_dp} but dest "
                    f"DP {dest_dp} ({self.direction.value}, scale={self.scale}); the two "
                    "layouts assign it unrelated samples. Order the destination grid so "
                    "each DP replica is a contiguous block of ranks (dp outermost, e.g. "
                    f"[tp, cp, pp, dp]); src dims={self.src_grid.dim_names}, "
                    f"dest dims={self.dest_grid.dim_names}."
                )

    def _validate_gather_order(self) -> None:
        """Group-local rank must equal the DP slot: all_gather concatenates in that order."""
        positions = (
            self.rank_to_dest_pos
            if self.direction is BridgeDirection.FAN_OUT
            else self.rank_to_src_pos
        )
        if self.current_rank not in positions:
            return  # outside the grids: only took part in creating the subgroups
        slot = positions[self.current_rank][0] % self.scale
        group_rank = dist.get_rank(self.gather_pg)
        if group_rank != slot:
            raise RuntimeError(
                f"ColocatedBridgeCommunicator: rank {self.current_rank} has gather-group "
                f"rank {group_rank} but DP slot {slot}"
            )

    def is_fan_in(self) -> bool:
        """True if src DP > dest DP (forward all-gathers)."""
        return self.direction is BridgeDirection.FAN_IN

    def is_fan_out(self) -> bool:
        """True if src DP < dest DP (forward narrows)."""
        return self.direction is BridgeDirection.FAN_OUT

    def get_slice_info(self, batch_size: int) -> SliceInfo:
        """Compute this rank's slice of ``batch_size`` on the narrowing side.

        For FAN_OUT this is the forward narrow; for FAN_IN it is the
        backward narrow against the post-gather batch. EQUAL returns the
        identity slice.

        Raises ``ValueError`` if ``batch_size`` is not divisible by ``scale``.
        """
        if self.direction is BridgeDirection.EQUAL:
            return SliceInfo(start=0, size=batch_size)
        self._check_divisible(batch_size)
        if self.direction is BridgeDirection.FAN_OUT:
            dp_idx = self.rank_to_dest_pos[self.current_rank][0]
        else:  # FAN_IN
            dp_idx = self.rank_to_src_pos[self.current_rank][0]
        slot = dp_idx % self.scale
        slice_size = batch_size // self.scale
        return SliceInfo(start=slot * slice_size, size=slice_size)

    def _check_divisible(self, batch_size: int) -> None:
        if batch_size % self.scale != 0:
            raise ValueError(
                f"ColocatedBridgeCommunicator: batch dim size {batch_size} is "
                f"not divisible by {self.direction.value} scale={self.scale}."
            )

    def communicate(
        self, tensor: torch.Tensor, num_dest_rows: Optional[int] = None
    ) -> torch.Tensor:
        """Transform ``tensor`` from src TP/DP layout to dest TP/DP layout.

        Without ``num_dest_rows`` the batch dim is split evenly: raises
        ``ValueError`` when FAN_OUT and the batch dim is not divisible by
        ``scale``; FAN_IN only slices on the backward pass and re-checks via
        ``get_slice_info`` there.

        ``num_dest_rows`` is the number of rows this rank's dest module
        consumes (e.g. its image-placeholder count). With it, rows are routed
        by the actual per-rank counts, exchanged inside the gather group, so
        modality outputs whose length varies per sample (dynamic-resolution
        images) and ranks without any modality tokens are bridged correctly.
        Requires the rows on dim 0 (``dim_mapping['b'] == 0``).
        """
        if num_dest_rows is not None and self.direction is not BridgeDirection.EQUAL:
            if self.dim_mapping['b'] != 0:
                raise ValueError("num_dest_rows requires rows on dim 0 (dim_mapping['b'] == 0)")
            return _ColocatedCommunicateRows.apply(tensor, self, int(num_dest_rows))
        if self.direction is BridgeDirection.FAN_OUT:
            self._check_divisible(tensor.shape[self.dim_mapping['b']])
        return _ColocatedCommunicate.apply(tensor, self)

    def gather_slot(self) -> int:
        """This rank's position in its gather group (the all-gather concat order)."""
        return dist.get_rank(self.gather_pg)

    def exchange_row_counts(self, num_rows: int, device: torch.device) -> List[int]:
        """All-gather one row count per gather-group member, in slot order."""
        world_size = dist.get_world_size(self.gather_pg)
        local = torch.tensor([num_rows], dtype=torch.int64, device=device)
        counts = torch.empty(world_size, dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(counts, local, group=self.gather_pg)
        return counts.tolist()

    def destroy(self) -> None:
        """Release the NCCL subgroup created by this communicator.

        NCCL caps concurrent communicators; long-lived or repeated
        construction leaks PGs without this call.
        """
        if self.gather_pg is not None:
            dist.destroy_process_group(self.gather_pg)
            self.gather_pg = None


class _ColocatedCommunicate(torch.autograd.Function):
    """Autograd function for colocated communication with correct backward pass."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, comm: ColocatedBridgeCommunicator) -> torch.Tensor:
        """Reshape the batch dim across the bridge: narrow on fan-out, all-gather on fan-in."""
        ctx.comm = comm
        ctx.batch_dim = comm.dim_mapping['b']

        if comm.direction is BridgeDirection.FAN_OUT:
            # Narrow this rank's slice out of the full src batch.
            slice_info = comm.get_slice_info(tensor.shape[ctx.batch_dim])
            return tensor.narrow(ctx.batch_dim, slice_info.start, slice_info.size).contiguous()

        if comm.direction is BridgeDirection.FAN_IN:
            # All-gather sibling src outputs into a single full-batch tensor.
            return _all_gather_along_batch_dim(tensor, comm.gather_pg, ctx.batch_dim)

        # EQUAL: pure passthrough.
        return tensor.contiguous()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """Adjoint of forward: narrow for fan-in, all-gather for fan-out.

        Fan-out's forward is ``narrow``, whose naive adjoint is zero-pad.
        That would leave each src rank with only its own dest rank's
        slice of the gradient, missing the contributions from every
        other dest rank that consumed a different slice of the same src
        activation. Instead we all-gather across the fan-out sibling
        group, reconstructing the full src-batch gradient (symmetric
        with the fan-in forward's all-gather).
        """
        comm = ctx.comm
        batch_dim = ctx.batch_dim
        grad_output = _sum_over_dest_cp(grad_output, comm)

        if comm.direction is BridgeDirection.FAN_OUT:
            return _all_gather_along_batch_dim(grad_output, comm.gather_pg, batch_dim), None

        if comm.direction is BridgeDirection.FAN_IN:
            slice_info = comm.get_slice_info(grad_output.shape[batch_dim])
            return (
                grad_output.narrow(batch_dim, slice_info.start, slice_info.size).contiguous(),
                None,
            )

        return grad_output.contiguous(), None


class _ColocatedCommunicateRows(torch.autograd.Function):
    """Per-row variant of ``_ColocatedCommunicate`` for variable row counts per rank.

    FAN_OUT forward narrows this rank's ``num_dest_rows`` rows at the offset
    given by the counts of the preceding gather-group slots; backward
    all-gathers the variable-length gradients back into the full src rows.
    FAN_IN forward all-gathers the variable-length src rows; backward narrows
    this rank's rows.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, comm: ColocatedBridgeCommunicator, num_dest_rows: int):
        """Route rows by the per-rank counts exchanged inside the gather group."""
        ctx.comm = comm
        slot = comm.gather_slot()
        if comm.direction is BridgeDirection.FAN_OUT:
            counts = comm.exchange_row_counts(num_dest_rows, tensor.device)
            if sum(counts) != tensor.shape[0]:
                raise ValueError(
                    f"ColocatedBridgeCommunicator: dest ranks consume {sum(counts)} rows "
                    f"({counts}) but the src output has {tensor.shape[0]}"
                )
            ctx.counts = counts
            start = sum(counts[:slot])
            return tensor.narrow(0, start, counts[slot]).contiguous()

        counts = comm.exchange_row_counts(tensor.shape[0], tensor.device)
        if sum(counts) != num_dest_rows:
            raise ValueError(
                f"ColocatedBridgeCommunicator: src ranks produce {sum(counts)} rows "
                f"({counts}) but this dest rank consumes {num_dest_rows}"
            )
        ctx.counts = counts
        ctx.start = sum(counts[:slot])
        ctx.size = counts[slot]
        return _all_gather_rows(tensor, comm.gather_pg, counts)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Adjoint: all-gather for fan-out, narrow for fan-in."""
        comm = ctx.comm
        grad_output = _sum_over_dest_cp(grad_output, comm)
        if comm.direction is BridgeDirection.FAN_OUT:
            return _all_gather_rows(grad_output, comm.gather_pg, ctx.counts), None, None
        return grad_output.narrow(0, ctx.start, ctx.size).contiguous(), None, None


def _sum_over_dest_cp(grad: torch.Tensor, comm: ColocatedBridgeCommunicator) -> torch.Tensor:
    """Complete a row gradient that each dest CP rank holds only for its sequence chunk."""
    grad = grad.contiguous()
    if comm.dest_cp_pg is not None:
        dist.all_reduce(grad, group=comm.dest_cp_pg)
    return grad


def _all_gather_rows(tensor: torch.Tensor, group: dist.ProcessGroup, counts: List[int]):
    """All-gather dim-0 slices of different lengths (``counts`` in group-rank order).

    Pads every slice to the longest one (at least one row, so the collective
    is never empty) and drops the padding after the gather.
    """
    longest = max(max(counts), 1)
    src = tensor.contiguous()
    if src.shape[0] != longest:
        padded = src.new_zeros((longest,) + tuple(src.shape[1:]))
        padded[: src.shape[0]] = src
        src = padded
    out = torch.empty(
        (longest * len(counts),) + tuple(src.shape[1:]), dtype=src.dtype, device=src.device
    )
    dist.all_gather_into_tensor(out, src, group=group)
    return torch.cat([out[i * longest : i * longest + n] for i, n in enumerate(counts)], dim=0)


def _all_gather_along_batch_dim(
    tensor: torch.Tensor, group: dist.ProcessGroup, batch_dim: int
) -> torch.Tensor:
    """All-gather ``tensor`` along an arbitrary batch dim into a single tensor.

    ``all_gather_into_tensor`` concatenates along dim 0, so when the
    batch dim is not 0 we move it, gather, then restore.
    """
    world_size = dist.get_world_size(group)
    src = tensor.contiguous()
    if batch_dim != 0:
        src = src.movedim(batch_dim, 0).contiguous()
    out_shape = list(src.shape)
    out_shape[0] *= world_size
    out = torch.empty(out_shape, dtype=tensor.dtype, device=tensor.device)
    dist.all_gather_into_tensor(out, src, group=group)
    if batch_dim != 0:
        out = out.movedim(0, batch_dim).contiguous()
    return out
