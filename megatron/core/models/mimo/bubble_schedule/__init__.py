# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bubble-interleaved colocated MIMO scheduling IR, planner, transport, and engine."""

from megatron.core.models.mimo.bubble_schedule.engine import (
    DECOUPLED_BWD_INPUTS_KEY,
    P1_WIN_SHARD_KEY,
    P3_WIN_SHARD_KEY,
    BubbleEngineConfig,
    BubbleScheduleEngine,
)
from megatron.core.models.mimo.bubble_schedule.ir import (
    BackwardPlacement,
    GradDelivery,
    MicrobatchSpec,
    StepSchedule,
    validate_schedule,
)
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
from megatron.core.models.mimo.encoder_offload import (
    BubbleEncoderOffload,
    EncoderOffloadConfig,
    PinnedHostArena,
    encoder_ddp_buffers,
)

__all__ = [
    "BackwardPlacement",
    "BubbleEncoderOffload",
    "BubbleEngineConfig",
    "BubbleScheduleEngine",
    "ChunkLedger",
    "DECOUPLED_BWD_INPUTS_KEY",
    "DecoupledPlannerConfig",
    "DecoupledWinPlanPlanner",
    "EncoderOffloadConfig",
    "GradDelivery",
    "MicrobatchSpec",
    "P1_WIN_SHARD_KEY",
    "P3_WIN_SHARD_KEY",
    "PinnedHostArena",
    "ReplicaTransport",
    "StepSchedule",
    "StepTimer",
    "TaskRuntimeState",
    "encoder_ddp_buffers",
    "validate_schedule",
]
