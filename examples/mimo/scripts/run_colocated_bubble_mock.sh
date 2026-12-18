#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Reproducible 8-GPU colocated MIMO ViT-in-PP-Bubble benchmark (zero-download mock data).
# Compares: Native 3-Phase vs WinPlan (NoBubble) vs ViT-in-PP-Bubble vs Bubble + Offload v2.
set -euo pipefail

NPROC="${NPROC:-8}"
PP="${PP:-8}"
NUM_MBS="${NUM_MBS:-32}"
STEPS="${STEPS:-6}"
WARMUP="${WARMUP:-2}"
LLM_LAYERS="${LLM_LAYERS:-48}"
LLM_HIDDEN="${LLM_HIDDEN:-3072}"
LLM_FFN_HIDDEN="${LLM_FFN_HIDDEN:-12288}"
LLM_HEADS="${LLM_HEADS:-24}"
VIT_LAYERS="${VIT_LAYERS:-16}"
SEQ_LENGTH="${SEQ_LENGTH:-2048}"
PLANNER_CAP_SCALE="${PLANNER_CAP_SCALE:-0.6}"
OUT_JSON="${OUT_JSON:-/tmp/mimo_colocated_bubble_bench.json}"

torchrun --nproc_per_node="${NPROC}" \
  examples/mimo/run_colocated_bubble_benchmark.py \
  --pp "${PP}" \
  --num-microbatches "${NUM_MBS}" \
  --steps "${STEPS}" \
  --warmup-steps "${WARMUP}" \
  --llm-layers "${LLM_LAYERS}" \
  --llm-hidden "${LLM_HIDDEN}" \
  --llm-ffn-hidden "${LLM_FFN_HIDDEN}" \
  --llm-heads "${LLM_HEADS}" \
  --vit-layers "${VIT_LAYERS}" \
  --seq-length "${SEQ_LENGTH}" \
  --planner-cap-scale "${PLANNER_CAP_SCALE}" \
  --modes native winplan bubble bubble_offload \
  --output-json "${OUT_JSON}" \
  "$@"
