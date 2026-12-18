<!-- Suggested PR Title: [MIMO] Add bubble-interleaved colocated schedule IR, online planner, and P2P transport -->
<!-- Branch: pr6a-mimo-bubble-ir-transport | Base: pr5-mimo-colocated-winplan | Commit: 5c7c9ede4 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Introduces the self-contained compiler/runtime primitives for **ViT-in-PP-Bubble** scheduling under `megatron/core/models/mimo/bubble_schedule/` (`ir.py`, `planner.py`, `transport.py`) with **zero modifications to any existing model or pipeline schedule file**.

## Issue tracking

Linked issue: <!-- Link RFC-2 issue after creation -->

## Motivation / Root Cause

Even after balancing vision work across encoder DP ranks with `WindowShardPlan` (PR-5), 3-phase colocated `PP > 1` training still executes all vision forwards before LLM 1F1B and all vision backwards after LLM 1F1B, leaving LLM warmup and cooldown pipeline bubbles completely idle. Safely overlapping vision work into those bubbles requires:
1. A verifiable schedule representation that guarantees deadlock-free 1F1B ordering and exact-once forward/backward coverage before launching any GPU collective.
2. Owner decoupling (`fwd_owner != bwd_owner`): when vision activation checkpointing (`2F + 1B`) is used, running `no_grad()` forward on an early-stage `fwd_owner` inside warmup bubbles and running local `F + B` on a late-stage `bwd_owner` inside cooldown bubbles incurs **zero extra FLOPs** while immediately freeing forward activations on `fwd_owner`.

## Summary of Changes & Design Rationale

- **`megatron/core/models/mimo/bubble_schedule/ir.py`**: Immutable `StepSchedule` / `MbSchedule` IR plus pure-CPU static verifier `validate_step_schedule()` that checks forward/backward exact-once coverage, causality (`ENC_FWD` strictly before Stage-0 `LLM_FWD`; Stage-0 `LLM_BWD` strictly before `ENC_BWD`), deadlock-free `b_hook` placement, and 1-to-1 P2P send/recv rendezvous matching.
- **`megatron/core/models/mimo/bubble_schedule/planner.py`**: Online `DecoupledWinPlanPlanner` combining Phase-1/Phase-3 WinPlan with Phase-2 `pre`/`aw0` warmup forward placement, 0/1 knapsack `owner_b` cooldown backward packing, and optional cooldown micro-chunk hooks (`enable_s0_d0`, `enable_remote_bd`). Gracefully degrades for `M < PP`, all-text steps, `forward_only`, and frozen encoders.
- **`megatron/core/models/mimo/bubble_schedule/transport.py`**: Dedicated P2P `BubbleTransport` for cross-stage embedding delivery (`fwd_relay`) and gradient return (`g_down`).
- **`tests/unit_tests/models/mimo/test_mimo_bubble_ir_transport.py`**: 50 tests (42 compiler-invariant matrices across `PP`/`M`/skew/edge cases + 4 multi-GPU `(TP, CP, PP, DP)` transport grids).

## Verification & Minimal Reproducer

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_bubble_ir_transport.py
```

- Result: **50 passed** on all 8 ranks (0 failed, 0 skipped).
- Lint: `black`, `isort`, `ruff`, `pylint` pass (`rc=0`).

## Code provenance

Original implementation authored for `NVIDIA/Megatron-LM` (no external code copied).

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [ ] I have added relevant functional tests
- [x] Kernel determinism check (`tools/check_kernel_determinism_coverage.py`) verified (no custom GPU kernels modified)
- [x] Copyright header check (`tools/check_copyright.py`) verified
- [x] Process group usage check (`tools/check_process_group_usage.py`) verified (0 new global `parallel_state` reads)
- [x] I have added proper typing to my code
- [ ] I have added relevant documentation
- [x] I have run `black`, `isort`, `ruff`, and `pylint` matching `tools/autoformat.sh`
