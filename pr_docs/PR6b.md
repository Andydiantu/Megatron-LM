<!-- Suggested PR Title: [MIMO] Add BubbleScheduleEngine and wire ViT-in-PP-Bubble into colocated MIMO schedule -->
<!-- Branch: pr6b-mimo-bubble-engine | Base: pr6a-mimo-bubble-ir-transport | Commit: 85e48a5d4 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds `BubbleScheduleEngine` (`megatron/core/models/mimo/bubble_schedule/engine.py`) and wires opt-in ViT-in-PP-Bubble execution into `colocated_forward_backward_with_pp` without editing `megatron/core/pipeline_parallel/schedules.py`.

## Issue tracking

Linked issue: <!-- Link RFC-2 issue after creation -->

## Motivation / Root Cause

To execute the verified `StepSchedule` from PR-6a inside Megatron-LM's standard 1F1B pipeline schedule without duplicating or complicating `pipeline_parallel/schedules.py`, we need an isolated execution engine that:
- injects warmup (`pre`/`aw0`) and cooldown (`owner_b`/`cd_bwd`) encoder work at exact 1F1B communication boundaries,
- guarantees complete cleanup of hooks even on exceptions, and
- remains 100% opt-in (`bubble_engine=None` preserves the exact baseline 3-phase code path).

## Summary of Changes & Design Rationale

- **`megatron/core/models/mimo/bubble_schedule/engine.py`**: Implements `BubbleScheduleEngine`, which executes Phase-1 WinPlan, temporarily wraps `P2PCommunicator` callbacks inside a strict `try/finally` block so hooks are unconditionally restored (even on exception), dispatches `pre`/`aw0` forwards and `owner_b`/`cd_bwd` backwards with `BubbleTransport`, and completes trailing Phase-3 WinPlan.
- **`megatron/core/models/mimo/colocated_schedule.py`**: Minimal opt-in `bubble_engine=None` parameter plus `requires_grad` guard for frozen encoders (default path completely unchanged).
- **`tests/unit_tests/models/mimo/test_mimo_bubble_engine.py`**:
  - 5-step multi-grid numerical parity vs Native 3-Phase across `(TP, CP, PP, DP)` = `(1,1,8,1)`, `(1,1,4,2)`, `(2,1,2,2)`, `(1,2,2,2)` (FP32 & BF16, `DistributedOptimizer` ON/OFF, `overlap_grad_reduce` ON/OFF, cooldown hooks ON/OFF), checking Step-0 exact gradient parity (`atol=1e-6` FP32 / `2e-3` BF16) and 5-step parameter parity.
  - Edge cases: all-text batches, frozen encoder, `forward_only=True`, `M < PP`, and exception hook restoration.
  - 6-step continuous vs 3+3 `torch_dist` checkpoint resume parity.

## Verification & Minimal Reproducer

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_bubble_engine.py
```

- Result: **7 passed** on all 8 ranks (0 failed, 0 skipped).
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
