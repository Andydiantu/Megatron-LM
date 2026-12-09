<!-- Suggested PR Title: [MIMO] Add BubbleScheduleEngine and wire ViT-in-PP-Bubble into colocated MIMO schedule -->
<!-- Branch: pr6b-mimo-bubble-engine | Base: pr6a-mimo-bubble-ir-transport | Commit: 7c95a61 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Implements `BubbleScheduleEngine` and integrates it as an optional `bubble_engine` parameter in `colocated_forward_backward_with_pp`, hiding Phase-2 vision encoder forwards and backwards inside LLM 1F1B pipeline bubbles via non-invasive `P2PCommunicator` hooks with mathematically identical gradients.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **`megatron/core/models/mimo/bubble_schedule/engine.py`**: Executes Phase-1 WinPlan, attaches/restores 1F1B `P2PCommunicator` hooks inside a `try/finally` boundary to execute `pre`, `aw0`, `owner_b`, and optional `cd_bwd` hooks, and finishes trailing Phase-3 WinPlan.
- **`megatron/core/models/mimo/colocated_schedule.py`**: Minimal hook-in (`bubble_engine` argument) preserving 100% backward compatibility when `bubble_engine=None`, plus `requires_grad` guard for frozen encoders.
- **Unit Test**: `tests/unit_tests/models/mimo/test_mimo_bubble_engine.py`:
  - 5-step multi-grid parity vs Native 3-Phase across `(TP,CP,PP,DP)` = `(1,1,8,1)`, `(1,1,4,2)`, `(2,1,2,2)`, `(1,2,2,2)` (FP32 & BF16, DistOpt ON/OFF, `overlap_grad_reduce` ON/OFF, cooldown hooks ON/OFF) including exact Step-0 gradient parity (`atol=1e-6` FP32 / `2e-3` BF16).
  - Edge cases: all-text batches, frozen encoder, `forward_only=True`, `M < PP`, and hook restoration on exception.
  - `torch_dist` distributed checkpointing 6-step continuous vs 3+3 resume parity.

## Verification

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_bubble_engine.py
```
- Result: **7 passed** on all 8 ranks (0 failed, 0 skipped).
- Lint: `black`, `isort`, `ruff`, `pylint` all pass (`rc=0`).

## Code provenance

Original implementation authored for `NVIDIA/Megatron-LM` (no external code copied).

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [ ] I have added relevant functional tests
- [x] Kernel determinism check (`tools/check_kernel_determinism_coverage.py`) verified (no custom GPU kernels modified)
- [x] Process group usage check (`tools/check_process_group_usage.py`) verified (0 new global `parallel_state` reads)
- [x] I have added proper typing to my code
- [ ] I have added relevant documentation
- [x] I have run `black`, `isort`, `ruff`, and `pylint` matching `tools/autoformat.sh`
