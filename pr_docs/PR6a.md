<!-- Suggested PR Title: [MIMO] Add bubble-interleaved colocated schedule IR, online planner, and P2P transport -->
<!-- Branch: pr6a-mimo-bubble-ir-transport | Base: pr5-mimo-colocated-winplan | Commit: 1b10b22 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Introduces the foundational scheduling IR (`StepSchedule`, `MbSchedule`), pure-CPU causality/deadlock verifier (`validate_step_schedule`), online hybrid coupled/decoupled planner (`DecoupledWinPlanPlanner`), and dedicated point-to-point transport (`BubbleTransport`) for ViT-in-PP-Bubble execution.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **`megatron/core/models/mimo/bubble_schedule/ir.py`**: Typed immutable schedule IR with exhaustive pure-CPU validation of forward/backward exact-once execution, 1F1B causality, deadlock-free `b_hook` placement, and 1-to-1 P2P send/recv rendezvous matching.
- **`megatron/core/models/mimo/bubble_schedule/planner.py`**: Online planner combining Phase-1/Phase-3 WinPlan with Phase-2 `pre`/`aw0` forward placement, 0/1 knapsack `owner_b` backward bin-packing, and optional cooldown micro-chunk backward (`enable_s0_d0`, `enable_remote_bd`).
- **`megatron/core/models/mimo/bubble_schedule/transport.py`**: Deterministic P2P transport for cross-stage embedding delivery (`fwd_relay`) and gradient return (`g_down`).
- **Unit Test**: `tests/unit_tests/models/mimo/test_mimo_bubble_ir_transport.py` (50 tests: 42 compiler-invariant schedule matrices + 4 multi-GPU `(TP,CP,PP,DP)` transport grids).

## Verification

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_bubble_ir_transport.py
```
- Result: **50 passed** on all 8 ranks (0 failed, 0 skipped).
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
