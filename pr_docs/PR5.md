<!-- Suggested PR Title: [MIMO] Add attention-aware window-level visual sharding planner (WinPlan) -->
<!-- Branch: pr5-mimo-colocated-winplan | Base: pr4-colocated-variable-rows-and-cp | Commit: 90c194c -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds a pure-Python, zero-collective, attention-aware window-level visual sharding planner (`WindowShardPlan`, `WinSegment`, `plan_window_subset`) that balances heterogeneous variable-resolution images across all colocated encoder DP ranks within an accumulation window.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **`megatron/core/models/mimo/colocated_winplan.py`**: Implements LPT bin-packing at image/temporal-window granularity, deterministic offset mapping (`mb_row_offsets`, `slot_row_offsets`), and load-imbalance telemetry (`max_over_ideal`).
- Supports empty microbatches (text-only), mixed resolutions, and patch/cost/image balance modes.
- **Unit Test**: `tests/unit_tests/models/mimo/test_mimo_colocated_winplan.py` (10 test cases covering exact row/patch conservation, empty windows, extreme skew balance, and round-trip tensor scatter/gather equivalence).

## Verification

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_colocated_winplan.py
```
- Result: **10 passed** on all 8 ranks (0 failed, 0 skipped).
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
