<!-- Suggested PR Title: [MIMO] Align encoder DDP gradient scaling with LLM in finalize_mimo_grads -->
<!-- Branch: pr3-mimo-finalize-grad-scaling | Base: base-pr4784 (NVIDIA/Megatron-LM#4784) | Commit: e23b842 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Aligns encoder DDP gradient scaling with the language model inside `finalize_mimo_grads` when `calculate_per_token_loss=True` and when encoder DP size differs from LLM DP size (colocated `PP > 1` MIMO).

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **File**: `megatron/core/models/mimo/_finalize.py` (+61/-8 lines).
- Ensures encoder gradients receive the exact same global token/DP normalization factor as language model gradients regardless of `enc_dp / llm_dp` ratio.
- **Unit Test**: `tests/unit_tests/models/mimo/test_mimo_finalize_scaling.py` verifies exact gradient parity across `PP=1,2,4` and `DP` combinations.

## Verification

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_finalize_scaling.py
```
- Result: **4 passed** on all 8 ranks (0 failed, 0 skipped).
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
### Extended Verification (2026-12-06, 8× H20-3e Real Hetero-DP Matrix)

- Commit SHA: `e4d2d5a` (`tests/unit_tests/models/mimo/test_mimo_finalize_scaling.py`, 12/12 passed on all 8 ranks, `PR3_MAT_RC=0`).
- Covers real 8-GPU single-step Adam post-step weight updates across both `fan_in` (`enc_dp=8 -> llm_dp=2, PP=4`) and `fan_out` (`enc_dp=2 -> llm_dp=8, PP=1`) × all 4 valid `(llm_ptl, enc_ptl, average_in_collective)` combinations (`(True, True, False)`, `(True, False, False)`, `(False, False, False)`, `(False, False, True)`).
