<!-- Suggested PR Title: [MIMO] Fix decoupled_grad flag passed to clip_grad in MimoOptimizer.step -->
<!-- Branch: pr1-mimo-optimizer-decoupled-grad | Base: main | Commit: e77be6a -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Fixes a bug in `MimoOptimizer.step()` where `decoupled_grad` was not forwarded correctly when calling `clip_grad`, causing incorrect gradient-norm clipping behavior for submodules using decoupled fp32 main gradients.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **File**: `megatron/core/models/mimo/optimizer.py` (1-line surgical fix).
- **Unit Test**: `tests/unit_tests/models/mimo/test_mimo_optimizer_clip_grad.py` verifies both decoupled and non-decoupled gradient clipping paths and checks grad norms.

## Verification

```bash
pytest -v tests/unit_tests/models/mimo/test_mimo_optimizer_clip_grad.py
```
- Result: **5 passed** (0 failed, 0 skipped).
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
