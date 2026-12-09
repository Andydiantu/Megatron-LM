<!-- Suggested PR Title: [MIMO] Fix decoupled_grad flag passed to clip_grad in MimoOptimizer.step -->
<!-- Branch: pr1-mimo-optimizer-decoupled-grad | Base: main | Commit: dd9e2615f -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Fixes a 1-line bug in `MimoOptimizer.step()` where `clip_grad_by_total_norm_fp32` receives `opt.config.use_precision_aware_optimizer` instead of `opt.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8`, aligning MIMO gradient clipping with `MegatronOptimizer.clip_grad_norm`.

## Issue tracking

Linked issue: <!-- Link RFC-1 issue after creation -->

## Motivation / Root Cause

In `megatron/core/models/mimo/optimizer.py` (line 105), `MimoOptimizer.step()` currently calls:

```python
clip_grad_by_total_norm_fp32(
    params,
    max_norm=opt.config.clip_grad,
    total_norm=grad_norm,
    use_decoupled_grad=opt.config.use_precision_aware_optimizer,
)
```

Elsewhere in Megatron-LM (`MegatronOptimizer.clip_grad_norm` / `get_grad_norm_fp32`), `use_decoupled_grad` is derived from `config.use_precision_aware_optimizer_no_fp8_or_ds_fp8`. When precision-aware optimizer is combined with FP8 (`fp8_param` / DeepSpeed FP8), `use_precision_aware_optimizer` is `True` while `use_precision_aware_optimizer_no_fp8_or_ds_fp8` is `False` (gradients remain in `param.grad`, not `param.decoupled_grad`). Passing the raw `use_precision_aware_optimizer` flag causes `clip_grad_by_total_norm_fp32` to inspect `param.decoupled_grad` instead of `param.grad`, either failing or silently skipping clipping.

## Summary of Changes

- **`megatron/core/models/mimo/optimizer.py`** (+1/-1): Pass `opt.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8` as `use_decoupled_grad` in `MimoOptimizer.step()`.
- **`tests/unit_tests/models/mimo/test_mimo_optimizer_clip_grad.py`** (+94): Unit tests verifying the exact `use_decoupled_grad` flag forwarded to `clip_grad_by_total_norm_fp32` across standard, precision-aware non-FP8, precision-aware FP8, and stub-optimizer configs.

## Verification & Minimal Reproducer

The added unit test reproduces the mismatch directly (fails before this fix when `use_precision_aware_optimizer=True` and `use_precision_aware_optimizer_no_fp8_or_ds_fp8=False`, passes after):

```bash
pytest -v tests/unit_tests/models/mimo/test_mimo_optimizer_clip_grad.py
```

- Result: **5 passed** (0 failed, 0 skipped).
- Lint: `black`, `isort`, `ruff`, `pylint` pass (`rc=0`).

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
