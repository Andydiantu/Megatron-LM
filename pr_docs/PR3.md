<!-- Suggested PR Title: [MIMO] Align encoder DDP gradient scaling with LLM in finalize_mimo_grads -->
<!-- Branch: pr3-mimo-finalize-grad-scaling | Base: base-pr4784 (NVIDIA/Megatron-LM#4784) | Commit: 208b9025a -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Fixes a silent gradient-scaling mismatch in `finalize_mimo_grads` when colocated encoder DP size differs from LLM DP size (`enc_dp != llm_dp`) or when encoder/LLM `calculate_per_token_loss` / `average_in_collective` settings differ.

## Issue tracking

Linked issue: <!-- Link RFC-1 issue after creation -->

## Motivation / Root Cause

In colocated MIMO training (e.g., 8 GPUs with LLM `PP=4, DP=2` and Encoder `PP=1, DP=8`, or fan-out `enc_dp=2, llm_dp=8`), the gradients reaching the encoder through the colocated bridge originate from the **same LLM local losses** that the LLM back-propagates.

Before this fix, `finalize_mimo_grads` ran per-submodule `finalize_model_grads` independently without reconciling their DDP scaling factors:
- Under default per-microbatch mean (`calculate_per_token_loss=False`), encoder DDP scales by `1 / enc_dp` (`1/8`) while LLM DDP scales by `1 / llm_dp` (`1/2`), leaving encoder gradients silently **4× too small** in `fan_in` (or **4× too large** in `fan_out`).
- Under `calculate_per_token_loss=True`, if the encoder's DDP config does not also set `calculate_per_token_loss=True`, the encoder divides by `enc_dp` on top of the global `1 / N_global` token divisor.
- Additionally, `finalize_mimo_grads` passed a Python `float` (`1.0 / num_tokens.item()`) to `chunk.scale_gradients(...)` instead of an FP32 scalar tensor on the buffer device (unlike `finalize_model_grads`).

## Summary of Changes & Design Rationale

- **`megatron/core/models/mimo/_finalize.py`** (+61/-8):
  - Add `_ddp_gradient_scale(ddp)` to compute the exact effective factor each DDP chunk applies (`buffer.gradient_scaling_factor`, divided by `dp_cp_group.size()` when `average_in_collective=True`; safely returns `1.0` if there are no trainable buffers).
  - After per-submodule `finalize_model_grads(..., num_tokens=None)`, rescale every non-LLM submodule by `ratio = language_scale / encoder_scale` (via FP32 tensor `_scale_factor_tensor`) whenever `not math.isclose(ratio, 1.0)`.
  - Replace Python `float` `1.0 / n_global` with an FP32 tensor `inv_tokens = torch.where(num_tokens > 0, 1.0 / clamp(num_tokens, min=1.0), 1.0)` matching `finalize_model_grads`.
- **`tests/unit_tests/models/mimo/test_mimo_finalize_scaling.py`** (+542): 12 unit tests including a real 8-GPU IEEE FP32 (`allow_tf32=False`) `DistributedOptimizer` + Adam single-step matrix across both `fan_in (enc_dp=8 -> llm_dp=2, PP=4)` and `fan_out (enc_dp=2 -> llm_dp=8, PP=1)` × all 4 valid `(llm_ptl, enc_ptl, average_in_collective)` combinations, checking both **pre-clip `main_grad`** (reconstructed across DP shards via bucket `all_gather`) and **post-step weights**.

## Verification & Minimal Reproducer

The 8-GPU suite fails on the `enc_dp != llm_dp` scaling checks before this PR (encoder gradients off by `enc_dp / llm_dp`) and passes across all 12 cases after:

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_finalize_scaling.py
```

- Result: **12 passed** on all 8 ranks (0 failed, 0 skipped).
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
