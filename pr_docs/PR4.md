<!-- Suggested PR Title: [MIMO] Support variable-row colocated bridge routing, dest CP>1 backward, and per-microbatch encoding -->
<!-- Branch: pr4-colocated-variable-rows-and-cp | Base: pr3-mimo-finalize-grad-scaling | Commit: b557d574b -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Extends `ColocatedBridgeCommunicator`, `MimoModel.encode_and_communicate()`, and `colocated_forward_backward_with_pp()` to support variable visual token row counts per rank/microbatch (including 0-row text-only ranks), destination LLM Context Parallelism (`CP > 1`) backward gradient reduction, and pre-sliced per-microbatch encoding (`inputs_pre_sliced=True`).

## Issue tracking

Linked issue: <!-- Link RFC-1 issue after creation -->

## Motivation / Root Cause

Baseline `#4784` assumes uniform fixed-size 3D encoder outputs and `CP = 1` on the destination LLM grid:
1. **Variable-resolution / text-only microbatches crash**: Patch-packed VLM encoders produce a flat `(num_visual_tokens, H)` tensor whose row count differs on every rank (including `0` rows on text-only microbatches); equal-chunk splitting along `batch_dim` fails on shape mismatch.
2. **Destination LLM `CP > 1` is blocked**: Every CP rank of a destination DP replica consumes that replica's full visual rows and shards the sequence internally, so in backward each CP rank only holds gradients for its local sequence chunk. Without an `all_reduce(SUM)` across `dest_cp_pg` before routing gradients back to the encoder, encoder gradients are incomplete.
3. **Rigid Phase-1 concatenation**: Concatenating all microbatches before encoding prevents passing arbitrary variable-layout encoder inputs or custom LLM `lm_forward_step` callbacks.

## Summary of Changes & Design Rationale

- **`megatron/core/models/mimo/comm/colocated_communicator.py`** (+190/-48):
  - Allow `dest_grid` `cp > 1` (while still rejecting `src_grid` `cp > 1`), generalize `dest_replicas` over `(tp, cp, pp)`, extract `dest_cp_pg`, and validate sample alignment / gather order at init (`_validate_sample_alignment`, `_validate_gather_order`).
  - Add `_ColocatedCommunicateRows` (activated when `num_dest_rows` is passed to `communicate()`): exchanges per-rank row counts via `exchange_row_counts()`, validates row conservation, and uses padded `all_gather_into_tensor` (`_all_gather_rows`, padding to `max(max(counts), 1)`) + `narrow` so **0-row ranks participate safely in NCCL collectives without hanging**.
  - Add `_sum_over_dest_cp()` in both `_ColocatedCommunicate.backward` and `_ColocatedCommunicateRows.backward`.
- **`megatron/core/models/mimo/model/base.py`** (+15/-6): Optional `input_ids=None` argument on `encode_and_communicate()` / `_apply_colocated_comms()` to derive `num_dest_rows` from special-token counts (100% backward-compatible when omitted).
- **`megatron/core/models/mimo/colocated_schedule.py`** (+87/-14): Optional `inputs_pre_sliced=False` and `lm_forward_step=None` parameters; when `inputs_pre_sliced=True`, encodes/bridges per microbatch in Phase 1 (`_encode_microbatches`) and runs one deterministic `torch.autograd.backward(outputs, grad_tensors=grads)` in Phase 3.
- **Unit Tests**: `tests/unit_tests/models/mimo/test_mimo_colocated_rows.py` (+191) and updated `test_mimo_colocated_communicator.py` (+8/-6).

## Verification & Minimal Reproducer

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_colocated_rows.py tests/unit_tests/models/mimo/test_mimo_colocated_communicator.py
```

- Result: **12 passed** (`test_mimo_colocated_rows.py`, covering uneven/0-row routing, `fan_in`/`fan_out`, and `CP=2, PP=2, DP=2` backward parity) + **25 passed** (`test_mimo_colocated_communicator.py`) across all 8 GPUs.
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
