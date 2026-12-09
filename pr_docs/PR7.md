<!-- Suggested PR Title: [MIMO] Add schedule-driven encoder activation and DDP param/grad offload (Offload v2) -->
<!-- Branch: pr7-mimo-encoder-offload | Base: pr6b-mimo-bubble-engine | Commit: 6b536fa -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds `BubbleEncoderOffload` (`encoder_offload.py`) combining keyed async CPU activation offloading backed by a reusable `PinnedHostArena` with mid-pipeline encoder DDP parameter and gradient buffer shrink/regrow around LLM 1F1B peak memory, plus coarse `offload_encoder` support for the 3-phase path.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **`megatron/core/models/mimo/encoder_offload.py`**:
  - `PinnedHostArena`: reusable pinned CPU memory pool preventing per-step `cudaHostAlloc` fragmentation.
  - `BubbleEncoderOffload`: keyed `(mb, chunk)` `saved_tensors_hooks` with async D2H/H2D streams, configurable `prefetch_depth` / `restore_lead`, and `storage.resize_(0)` shrink/regrow of encoder DDP `param_data` / `grad_data` buffers.
- **`megatron/core/models/mimo/bubble_schedule/engine.py`**: Wraps step execution in `try/finally` calling `ensure_ready_for_backward()` before `finalize_mimo_grads` and `end_step()` on exit so encoder DDP buffers are always restored before optimizer step or checkpoint save.
- **`megatron/core/models/mimo/colocated_schedule.py`**: Adds `offload_encoder=False` with `try/finally` reload safety.
- **Unit Test**: `tests/unit_tests/models/mimo/test_mimo_encoder_offload.py`:
  - 4-way `overlap_grad_reduce × use_distributed_optimizer` matrix verifying exact Step-0 grad & 3-step param parity + measurable CUDA memory savings.
  - Coarse 3-phase `offload_encoder=True` parity.
  - `torch_dist` 6-step continuous vs 3+3 resume parity with Offload v2 ON.
  - 50-step stability test verifying flat `PinnedHostArena` (`arena[49] == arena[9]`) and `< 2 MiB` CUDA drift.

## Verification

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_encoder_offload.py
```
- Result: **7 passed** on all 8 ranks (0 failed, 0 skipped).
- Cumulative 8-GPU regression across all 6 MIMO suites (`PR-3..PR-7`): **90 passed, 0 failed, 0 skipped**.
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
