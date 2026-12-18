<!-- Suggested PR Title: [MIMO] Add schedule-driven encoder activation and DDP param/grad offload (Offload v2) -->
<!-- Branch: pr7-mimo-encoder-offload | Base: pr6b-mimo-bubble-engine | Commit: e8b4fa795 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds schedule-driven encoder CPU offloading (`BubbleEncoderOffload` in `megatron/core/models/mimo/encoder_offload.py`) and coarse 3-phase `offload_encoder=False`, freeing encoder activations and encoder DDP parameter/gradient buffers during peak LLM 1F1B memory while keeping `torch_dist` checkpoints completely transparent.

## Issue tracking

Linked issue: <!-- Link RFC-2 issue after creation -->

## Motivation / Root Cause

During the steady-state middle of LLM 1F1B (`PP > 1`), encoder weights, DDP gradient buffers, and saved encoder activations sit idle on GPU at the exact moment LLM activations hit peak memory. Naive per-step `pin_memory()` offloading causes `cudaHostAlloc` fragmentation and blocks GPU streams, while unguarded buffer freeing can corrupt `finalize_mimo_grads`, `optimizer.step()`, or checkpoint saves.

## Summary of Changes & Design Rationale

- **`megatron/core/models/mimo/encoder_offload.py`**:
  - `PinnedHostArena`: Reusable pinned CPU host pool preventing per-step `cudaHostAlloc` fragmentation (verified flat over 50 steps).
  - `BubbleEncoderOffload`: Keyed `(mb, chunk)` `torch.autograd.graph.saved_tensors_hooks` with async D2H/H2D CUDA streams and configurable `prefetch_depth` / `restore_lead`, combined with mid-pipeline encoder DDP `param_data` / `grad_data` `storage.resize_(0)` shrink/regrow.
- **`megatron/core/models/mimo/bubble_schedule/engine.py`**: Wraps step execution in `try/finally` calling `ensure_ready_for_backward()` before `finalize_mimo_grads` and `end_step()` on exit so encoder DDP buffers are guaranteed resident before optimizer step and checkpoint save.
- **`megatron/core/models/mimo/colocated_schedule.py`**: Opt-in `offload_encoder=False` for 3-phase runs with `try/finally` reload safety.
- **`tests/unit_tests/models/mimo/test_mimo_encoder_offload.py`**:
  - 4-way `overlap_grad_reduce × use_distributed_optimizer` parity + measured peak CUDA memory reduction.
  - Coarse 3-phase `offload_encoder=True` parity and `torch_dist` 6-step vs 3+3 resume parity.
  - 50-step stability check confirming flat `PinnedHostArena` (`arena[49] == arena[9]`) and `< 2 MiB` CUDA memory drift.

## Verification & Minimal Reproducer

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_encoder_offload.py
```

- Result: **7 passed** on all 8 ranks (0 failed, 0 skipped).
- Cumulative 8-GPU regression across all 6 MIMO suites (`PR-3..PR-7`): **90 passed, 0 failed, 0 skipped**.
- Coverage boundary: `BubbleEncoderOffload` parameter/gradient buffer shrink/regrow targets Megatron DDP (`buffers`/`expert_parallel_buffers`) and raises a clear `ValueError` on non-DDP / Megatron-FSDP wrappers. Megatron-FSDP ZeRO-3 and live TE CUDA-graph capture are not tested end-to-end.
- Lint & guardrails: `tools/check_copyright.py`, `black`, `isort`, `ruff`, and `tools/check_kernel_determinism_coverage.py` pass (`rc=0`).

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
