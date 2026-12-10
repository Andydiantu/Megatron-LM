# PR-2: `[Bridge][Qwen3-VL] Handle empty grid_thw in Qwen3VLVisionModel.forward`

> **Branch**: `pr2-qwen3vl-empty-vision-grid` -> **Base**: `NVIDIA/Megatron-LM:main`
> **Live PR**: https://github.com/NVIDIA/Megatron-LM/pull/10351
> **HEAD**: `195a594cc` (4 commits on `upstream/main`; squashed on merge)
> **Diff**: 2 files (`megatron/bridge/models/qwen/qwen3/modeling/vision_model.py` +23/-0, `tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py` +454/-0)

---

### Copy-paste into GitHub PR description:

## Issue tracking

N/A (standalone bug fix directly on `main`).

## Motivation / Root Cause

In multimodal training with mixed text-only/vision batches or dynamic encoder DP sharding (e.g., MIMO / `dist_train` calling `Qwen3VLVisionModel` directly), a rank frequently receives `grid_thw` of shape `(0, 3)`.

1. **Crash today**: `Qwen3VLVisionModel.forward()` has no empty-grid guard and enters `build_packed_seq_params(grid_thw)` where `seqlens.max()` raises:
   ```text
   RuntimeError: max(): Expected reduction dim to be specified for input.numel() == 0
   ```
   (and `fast_pos_embed_interpolate` / `rot_pos_emb` also fail on 0-row grids).
2. **Why bypassing submodules / returning detached zeros fails in distributed training**:
   - **Parameter gather deadlock (`overlap_param_gather=True, align_param_gather=False`)**: Megatron DDP attaches forward pre-hooks to child submodules to wait on and cascade multi-bucket `all_gather`s. Skipping submodules leaves later buckets never dispatched on the empty rank while non-empty DP peers block.
   - **Backward gradient-sync deadlock (`overlap_grad_reduce=True` / PyTorch DDP)**: Returning detached empty tensors skips the ViT backward pass on the empty rank while non-empty peers wait on gradient bucket collectives.
   - **CUDA Graphs**: Skipping the ViT forward on some DP ranks breaks CUDA-graph capture / replay alignment across DP peers.

## Summary of Changes & Design Rationale

- **`megatron/bridge/models/qwen/qwen3/modeling/vision_model.py`** (+23):
  - When `grid_thw.shape[0] == 0`, synthesizes a minimal 1-merged-token dummy image (`grid_thw = [[1, merge, merge]]`, `hidden_states = zeros((merge * merge, patch_dim))`) and executes the **real** `Qwen3VLVisionModel.forward()` path (`patch_embed` -> `pos_embed` -> `rot_pos_emb` -> CUDA-graph padding -> `decoder` with `deepstack_merger_list` -> `merger`).
  - Before returning, binds `hidden_states` and all `deepstack_feature_lists` through a shared zero-weight scalar anchor (`zero_anchor = (hidden_states * 0).sum() + sum((feat * 0).sum() for feat in deepstack_feature_lists)`) and slices all outputs back to 0 rows (`[:0] + zero_anchor`).
  - **Why this is clean & maintenance-free**:
    - No manual parameter ordering or private DDP hook plumbing: every submodule forward pre-hook (`overlap_param_gather`), backward grad hook (`overlap_grad_reduce`), and CUDA-graph padding/unpadding step executes identically to non-empty DP peers.
    - Returns `(0, out_hidden_size)` and `[(0, out_hidden_size), ...]` with exact zero gradients (even if downstream only differentiates through `hidden_states` and skips `deepstack_feature_lists`), so downstream callers (MIMO, `dist_train`, or `Qwen3VLModel`) never hit media placeholder count mismatches.
    - Handles `hidden_states=None`, `torch.no_grad()`, and frozen encoders cleanly.
- **`tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py`** (+454): 7 unit tests exercising the real `Qwen3VLVisionModel.forward()` end-to-end:
  - Output shapes, bf16 dtype preservation, and exact finite zero gradients;
  - `hidden_states=None` and all-frozen encoder safety;
  - `torch.no_grad()` detached output safety;
  - Exact submodule `forward_pre_hook` parity between empty and non-empty inputs (both grad-enabled and `no_grad()`);
  - CUDA-graph padding/unpadding path (`cuda_graph_impl="transformer_engine"`);
  - 2-GPU PyTorch `nn.parallel.DistributedDataParallel` mixed empty/non-empty backward sync;
  - 2-GPU Megatron `DistributedDataParallel` with `overlap_param_gather=True`, `align_param_gather=False`, `overlap_grad_reduce=True`, `use_distributed_optimizer=True`, and multi-bucket gather cascade across 2 steps (`is_first_batch=True` and steady-state overlapped `reduce_scatter`) x 2 microbatches (`no_sync()` + synced microbatch), verifying corrupted remote bucket shards are restored by real `all_gather` on both ranks and gradients are finite & non-zero.

## Verification & Minimal Reproducer

```bash
torchrun --nproc_per_node=2 -m pytest -v tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py
```

- Single-rank CPU: **5 passed, 2 skipped** in 0.65s.
- 2-GPU H20 `torchrun`: **7 passed** on both ranks (0 failed, 0 skipped).
- Lint & guardrails: `black --skip-magic-trailing-comma --skip-string-normalization --check`, `isort --check`, `ruff check --no-fix`, `tools/check_copyright.py`, and `tools/check_kernel_determinism_coverage.py` all pass (`rc=0`); 0 `parallel_state` calls.

## Code provenance

Original implementation authored for `NVIDIA/Megatron-LM` (no external code copied).

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [ ] I have added relevant functional tests
- [x] Kernel determinism check (`tools/check_kernel_determinism_coverage.py`) verified (no custom GPU kernels modified)
- [x] Copyright header check (`tools/check_copyright.py`) verified
- [x] Process group usage check verified (0 new global `parallel_state` reads)
- [x] I have added proper typing to my code (`style-guide.md` compliant, including `-> None` on constructors)
- [ ] I have added relevant documentation
- [x] I have run `black`, `isort`, and `ruff` matching `tools/autoformat.sh`
