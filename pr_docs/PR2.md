# PR-2: `[Bridge][Qwen3-VL] Handle empty grid_thw in Qwen3VLVisionModel.forward`

> **Branch**: `pr2-qwen3vl-empty-vision-grid` -> **Base**: `NVIDIA/Megatron-LM:main`
> **Live PR**: https://github.com/NVIDIA/Megatron-LM/pull/10351
> **HEAD**: `980915b58` (3 commits on `upstream/main`: `d5ceb7722` + `980915b58`)
> **Diff**: 2 files (`megatron/bridge/models/qwen/qwen3/modeling/vision_model.py` +95/-0, `tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py` +376/-0)

---

### Copy-paste into GitHub PR description:

## Issue tracking

N/A (standalone bug fix directly on `main`).

## Motivation / Root Cause

In multimodal training with mixed text-only/vision batches or dynamic encoder DP sharding, a rank frequently receives `grid_thw` of shape `(0, 3)`.

1. **Crash today**: `Qwen3VLVisionModel.forward()` has no empty-grid guard and immediately enters `build_packed_seq_params(grid_thw)` where `seqlens.max()` raises:
   ```text
   RuntimeError: max(): Expected reduction dim to be specified for input.numel() == 0
   ```
   (and `fast_pos_embed_interpolate` / `rot_pos_emb` also fail on 0-row grids).
2. **Why a naive early `return torch.zeros((0, H)), [...]` deadlocks under DDP**:
   - **Parameter gather deadlock (`overlap_param_gather=True, align_param_gather=False`)**: Megatron DDP attaches forward pre-hooks to child submodules to wait on each bucket's `all_gather` and dispatch the next bucket's `all_gather`. Skipping all child submodules on an empty-grid rank leaves later buckets never dispatched on that rank while non-empty DP peers block waiting on NCCL `all_gather`.
   - **Backward gradient-sync deadlock (`overlap_grad_reduce=True` / PyTorch DDP)**: Returning a detached empty tensor causes the empty-grid rank to skip the ViT backward pass completely while non-empty peers wait on DDP gradient bucket collectives (`reduce_scatter` / `all_reduce`).

## Summary of Changes & Design Rationale

- **`megatron/bridge/models/qwen/qwen3/modeling/vision_model.py`** (+95):
  - Early-return guard `if grid_thw.shape[0] == 0: return self._empty_output(hidden_states)`.
  - **`_ordered_forward_parameters(module)` + `ensure_params_ready(ordered_params)`**: Collects parameters in the exact submodule execution order of `Qwen3VLVisionModel.forward()` (`patch_embed` -> `pos_embed` -> `rotary_pos_emb` -> `decoder.layers` interleaved with `decoder.deepstack_merger_list` -> `decoder.final_layernorm` -> `merger`) and calls `megatron.core.utils.ensure_params_ready(ordered_params)` on both grad-enabled and `torch.no_grad()` paths. This triggers Megatron DDP's `_BucketParamReadyCallback` in the exact same bucket order as non-empty DP peers (and is an O(1) no-op on already-gathered microbatches or outside Megatron DDP).
  - **`_empty_output()`**: Returns `(0, out_hidden_size)` plus a list of `(0, out_hidden_size)` tensors matching `len(deepstack_visual_indexes)`, aligned to `hidden_states.device` and `torch.get_autocast_dtype(device.type)` when autocast is active.
  - Under `torch.is_grad_enabled()`, builds a minimal single-element anchor across trainable parameters (`p.numel() > 0`) in forward order:
    ```python
    trainable = [
        p.reshape(-1)[0].to(dtype=out_dtype)
        for p in ordered_params
        if p.requires_grad and p.numel() > 0
    ]
    anchor = (torch.stack(trainable) * 0).sum()
    ```
    - **Why single-element `p.reshape(-1)[0]` instead of `p.sum()`**: Attaching 1 scalar per parameter is sufficient for autograd to register exact zero gradients on every trainable parameter tensor and fire all DDP buckets in matching reverse-forward order, while avoiding full-tensor reduction overhead and bf16 sum overflow (`inf * 0 -> NaN`) on large weights.
    - **Zero autograd overhead under inference**: Anchor graph construction is skipped under `torch.no_grad()` / `torch.inference_mode()` while `ensure_params_ready` still completes any pending parameter gathers.
    - **Frozen encoder safe**: Falls back cleanly to a scalar zero when no parameter has `requires_grad=True`.
- **`tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py`** (+372): 6 unit tests covering:
  - Output shapes, mixed-precision dtype preservation, and exact zero gradients;
  - All-frozen encoder safety;
  - `torch.no_grad()` detached output safety;
  - Parameter-ready callback invocation order matching interleaved `decoder.layers` / `deepstack_merger_list` / `final_layernorm` / `merger` (both grad-enabled and `no_grad()`);
  - 2-GPU PyTorch `nn.parallel.DistributedDataParallel` mixed empty/non-empty backward sync;
  - 2-GPU Megatron `DistributedDataParallel` with `overlap_param_gather=True`, `align_param_gather=False`, `overlap_grad_reduce=True`, `use_distributed_optimizer=True`, and 6 parameter buckets across 2 training steps (`is_first_batch=True` and steady-state overlapped `reduce_scatter`) x 2 microbatches (`no_sync()` + synced microbatch), verifying corrupted remote bucket shards are restored by real `all_gather` on both ranks and gradients are finite & non-zero.

## Verification & Minimal Reproducer

Running the 2-GPU test suite verifies deadlock-free multi-bucket `overlap_param_gather` and `overlap_grad_reduce` on mixed empty/non-empty ranks:

```bash
torchrun --nproc_per_node=2 -m pytest -v tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py
```

- Single-rank CPU: **4 passed, 2 skipped** in 0.69s.
- 2-GPU H20 `torchrun`: **6 passed** on both ranks in 3.29s (0 failed, 0 skipped).
- Lint & guardrails: `black --skip-magic-trailing-comma --skip-string-normalization --check`, `isort --check`, `ruff check --no-fix`, and `tools/check_kernel_determinism_coverage.py` all pass (`rc=0`); 0 `parallel_state` calls.

## Code provenance

Original implementation authored for `NVIDIA/Megatron-LM` (no external code copied).

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [ ] I have added relevant functional tests
- [x] Kernel determinism check (`tools/check_kernel_determinism_coverage.py`) verified (no custom GPU kernels modified)
- [x] Process group usage check verified (0 new global `parallel_state` reads)
- [x] I have added proper typing to my code
- [ ] I have added relevant documentation
- [x] I have run `black`, `isort`, and `ruff` matching `tools/autoformat.sh`
