<!-- Suggested PR Title: [Bridge][Qwen3-VL] Handle empty grid_thw in Qwen3VLVisionModel.forward -->
<!-- Branch: pr2-qwen3vl-empty-vision-grid | Base: main | Commit: 82085e2c1 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Handles empty visual inputs (`grid_thw.shape[0] == 0` — e.g., text-only microbatches or empty encoder DP shards) cleanly in `Qwen3VLVisionModel.forward()` without crashing or deadlocking DDP backward.

## Issue tracking

Linked issue: <!-- Link RFC-1 issue after creation -->

## Motivation / Root Cause

In multimodal training with mixed text-only/vision batches or dynamic encoder DP sharding, a rank frequently receives `grid_thw` of shape `(0, 3)`.

1. **Crash today**: `Qwen3VLVisionModel.forward()` has no empty-grid guard and immediately enters `build_packed_seq_params(grid_thw)` where `seqlens.max()` raises:
   ```text
   RuntimeError: max(): Expected reduction dim to be specified for input.numel() == 0
   ```
   (and `fast_pos_embed_interpolate` / `rot_pos_emb` also fail on 0-row grids).
2. **Why a naive `return torch.zeros((0, H)), [...]` fails under DDP**: If rank 0 receives images while rank 1 receives 0 images, returning a detached empty tensor causes rank 1 to skip the ViT backward pass completely. Rank 0 waits on DDP gradient bucket `all_reduce` collectives that rank 1 never triggers, resulting in an **NCCL deadlock** (especially with `overlap_grad_reduce=True`).

## Summary of Changes & Design Rationale

- **`megatron/bridge/models/qwen_vl/modelling_qwen3_vl/vision_model.py`** (+41):
  - Early-return guard `if grid_thw.shape[0] == 0: return self._empty_output(hidden_states)`.
  - `_empty_output()` returns `(0, out_hidden_size)` plus a list of `(0, out_hidden_size)` tensors matching `len(deepstack_visual_indexes)`, aligned to `hidden_states.device` and `torch.get_autocast_dtype(device.type)` when autocast is active.
  - Under `torch.is_grad_enabled()`, builds a minimal single-element anchor across trainable parameters (`p.numel() > 0`):
    ```python
    trainable = [p.reshape(-1)[0].to(dtype=out_dtype) for p in self.parameters() if p.requires_grad and p.numel() > 0]
    anchor = (torch.stack(trainable) * 0).sum()
    ```
    - **Why single-element `p.reshape(-1)[0]` instead of `p.sum()`**: Attaching 1 scalar per parameter is sufficient for autograd to register exact zero gradients on every trainable parameter tensor and fire all DDP buckets, while avoiding full-tensor reduction overhead and bf16 sum overflow (`inf * 0 -> NaN`) on large weights.
    - **Zero inference overhead**: Skipped completely under `torch.no_grad()` / `torch.inference_mode()`.
    - **Frozen encoder safe**: Falls back cleanly to a scalar zero when no parameter has `requires_grad=True`.
- **`tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py`** (+166): Covers output shapes/dtypes, autocast dtype preservation, `no_grad()` + large-weight bf16 overflow safety (`test_empty_grid_no_grad_and_large_weights_no_nan`), and a real 2-GPU DDP test where rank 0 has an image and rank 1 has `grid_thw` of shape `(0, 3)`.

## Verification & Minimal Reproducer

Running the 2-GPU test reproduces the `RuntimeError` before this PR (and verifies deadlock-free DDP backward + zero gradients on rank 1 after):

```bash
torchrun --nproc_per_node=2 -m pytest -v tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py
```

- Result: **4 passed** on both ranks in 4.29s (0 failed, 0 skipped).
- Lint: `black`, `isort`, `ruff` pass (`rc=0`).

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
