# PR-2: `[Bridge][Qwen3-VL] Handle empty grid_thw in Qwen3VLVisionModel and Qwen3VLModel`

> **Branch**: `pr2-qwen3vl-empty-vision-grid` -> **Base**: `NVIDIA/Megatron-LM:main`
> **Live PR**: https://github.com/NVIDIA/Megatron-LM/pull/10351 (**Merged** into `NVIDIA/Megatron-LM:main` on 2026-12-15)
> **HEAD**: `46287b3c3` (5 commits on `upstream/main`; squashed on merge)
> **Diff**: 3 files (`megatron/bridge/models/qwen/qwen3/modeling/vision_model.py` +20/-0, `megatron/bridge/models/qwen/qwen3/modeling/model.py` +23/-20, `tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py` +874/-0)

---

### Copy-paste into GitHub PR description:

- [x] I, the PR author, have personally reviewed every line of this PR.

## What does this PR do?

Handles empty visual inputs (`grid_thw.shape[0] == 0`, text-only microbatches with `pixel_values=None`, and empty `vision_dp_when_cp` CP shards) cleanly across both `Qwen3VLVisionModel.forward()` and `Qwen3VLModel.forward()` (and `Qwen35VLHybridModel`, which inherits `Qwen3VLModel.forward()`) via a minimal 1-merged-token dummy forward + zero-anchored empty slice, avoiding crashes and DDP deadlocks (`overlap_param_gather` / `overlap_grad_reduce`) while keeping text-only injection behavior untouched.

## Issue tracking

N/A (standalone bug fix directly on `main`).

## Motivation / Root Cause

In multimodal training with mixed text-only/vision microbatches, `vision_dp_when_cp=True`, or dynamic encoder DP sharding (e.g., MIMO / `dist_train` calling `Qwen3VLVisionModel` directly), a rank frequently receives no visual inputs (`pixel_values=None` or `grid_thw` of shape `(0, 3)`).

1. **Crash in `Qwen3VLVisionModel.forward()`**: There is no empty-grid guard, so `build_packed_seq_params(grid_thw)` hits `seqlens.max()` and raises:
   ```text
   RuntimeError: max(): Expected reduction dim to be specified for input.numel() == 0
   ```
   (and `fast_pos_embed_interpolate` / `rot_pos_emb` also fail on 0-row grids).
2. **Skipped `vision_model` / detached zeros in `Qwen3VLModel.forward()`**:
   - On text-only microbatches (`vision_grid_thw is None`), `Qwen3VLModel.forward()` skips `self.vision_model(...)` completely.
   - Under `vision_dp_when_cp=True`, an empty CP rank (`vision_data.shape[0] == 0`) skips `self.vision_model(...)` and constructs detached `torch.zeros(...)`.
3. **Why bypassing submodules / returning detached zeros deadlocks in distributed training**:
   - **Parameter gather deadlock (`overlap_param_gather=True, align_param_gather=False`)**: Megatron DDP attaches forward pre-hooks to child submodules to wait on and cascade multi-bucket `all_gather`s. Skipping `vision_model` submodules leaves later buckets never dispatched on the empty rank while non-empty DP peers block.
   - **Backward gradient-sync deadlock (`overlap_grad_reduce=True` / PyTorch DDP)**: Skipping `vision_model` or returning detached zeros omits ViT backward on the empty rank while non-empty peers wait on gradient bucket collectives.
   - **FSDP / CUDA Graphs alignment**: In parameter-sharded FSDP (`model_weight_buffer` all-gathers even for frozen weights) and vision CUDA graphs, skipping `vision_model` forward on empty ranks diverges from multimodal peers.

## Summary of Changes & Design Rationale

- **`megatron/bridge/models/qwen/qwen3/modeling/vision_model.py`** (`+20/-0`):
  - When `grid_thw.shape[0] == 0`, synthesizes a minimal 1-merged-token dummy image anchored to `self.pos_embed.weight.device` with config-derived `patch_dim = in_channels * temporal_patch_size * patch_size**2` (`grid_thw = [[1, merge, merge]]`, `hidden_states = zeros((merge * merge, patch_dim))`) and runs the **real** `Qwen3VLVisionModel.forward()` path (`patch_embed` -> `pos_embed` -> `rot_pos_emb` -> CUDA-graph padding -> `decoder` with `deepstack_merger_list` -> `merger`).
  - Before returning, attaches a zero-weight scalar anchor independently to `hidden_states` and each `deepstack_feature_lists` entry (`t[:0] + (t * 0).sum()`) and slices back to 0 rows, returning `(0, out_hidden_size)` and `[(0, out_hidden_size), ...]` with exact zero gradients.
  - Independent per-output anchors keep the active grad parameter set symmetric across ranks for both full-output callers (`Qwen3VLModel`) and primary-only callers (`MIMO` `ModalitySubmodules.encode()`).
- **`megatron/bridge/models/qwen/qwen3/modeling/model.py`** (`+23/-20`, net `+3` lines):
  - **Empty CP shard (`vision_dp_when_cp=True`)**: Removes the 15-line detached `torch.zeros` fallback and routes non-`dist_train` calls (including empty `(0, 3)` CP shards produced by `get_vision_cp_data` + `collapse_thw`) through `self.vision_model(hidden_states=vision_data, grid_thw=vision_grid_thw)` directly.
  - **Text-only microbatch (`elif self.vision_model is not None and not self.use_dist_train:`)**: Calls `self.vision_model(hidden_states=None, grid_thw=torch.empty((0, 3), dtype=torch.long))` unconditionally whenever `vision_model` is present (so Megatron DDP hooks, FSDP sharded-weight all-gathers including frozen ViT weights, and vision CUDA graphs stay aligned), then adds the exact-zero scalar anchor `sum((feat.sum() for feat in empty_deepstack), empty_vision_embeds.sum())` to `combined_embeddings` (avoiding the redundant `.clone()` on text-only batches). `vision_embeds=None`, `vision_mask=None`, and `deepstack_feature_lists=None` remain untouched so downstream injection/mask/packed/CP/SP paths are unaffected.
  - **Note on trade-off & scope**: Running a 4-patch (`[1, 2, 2]`) dummy forward unconditionally means frozen-ViT / `eval()` text-only batches on `Qwen3VLModel` also execute one tiny dummy ViT forward (negligible vs LLM compute; pure-text workloads normally omit ViT). A separate pre-existing edge case in `reorganize_inputs()` (`utils.py:307-376`, where explicit empty tensors `(0, D)` / `(0, 3)` return a non-`None` all-`False` `vision_mask` or hit `torch.cat([])` when both image and video are empty tensors) is intentionally left out of this PR and can be addressed in a small follow-up if desired.
- **`tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py`** (`+874/-0`): 13 unit & multi-GPU tests exercising real `Qwen3VLVisionModel.forward()` and `Qwen3VLModel.forward()`:
  - `Qwen3VLVisionModel`: output shapes/bf16 dtype/exact zero grads, `hidden_states=None` & frozen params, `torch.no_grad()`, exact submodule `forward_pre_hook` parity, CUDA-graph padding/unpadding path, zero-width `(0, 0)` pixels, primary-only backward grad-set parity, multi-GPU PyTorch DDP mixed sync, and multi-GPU Megatron DDP (`overlap_param_gather=True, align_param_gather=False, overlap_grad_reduce=True, use_distributed_optimizer=True`, CPU empty inputs aligned to CUDA, multi-bucket gather cascade across 2 steps x 2 microbatches).
  - `Qwen3VLModel`: text-only dummy forward & skipped visual injection (`visual_pos_masks=None`, `deepstack_visual_embeds=None`), frozen-vision sync + `vision_model=None` parity, empty CP shard (`vision_dp_when_cp=True`) dummy path, and real multi-GPU Megatron DDP mixed text-only/image sync (Rank 0 image + `<image>` token, Ranks 1..N-1 `pixel_values=None, image_grid_thw=None`, 2 steps x 2 microbatches).

## Verification & Minimal Reproducer

```bash
torchrun --nproc_per_node=8 -m pytest -v \
  tests/unit_tests/bridge/qwen_vl/test_pipeline_padding_mask.py \
  tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py
```

- **Single-rank CPU** (`CUDA_VISIBLE_DEVICES=""`): **12 passed, 3 skipped, 0 failed** (43.3s).
- **8-GPU H20 `torchrun`** (real NCCL, PyTorch DDP + Megatron DDP with `overlap_param_gather=True, align_param_gather=False, overlap_grad_reduce=True, use_distributed_optimizer=True`): **15 passed, 0 failed, 0 skipped on all 8 ranks** (42.9s).
- **Coverage boundary**: Multi-GPU PyTorch DDP and Megatron DDP (`overlap_param_gather` / `overlap_grad_reduce` / `use_distributed_optimizer`) are verified on 8x H20 GPUs; CUDA-graph padding/unpadding, frozen-vision sync, and empty CP shards are unit-tested on CPU (end-to-end FSDP ZeRO-3 and live TE CUDA-graph capture integration were not separately run here, though both follow the same real submodule forward path).
- **Lint & guardrails**: `black --skip-magic-trailing-comma --skip-string-normalization`, `isort`, `ruff check --no-fix`, `tools/check_copyright.py`, `tools/check_kernel_determinism_coverage.py --base-ref upstream/main`, and `style-guide.md` (`-> None` on `__init__`, double quotes) all pass (`rc=0`); 0 `parallel_state` calls.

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
