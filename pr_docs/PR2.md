<!-- Suggested PR Title: [Bridge][Qwen3-VL] Handle empty grid_thw in Qwen3VLVisionModel.forward -->
<!-- Branch: pr2-qwen3vl-empty-vision-grid | Base: main | Commit: 0187072 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Handles text-only / zero-image microbatches (`grid_thw.shape[0] == 0`) cleanly in `Qwen3VLVisionModel.forward()` by returning zero-row outputs with matching dtype/device and a zero-overhead autograd anchor over trainable parameters so DDP backward stays synchronized without deadlocking.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **File**: `megatron/bridge/models/qwen_vl/modelling_qwen3_vl/vision_model.py` (+38 lines).
- Avoids crashes inside `build_packed_seq_params` / `fast_pos_embed_interpolate` / `rot_pos_emb` on empty grids (`grid_thw.shape[0] == 0`).
- Preserves autocast output dtype and returns matching `(0, out_hidden_size)` main + `deepstack_visual_indexes` outputs.
- Under `torch.is_grad_enabled()`, attaches a minimal single-element anchor `(torch.stack([p.reshape(-1)[0].to(dtype=out_dtype) ...]) * 0).sum()` across trainable parameters (`p.numel() > 0`) so ranks receiving 0 images still participate in all DDP gradient buckets with exact zero gradients—avoiding both full-tensor reduction overhead and bf16 sum overflow on large weights, and skipping the anchor entirely under `no_grad()` / `inference_mode()`.
- **Unit Test**: `tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py` (+166 lines; covers empty output shapes/dtypes, autocast, `no_grad` + large-weight overflow safety, and 2-GPU mixed image + text-only DDP backward).

## Verification

```bash
torchrun --nproc_per_node=2 -m pytest -v tests/unit_tests/bridge/qwen_vl/test_vision_model_empty_grid.py
```
- Result: **4 passed** on both ranks in 4.29s (0 failed, 0 skipped).
- Lint: `ruff`, `isort`, `black` clean on added/modified code.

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
