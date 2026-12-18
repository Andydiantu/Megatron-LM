<!-- Suggested PR Title: [MIMO] Add attention-aware window-level visual sharding planner (WinPlan) -->
<!-- Branch: pr5-mimo-colocated-winplan | Base: pr4-colocated-variable-rows-and-cp | Commit: 1611fdb0a -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds a standalone, pure-Python, zero-collective window-level visual sharding planner (`WindowShardPlan`, `WinSegment`, `plan_window_subset`, `slice_visual_tensors_for_slot`) in `megatron/core/models/mimo/colocated_winplan.py` to eliminate per-microbatch encoder load imbalance in colocated MIMO training.

## Issue tracking

Linked issue: <!-- Link RFC-1 issue after creation -->

## Motivation / Root Cause

In real multimodal datasets (e.g., DocVQA, MMMU, mixed text + high-resolution documents), visual load varies dramatically across microbatches (from 0 images to 16+ high-res images). In baseline 3-phase colocated execution (`#4784`), assigning each encoder DP rank a fixed microbatch causes all other ranks to stall at Phase-1 / Phase-3 synchronization barriers waiting on the single heaviest microbatch, while also spiking peak memory on that rank.

## Summary of Changes & Design Rationale

- **`megatron/core/models/mimo/colocated_winplan.py`** (+316, new standalone file, zero edits to existing code):
  - **Order-preserving exact min-max partition (`partition_minmax`)**: Expands `(t, h, w)` visual entries across any microbatch subset (`mbs`) into frame-level atomic units (`t == 1`), weights each frame by `patches` (`h*w`), attention-aware `cost` (`p + p^2 // 6600`), or `images` (`1`), and computes the **exact optimal contiguous `P`-way partition minimizing max stage load** via binary search + greedy fill (`O(N log sum(w))`).
  - **Why contiguous order-preserving partitioning instead of arbitrary bin-packing (e.g. LPT)**: Preserving global row order means downstream variable-row bridge routing (`PR-4`) reconstructs every microbatch's embeddings in exact original order with **zero extra permutation/unpermutation collectives**.
  - **Zero control-plane communication**: Every rank in a replica sees identical host `grid_thw` metadata and deterministically derives the exact same `WindowShardPlan`.
  - **Adjacent frame coalescing + empty-slot safety**: Coalesces consecutive frames of the same `(mb, entry_idx)` into a single `WinSegment`, enforces strict row conservation (`sum(slot_rows) == total_rows`), and `slice_visual_tensors_for_slot()` returns properly typed/shaped `(0, *tail)` / `(0, 3)` tensors for empty slots.
- **`tests/unit_tests/models/mimo/test_mimo_colocated_winplan.py`** (+232): 10 unit tests covering `partition_minmax` optimality, row/patch conservation, video temporal-frame splitting, empty/text-only windows, extreme skew reduction (`max_over_ideal`), and round-trip tensor slice/concat equivalence.

## Verification & Minimal Reproducer

```bash
pytest -v tests/unit_tests/models/mimo/test_mimo_colocated_winplan.py
```

- Result: **10 passed** (0 failed, 0 skipped; pure CPU + optional CUDA tensor check).
- End-to-end 2×8 H20-3e (`PP=8 × DP=2`, ~13B GPT + 386M ViT) speedup vs `native` 3-phase: **1.087×** (Synthetic Skewed), **1.094×** (DocVQA 500), **1.040×** (MMMU 300), with **-6.5 to -11.8 GB** lower peak GPU memory vs `plain` (see RFC-1).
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
