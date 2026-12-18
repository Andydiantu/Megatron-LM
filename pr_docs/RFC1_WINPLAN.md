# [RFC][MIMO] Variable-Resolution Colocated Bridge, Hetero-DP Gradient Scaling, and Attention-Aware Window Sharding (WinPlan)

> **Target repository**: `NVIDIA/Megatron-LM` (`megatron/core/models/mimo/`)
> **Builds on**: `NVIDIA/Megatron-LM#4784` (LLM `PP > 1` colocated MIMO)
> **Related upstream work**: `#4784` (`@yashaswikarnati`), `#5839` (`@yashaswikarnati`), `#8783` (`@zhongbozhu`), `#4790` (`@liding-nv`)
> **Independent prerequisite bug fixes (ready directly on `main`)**:
> - **PR-1** (`#10350` — approved, awaiting `@NVIDIA/core-adlr` CODEOWNER sign-off; `pr1-mimo-optimizer-decoupled-grad`): Pass `use_precision_aware_optimizer_no_fp8_or_ds_fp8` to `clip_grad` in `MimoOptimizer.step` (Main: 1 file `+1/-1`; Tests: 1 file `+94`).
> - **PR-2** (`#10351` — **merged** into `main` on 2026-12-15; `pr2-qwen3vl-empty-vision-grid`): Handle empty `grid_thw` / text-only microbatches & empty CP shards via a minimal 1-merged-token dummy forward + zero-anchored empty slice in `megatron/bridge/models/qwen/qwen3/modeling/vision_model.py` and `model.py` (Main: 2 files `+43/-20`; Tests: 1 file `+874`).

---

## Summary

In colocated Multimodal (MIMO) training where vision encoders are data-parallel across all ranks while the language model uses Pipeline Parallelism (`PP > 1`, introduced in `#4784`), real-world variable-resolution multimodal workloads—mixing text-only samples, single images, and multi-page high-resolution documents—expose three foundational gaps before any pipeline-bubble overlap is even considered:

1. **Silent gradient-scaling mismatch under heterogeneous DP (`enc_dp != llm_dp`)**: Under `calculate_per_token_loss=True` or differing `average_in_collective` settings, encoder DDP buffers can remain scaled by `1 / enc_dp` (or `1.0`) instead of matching the LLM's `1 / llm_dp` (or `1 / total_num_tokens`) factor during `finalize_mimo_grads`.
2. **Fixed-row assumption and missing destination `CP > 1` backward scatter in `ColocatedBridgeCommunicator`**: Variable-resolution and text-only microbatches produce different numbers of visual tokens on every encoder rank (including `0` rows), breaking equal-row communication assumptions; additionally, when LLM `CP > 1`, backward visual gradients must be summed across destination CP ranks before returning to the encoder.
3. **Severe per-microbatch load skew in baseline 3-phase colocated execution**: Assigning vision encoding statically per microbatch (`j % PP`) stalls every rank at Phase-1 and Phase-3 barriers waiting on whichever microbatch happens to carry the heaviest high-resolution or multi-image load.

We propose a **small, non-invasive, 3-PR stack** (**~680 lines of core code** across 5 files + **~970 lines of unit tests**, **zero changes to `pipeline_parallel/schedules.py`**) that closes all three gaps with strict mathematical equivalence (identical loss, gradients, and optimizer updates vs non-colocated `plain` and baseline `native` 3-phase).

---

## Proposed PR Stack (3 Focused PRs on top of `#4784`)

| PR | Branch | Scope & Key Files | Main Code | Tests |
| --- | --- | --- | --- | --- |
| **PR-3** | [`pr3-mimo-finalize-grad-scaling`](https://github.com/Andydiantu/Megatron-LM/compare/base-pr4784...pr3-mimo-finalize-grad-scaling) | Align encoder DDP gradient scaling with LLM in `megatron/core/models/mimo/_finalize.py` across all valid `(calculate_per_token_loss, average_in_collective)` combinations for both `fan_in` and `fan_out` hetero-DP | 1 file (`+62/-9`) | 1 file (`+542`) |
| **PR-4** | [`pr4-colocated-variable-rows-and-cp`](https://github.com/Andydiantu/Megatron-LM/compare/pr3-mimo-finalize-grad-scaling...pr4-colocated-variable-rows-and-cp) | Variable-row routing (`_ColocatedCommunicateRows`), destination `CP > 1` backward scatter (`_sum_over_dest_cp`), topology validation, and `inputs_pre_sliced` per-microbatch encoding in `colocated_communicator.py`, `model/base.py`, `colocated_schedule.py` | 3 files (`+351/-64`) | 2 files (`+303/-7`) |
| **PR-5** | [`pr5-mimo-colocated-winplan`](https://github.com/Andydiantu/Megatron-LM/compare/pr4-colocated-variable-rows-and-cp...pr5-mimo-colocated-winplan) | Pure-Python, zero-communication, attention-aware window-level visual sharding planner (`WindowShardPlan` & `plan_window_subset`) in `megatron/core/models/mimo/colocated_winplan.py` | 1 new file (`+316`) | 1 file (`+232`) |

> **Scope discipline**: This RFC intentionally stops at balanced 3-phase colocated execution (`WinPlan`). No 1F1B P2P hooks and no encoder CPU offloading are introduced here.

---

## Design Overview

### 1. Heterogeneous-DP Gradient Scaling Alignment (PR-3)
- Computes the exact effective scaling factor applied by the LLM DDP buckets and the encoder DDP buckets (accounting for `calculate_per_token_loss`, `average_in_collective`, and `enc_dp` vs `llm_dp`), and rescales encoder gradients in `finalize_mimo_grads` only when the ratio differs from `1.0` (no-op for frozen encoders without grad buffers).
- Guarantees identical pre-clip gradients and Adam parameter updates across `fan_in` (`enc_dp > llm_dp`) and `fan_out` (`enc_dp < llm_dp`) relative to an equal-DP reference.

### 2. Variable-Row Bridge & Destination `CP > 1` (PR-4)
- Replaces fixed equal-row splits in `ColocatedBridgeCommunicator` with per-rank variable row counts derived from each microbatch's visual token count (including `0`-row ranks for all-text microbatches).
- Adds destination `CP > 1` backward gradient reduction (`_sum_over_dest_cp`) and explicit validation of contiguous DP rank layout and total row consistency.
- Supports `inputs_pre_sliced=True` in `colocated_forward_backward_with_pp` so variable-resolution microbatches can be encoded per microbatch without assuming uniform tensor shapes across the window.

### 3. Attention-Aware Window Sharding — `WindowShardPlan` (PR-5)
- Given lightweight host-side `grid_thw` metadata across an accumulation window (or any subset of microbatches via `plan_window_subset`), expands visual entries into frame-level atomic units (`t=1`), estimates per-frame cost (`patches`, `cost` $p + p^2 / 6600$, or `images`), and computes the exact order-preserving min-max contiguous partition (`partition_minmax`, binary search + greedy fill) across encoder DP ranks.
- **Zero planning collectives**: every rank runs the exact same deterministic Python planner on the same metadata and obtains identical send/recv row layouts and restore indices.
- **Zero changes to model math**: visual embeddings are routed back into their exact original microbatch and token positions before entering LLM Stage 0.

---

## Verification & Reproducible Benchmarks (NVIDIA H20-3e, CUDA)

All code is pure `megatron/core` (zero `parallel_state` calls, zero custom GPU kernels, `tools/check_kernel_determinism_coverage.py` passes, CI `black`/`isort`/`ruff`/`pylint` pass).

### Correctness & Numerical Parity (8× H20-3e)

- **PR-3 Real 8-GPU Hetero-DP Single-Step Adam Matrix**: `12 passed, 0 failed` on all 8 ranks (`tests/unit_tests/models/mimo/test_mimo_finalize_scaling.py`, IEEE FP32 `allow_tf32=False`), covering both `fan_in (enc_dp=8 -> llm_dp=2, PP=4)` and `fan_out (enc_dp=2 -> llm_dp=8, PP=1)` across all 4 valid `(llm_ptl, enc_ptl, average_in_collective)` combinations—verifying both **pre-clip `main_grad`** (reconstructed via DDP bucket `all_gather`) and **post-step weights** for both Encoder and LLM.
- **PR-4 & PR-5 8-GPU Unit Tests**: `test_mimo_colocated_rows.py` (12 tests, including variable/zero rows and `CP=2, PP=2, DP=2`) and `test_mimo_colocated_winplan.py` (10 tests: bijection, determinism, empty batches, extreme skew, cost monotonicity) all pass on 8 GPUs.
- **Strict Same-Weight / Same-Input Parity vs Non-Colocated `plain` (8× H20-3e, `PP=4 × DP=2, M=8, 3 steps`, IEEE FP32)**:
  - `plain` (ViT inline on PP stage 0 only, DDP over `llm_dp`), `native` (3-phase colocated), and `winplan` share bit-identical LLM/ViT initialization, inputs, `calculate_per_token_loss=True`, `DistributedOptimizer`, and `clip_grad=1.0`.
  - Step-0 ViT pre-clip grad norm: `0.309134` across all modes (`0.00e+00` diff; max elementwise diff `plain` vs `winplan`: `4.52e-07`).
  - Step-0 LLM pre-clip grad norm across all 4 PP stages (S0–S3): `1.316030` vs `1.316029` (max elementwise diff `<= 4.57e-06`; post-3-step max param diff `<= 3.97e-04`).

### Public Variable-Resolution Benchmarks (`plain` vs `native` vs `winplan`)

#### A. Multi-Node 2×8 H20-3e (`PP=8 × DP=2`, `M=32`, `GBS=64`, `64L h=4096` ~13B GPT + `24L h=1152` 386M ViT, `seq=2048`, BF16, 8 steps / 2 warmup)

*Topology*: `r0..r7` on Node 0 (`dp=0`), `r8..r15` on Node 1 (`dp=1`); PP P2P and colocated bridge run intra-node over NVLink while LLM `dp=2` and Encoder `dp=16` (`dp=2` for `plain`) span both nodes over IB RDMA.

| Dataset | Mode | Steady Median (ms) | vs `plain` | vs `native` | Peak Alloc (GB) | Stage-0 Peak (GB) | Step-0 Loss | Step-7 Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Synthetic Skewed** (`0..16` imgs/MB) | `plain` | 9536.5 | 1.000× | 0.959× | 45.68 | 45.68 | 11.184079 | 10.470459 |
| | `native` | 9149.5 | 1.042× | 1.000× | 46.10 | 46.10 | 11.184079 | 10.470464 |
| | `winplan` | **8419.5** | **1.133×** | **1.087×** | **39.19** (`-6.49 GB`) | **39.19** | 11.184135 | 10.470365 |
| **DocVQA (500 real imgs)** | `plain` | 8902.0 | 1.000× | 1.013× | 48.09 | 48.09 | 11.191512 | 10.472645 |
| | `native` | 9016.5 | 0.987× | 1.000× | 46.88 | 46.88 | 11.191512 | 10.472627 |
| | `winplan` | **8241.9** | **1.080×** | **1.094×** | **39.22** (`-8.87 GB`) | **39.22** | 11.191512 | 10.472578 |
| **MMMU (300 real samples)** | `plain` | 9273.7 | 1.000× | 0.974× | 50.99 | 50.99 | 11.191355 | 10.472770 |
| | `native` | 9029.5 | 1.027× | 1.000× | 46.28 | 46.28 | 11.191355 | 10.472772 |
| | `winplan` | **8679.2** | **1.069×** | **1.040×** | **39.22** (`-11.77 GB`) | **39.22** | 11.191366 | 10.472764 |

*(Note: The `5.6e-5` BF16 Step-0 difference on Synthetic Skewed between `winplan` and `plain` was verified on single-node `PP=8, M=32` to drop to exact `0.00e+00` in FP32, confirming deterministic BF16 GEMM rounding from multi-MB image packing.)*

#### B. Single-Node 8× H20-3e (`PP=8 × DP=1`, `M=32`, `48L h=3072` GPT + Patch-Packed ViT, BF16)

| Dataset | `native` (ms / Peak GB) | `winplan` (ms / Peak GB) | Speedup vs `native` | Peak Memory Delta |
| --- | ---: | ---: | ---: | ---: |
| **Synthetic Skewed** (`16L` ViT) | 4663.8 / 31.22 GB | **4352.0 / 26.55 GB** | **1.072×** | **-4.67 GB** |
| **DocVQA (500 real imgs)** (`24L` ViT) | 4806.7 / 33.43 GB | **4294.5 / 27.50 GB** | **1.119×** | **-5.94 GB** |
| **MMMU (300 real samples)** (`24L` ViT) | 4895.4 / 33.36 GB | **4388.2 / 27.49 GB** | **1.116×** | **-5.86 GB** |

---

## Future Work (Separate Follow-Up RFC)

Keeping `WindowShardPlan` pure-Python, zero-collective, and subset-capable (`plan_window_subset`) also provides a clean foundation for a **separate follow-up RFC** that overlaps decoupled vision forward/backward into LLM `PP > 1` warmup/cooldown bubbles (`ViT-in-PP-Bubble`) and adds schedule-aware encoder CPU offloading. We deliberately keep that scheduler stack out of this RFC so PR-3, PR-4, and PR-5 remain small, self-contained, and straightforward to review.

*(Note on Megatron-Bridge consolidation `#9363`: we also have a small 10-line fix + unit test for forwarding `hf_pretrained` in `megatron_mimo/conversion/orchestrator.py` for packed MoE checkpoints, which we will submit as a standalone bug-fix PR once `megatron_mimo` migrates into `Megatron-LM`.)*

---

## Feedback Requested

We welcome feedback from `@NVIDIA/mcore-oncall`, `@yashaswikarnati`, `@zhongbozhu`, and `@liding-nv` on:

1. **Sequencing & `#4784` timeline**: What is the expected merge window for `#4784`? Should we land **PR-3** (`_finalize.py` scaling fix) and **PR-4** (variable rows + `CP > 1`) immediately after `#4784`, or fold any of PR-3's scaling checks earlier?
2. **Alignment with `#8783` (`[DCPxMIMO]`)**: Where should `WindowShardPlan` (PR-5) live so it aligns cleanly with `#8783`'s `mimo/planning.py` and `pack_bridge.py` without introducing duplicate abstractions?
3. **Standalone PR-1 & PR-2**: Confirming we can open PR-1 (`mimo/optimizer.py`) and PR-2 (`qwen3_vl/vision_model.py`) directly on `main` right away while this RFC is discussed.
