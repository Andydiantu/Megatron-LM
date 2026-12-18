# [RFC][MIMO] Colocated ViT-in-PP-Bubble Scheduling and Schedule-Aware Encoder Offload for `PP > 1` Training

> **Target repository**: `NVIDIA/Megatron-LM` (`megatron/core/models/mimo/` & `examples/mimo/`)
> **Prerequisite**: Builds on `#4784` + **RFC-1 (`#<RFC-1-ISSUE-ID>`)** (`PR-3`: hetero-DP grad scaling, `PR-4`: variable-row bridge + `CP > 1`, `PR-5`: `WindowShardPlan`)
> **Related upstream work**: `#4784` (`@yashaswikarnati`), `#5839` (`@yashaswikarnati`), `#8783` (`@zhongbozhu`)

---

## Summary

Even after eliminating per-microbatch image skew via `WindowShardPlan` (RFC-1 / PR-5), colocated `PP > 1` MIMO training still runs in a rigid **3-phase barrier schedule**:

1. **Exposed vision compute outside PP bubbles**: All Phase-1 vision forwards finish before LLM 1F1B begins, and all Phase-3 vision backwards wait until LLM 1F1B ends—leaving large warmup (`pre` / `aw0`) and cooldown (`owner_b` / `recv_backward`) pipeline bubbles idle on LLM stages.
2. **Peak GPU memory pressure during LLM 1F1B**: Keeping encoder weights, DDP gradient buffers, and all saved encoder activations resident on GPU across the entire 1F1B window constrains batch size and sequence length.

We propose **ViT-in-PP-Bubble + Schedule-Aware Encoder Offload** as a modular, opt-in 4-PR stack on top of RFC-1. By decoupling vision forward and backward owners (`fwd_owner != bwd_owner`)—which incurs **zero extra FLOPs** whenever vision activation recomputation (`2F + 1B`) is used—we overlap vision compute into LLM `PP > 1` bubbles without modifying `megatron/core/pipeline_parallel/schedules.py`, while preserving exact mathematical equivalence and transparent `torch_dist` checkpointing.

---

## Proposed PR Stack (4 Modular PRs on top of RFC-1 / PR-5)

| PR | Branch | Scope & Key Files | Main Code | Tests |
| --- | --- | --- | --- | --- |
| **PR-6a** | [`pr6a-mimo-bubble-ir-transport`](https://github.com/Andydiantu/Megatron-LM/compare/pr5-mimo-colocated-winplan...pr6a-mimo-bubble-ir-transport) | Pure-CPU `StepSchedule` IR, static causality/deadlock verifier (`validate_step_schedule`), `DecoupledWinPlanPlanner` (LPT + 0/1 knapsack), and async `BubbleTransport` under `megatron/core/models/mimo/bubble_schedule/{ir,planner,transport}.py` (zero model/schedule intrusion) | 4 new files (`+2079`) | 1 file (`+202`) |
| **PR-6b** | [`pr6b-mimo-bubble-engine`](https://github.com/Andydiantu/Megatron-LM/compare/pr6a-mimo-bubble-ir-transport...pr6b-mimo-bubble-engine) | `BubbleScheduleEngine` (non-invasive 1F1B `P2PCommunicator` hooks, unconditionally restored in `try/finally`) integrated as an optional `bubble_engine` parameter in `colocated_forward_backward_with_pp` | 3 files (`+1899/-4`) | 1 file (`+1214`) |
| **PR-7** | [`pr7-mimo-encoder-offload`](https://github.com/Andydiantu/Megatron-LM/compare/pr6b-mimo-bubble-engine...pr7-mimo-encoder-offload) | `BubbleEncoderOffload` (`PinnedHostArena` keyed async activation offload/prefetch + mid-pipeline encoder DDP `param_data`/`grad_data` shrink/regrow) in `megatron/core/models/mimo/encoder_offload.py` + coarse `offload_encoder` for 3-phase | 4 files (`+759/-115`) | 1 file (`+735`) |
| **PR-8** | [`pr8-mimo-bubble-example-and-bench`](https://github.com/Andydiantu/Megatron-LM/compare/pr7-mimo-encoder-offload...pr8-mimo-bubble-example-and-bench) | Zero-download skewed VLM + real manifest 5-mode benchmark (`plain`/`native`/`winplan`/`bubble`/`bubble_offload`), 8-GPU 3-process cold `torch_dist` resume functional test, and MyST user guide (0 core library edits) | 3 examples (`+1551`) + 2 docs (`+191`) | 3 files (`+276`) |

---

## Architecture Overview

### 1. Decoupled ViT-in-PP-Bubble Compiler & Transport (PR-6a)
- **Zero-extra-FLOPs owner decoupling**: When vision encoders use activation checkpointing (`2F + 1B`), running `torch.no_grad()` forward on an early-stage `fwd_owner` inside LLM warmup bubbles (`pre` / `aw0`) and running local `F + B` on a late-stage `bwd_owner` inside LLM cooldown bubbles (`owner_b`, plus optional micro-chunk cooldown hooks `cd_bwd` inside free `recv_backward` gaps) performs the **exact same `2F + 1B` FLOPs** while removing vision activations from the `fwd_owner` rank immediately.
- **Static CPU verification before execution**: `validate_step_schedule()` verifies causality (`ENC_FWD` strictly before Stage-0 `LLM_FWD`; Stage-0 `LLM_BWD` strictly before `ENC_BWD`), exact-once forward/backward coverage across all microbatches, and 1-to-1 P2P send/recv matching on CPU before launching any collective.
- **Safe fallback**: Gracefully degrades for `M < PP`, all-text microbatches, `forward_only=True`, and frozen encoders.

### 2. Non-Invasive 1F1B Engine Integration (PR-6b)
- `BubbleScheduleEngine` wraps `P2PCommunicator` callbacks temporarily during `colocated_forward_backward_with_pp` and restores them unconditionally in a `finally` block—requiring **zero edits to `megatron/core/pipeline_parallel/schedules.py`**.
- Opt-in via `bubble_engine=BubbleScheduleEngine(...)`; default behavior (`bubble_engine=None`) is 100% unchanged.

### 3. Schedule-Aware Encoder Offload (PR-7)
- **Keyed async activation offload**: Uses `torch.autograd.graph.saved_tensors_hooks` keyed by `(mb, chunk)` backed by a reusable `PinnedHostArena` to asynchronously offload saved encoder activations to pinned host memory and prefetch ahead of backward (`prefetch_depth`, `restore_lead`).
- **Mid-pipeline DDP buffer shrink/regrow**: Encoder DDP `param_data` / `grad_data` buffers are shrunk via `storage.resize_(0)` after warmup and guaranteed to be regrown in `end_step()` (`try/finally`) before `optimizer.step()` and checkpoint save—keeping `torch_dist` checkpoints completely unchanged and bit-compatible across schedules.

---

## Verification & Benchmark Highlights (NVIDIA H20-3e, CUDA)

All PR-6a..PR-8 code is pure `megatron/core` (zero `parallel_state` calls, zero custom GPU kernels, `tools/check_copyright.py` 21/21 pass, `tools/check_kernel_determinism_coverage.py` passes, CI `black`/`isort`/`ruff` pass). *Coverage boundary*: verified end-to-end on Megatron DDP + Distributed Optimizer across 8× and 16× NVIDIA H20-3e; Megatron-FSDP ZeRO-3 and live TE CUDA-graph capture are not tested end-to-end.

### 1. Correctness, Cold Resume & Long-Run Stability (8× H20-3e)

- **Multi-topology parity (PR-6b)**: Exact Step-0 gradient parity (`atol=1e-6` FP32, `2e-3` BF16) and 5-step parameter parity vs Native 3-Phase across `(TP, CP, PP, DP)` = `(1,1,8,1)`, `(1,1,4,2)`, `(2,1,2,2)`, `(1,2,2,2)` (FP32 & BF16, `DistributedOptimizer` ON/OFF, `overlap_grad_reduce` ON/OFF, cooldown hooks ON/OFF), plus edge cases (all-text, frozen encoder, `forward_only`, `M < PP`, exception hook restoration).
- **5-mode FP32 split-grad & all-stage parity (`PP=4 × DP=2, M=8, 3 steps`, `allow_tf32=False`)**:
  - `plain`, `native`, `winplan`, `bubble`, and `bubble_offload` agree on Step-0 ViT grad norm (`0.309134`, `0.00e+00` diff; elementwise `<= 4.80e-07`), Step-0 LLM grad norm across all 4 PP stages (`<= 4.0e-06`; elementwise `<= 4.57e-06`), and post-3-step parameters (`<= 4.00e-04`).
- **Offload v2 matrix & 50-step stability (PR-7)**: 4-way `overlap_grad_reduce × use_distributed_optimizer` parity + measured peak CUDA memory drop; 50-step run confirms flat `PinnedHostArena` allocation (`arena[49] == arena[9]`) and `< 2 MiB` CUDA memory drift.
- **True 3-process cold `torch_dist` resume (PR-8)**: Independent OS processes—Continuous (steps `0..5`) vs Save-and-Exit (`0..2`) → Cold-Start Load (`3..5`) under `bubble_offload` (`8× H20, PP=4 × DP=2, FP32`)—pass (`1 passed, 245s`) verifying 6-step Loss (`< 1e-4`), ALL 8-rank model parameters (`atol=1e-4`), and ALL 8-rank real optimizer state tensors (`exp_avg`, `exp_avg_sq`, master weights).
- **Cumulative 8-GPU regression**: `90 passed, 0 failed, 0 skipped` across all 8 ranks.

### 2. Pure `Megatron-LM` Reproducible Benchmarks (PR-8)

#### A. Multi-Node 2×8 H20-3e (`PP=8 × DP=2`, `M=32`, `GBS=64`, `64L h=4096` ~13B GPT + `24L h=1152` 386M ViT, `seq=2048`, BF16, 8 steps / 2 warmup)

| Dataset | Mode | Steady Median (ms) | vs `plain` | vs `native` | Peak Alloc (GB) | Stage-0 Peak (GB) | Step-0 Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Synthetic Skewed** (`0..16` imgs/MB) | `plain` | 9536.5 | 1.000× | 0.959× | 45.68 | 45.68 | 11.184079 |
| | `native` | 9149.5 | 1.042× | 1.000× | 46.10 | 46.10 | 11.184079 |
| | `winplan` | **8419.5** | **1.133×** | **1.087×** | 39.19 | 39.19 | 11.184135 |
| | `bubble` | 8545.8 | 1.116× | 1.071× | 40.08 | 39.19 | 11.184089 |
| | `bubble_offload` | 8795.6 | 1.084× | 1.040× | **37.06** (`-8.62 GB`) | **37.06** | 11.184089 |
| **DocVQA (500 real imgs)** | `plain` | 8902.0 | 1.000× | 1.013× | 48.09 | 48.09 | 11.191512 |
| | `native` | 9016.5 | 0.987× | 1.000× | 46.88 | 46.88 | 11.191512 |
| | `winplan` | **8241.9** | **1.080×** | **1.094×** | 39.22 | 39.22 | 11.191512 |
| | `bubble` | 8279.8 | 1.075× | 1.089× | 41.92 | 39.21 | 11.191512 |
| | `bubble_offload` | 8895.8 | 1.001× | 1.014× | **37.07** (`-11.02 GB`) | **37.07** | 11.191512 |
| **MMMU (300 real samples)** | `plain` | 9273.7 | 1.000× | 0.974× | 50.99 | 50.99 | 11.191355 |
| | `native` | 9029.5 | 1.027× | 1.000× | 46.28 | 46.28 | 11.191355 |
| | `winplan` | 8679.2 | 1.069× | 1.040× | 39.22 | 39.22 | 11.191366 |
| | `bubble` | **8340.2** | **1.112×** | **1.083×** | 42.34 | 39.21 | 11.191356 |
| | `bubble_offload` | 10152.5 | 0.913× | 0.889× | **37.07** (`-13.92 GB`) | **37.07** | 11.191356 |

#### B. Single-Node 8× H20-3e (`PP=8 × DP=1`, `M=32`, `48L h=3072` GPT + Patch-Packed ViT, BF16, `--planner-cap-scale 0.6`)

| Dataset | Mode | Steady Median (ms) | vs `native` | Peak Alloc (GB) | Step-0 Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| **Synthetic Skewed** (`16L` ViT) | `native` / `winplan` / `bubble` / `bubble_offload` | 4663.8 / 4352.0 / **4280.9** / 4458.1 | 1.000× / 1.072× / **1.089×** / 1.046× | 31.22 / 26.55 / 26.64 / **25.09** (`-6.13 GB`) | 10.997521–10.997538 |
| **DocVQA (500 real imgs)** (`24L` ViT) | `native` / `winplan` / `bubble` / `bubble_offload` | 4806.7 / 4294.5 / **4191.1** / 5043.7 | 1.000× / 1.119× / **1.147×** / 0.953× | 33.43 / 27.50 / 34.29 / **25.53** (`-7.91 GB`) | 10.989130 (exact) |
| **MMMU (300 real samples)** (`24L` ViT) | `native` / `winplan` / `bubble` / `bubble_offload` | 4895.4 / 4388.2 / **4056.8** / 5117.0 | 1.000× / 1.116× / **1.207×** / 0.957× | 33.36 / 27.49 / 32.71 / **25.52** (`-7.83 GB`) | 10.989244–10.989250 |

> **Scaling behavior note**: On shorter-step models (`seq=2048`, 4–9 s/step), `bubble_offload` trades PCIe D2H/H2D activation traffic on heavy multi-image batches (e.g., MMMU) for up to **13.92 GB** lower peak GPU memory, and `--planner-cap-scale` should be calibrated proportionally to per-stage LLM duration (as shown in the 8-GPU `0.6` calibration vs the uncalibrated `1.0` run on 13B 2K). On larger long-context models (27B–30B+, `seq=8192`, >100 s/step), both bubble fill and activation offload hide completely behind LLM 1F1B.

### 3. Large-Scale 16-GPU `PP=8` Profile (27B Hybrid VLM + 0.5B ViT, `seq=8192`, `GBS=128`, `M=32`)

*(Measured with the same scheduling and offload algorithms on an internal 27B multimodal workload; attach sanitized `gantt_pp8_bubble_overview.png` here when posting.)*

- **Bubble utilization**: **54.4%–54.5%** of total ViT GPU-seconds execute inside LLM `PP=8` warmup/cooldown bubbles with near-zero LLM 1F1B spillover.
- **Step-5 Gantt breakdown**: Warmup head shrinks from `4.14 s` (WinPlan NoBubble) to **`2.48 s`** (`-40.1%`); cooldown tail shrinks from `8.78 s` to **`5.86 s`** (`-33.3%`); full step improves **+7.27%** vs `plain` and **+20.19%** vs `native` 3-phase.
- **Schedule-aware Offload v2**: Reduces global peak allocated memory by **`-3.24 GB`** (`-3.1` to `-4.3 GB` across stages S1–S6) at only **`+0.26%`** wall-time delta (`108.51 s` → `108.80 s`).

---

## Feedback Requested

We welcome feedback from `@NVIDIA/mcore-oncall`, `@NVIDIA/multi-modal`, `@NVIDIA/pipeline-parallelism`, `@yashaswikarnati`, and `@zhongbozhu` on:

1. **Public API & module layout**: Confirming `megatron.core.models.mimo.bubble_schedule` (`ir`, `planner`, `transport`, `engine`) and `megatron.core.models.mimo.encoder_offload`, and how `bubble_engine` should compose with future `#8783` (`DCPxMIMO`) schedules.
2. **1F1B hook strategy (Option A vs Option B)**: In PR-6b (`bubble_schedule/engine.py`), we currently use **Option A**—scoped runtime hooks on `P2PCommunicator` / `schedules.backward_step` unconditionally restored in `try/finally`, keeping `pipeline_parallel/schedules.py` and `p2p_communication.py` untouched. Would maintainers prefer **Option A** (zero core-scheduler diff, isolated in `mimo/`) or **Option B** (exposing first-class pre/post P2P callback hooks directly on `P2PCommunicator` / `schedules.py` so `engine.py` needs zero monkey-patching)? We are happy to refactor to Option B upfront before opening PR-6b if preferred.
3. **EncoderOffload DDP-buffer scope & FSDP boundary (PR-7)**: `BubbleEncoderOffload` shrinks/regrows Megatron DDP contiguous `buffers`/`expert_parallel_buffers` via `untyped_storage().resize_(0)` and explicitly raises `ValueError` on non-DDP / Megatron-FSDP wrappers. Should v1 keep this explicit Megatron-DDP-only boundary, or would maintainers prefer a formal offload hook on the DDP/FSDP buffer layer?
4. **CI functional tests (PR-8)**: Confirming desired GPU topologies / model sizes for `tests/functional_tests/test_cases/mimo/mimo_colocated_pp_bubble_resume_torch_dist/`.
