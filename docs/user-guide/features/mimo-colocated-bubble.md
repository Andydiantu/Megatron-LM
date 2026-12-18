{/*
   Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   NVIDIA CORPORATION and its licensors retain all intellectual property
   and proprietary rights in and to this software, related documentation
   and any modifications thereto. Any use, reproduction, disclosure or
   distribution of this software and related documentation without an express
   license agreement from NVIDIA CORPORATION is strictly prohibited.
*/}

# Colocated MIMO ViT-in-PP-Bubble Scheduling & Encoder Offload

*This is an experimental feature and may change.*

In colocated Multimodal (MIMO) training where vision encoders are data-parallel across all ranks
while the language model uses Pipeline Parallelism (`PP > 1`), the stock 3-phase colocated schedule
executes every vision encoder forward before LLM 1F1B (Phase 1) and every vision encoder backward
after LLM 1F1B (Phase 3). Two bottlenecks emerge on variable-resolution VLM workloads:

1. **Image-count and resolution skew across microbatches**: Per-microbatch ownership causes heavy
   high-resolution or multi-image microbatches to stall every other rank at Phase-1/Phase-3
   synchronization points.
2. **Exposed vision compute outside LLM pipeline bubbles**: Phase-1 and Phase-3 vision work sits
   directly on the critical path while LLM 1F1B leaves large warmup (`aw0` / `pre`) and cooldown
   (`owner_b` / `recv_backward`) bubbles idle on individual pipeline stages.

This feature stack introduces three composable components under
`megatron/core/models/mimo/`:

1. **WindowShardPlan (`winplan.py`)**: Balances variable-resolution images across all encoder DP
   ranks within each accumulation window at image granularity (LPT bin packing) with deterministic
   all-to-all variable-row routing (`ColocatedBridgeCommunicator`).
2. **ViT-in-PP-Bubble (`bubble_schedule/`)**: Online decoupled forward/backward planner
   (`DecoupledWinPlanPlanner`) + non-invasive 1F1B P2P communicator hook engine
   (`BubbleScheduleEngine`) that hides Phase-2 encoder forwards inside early-stage warmup bubbles
   (`pre`, `aw0`) and Phase-2 encoder backwards inside late-stage cooldown bubbles (`owner_b`,
   optional `cd_bwd` hooks) while preserving mathematically identical gradients.
3. **Bubble Encoder Offload (`encoder_offload.py`)**: Two-mechanism GPU memory saver
   (`BubbleEncoderOffload`) combining keyed async CPU activation offloading via a reusable
   `PinnedHostArena` (zero per-step `cudaHostAlloc` fragmentation) with mid-pipeline DDP
   parameter/gradient buffer shrink and regrow around LLM 1F1B peak memory.

## Architecture Overview

| Phase / Slot | Stock 3-Phase | WinPlan-Only (`NoBubble`) | ViT-in-PP-Bubble (`BubbleScheduleEngine`) |
| --- | --- | --- | --- |
| Phase 1 (before 1F1B) | Per-MB static ViT fwd | LPT image-sharded ViT fwd | Only initial warmup microbatches (`p1_mbs`) via WinPlan |
| LLM 1F1B Warmup (`pre` / `aw0`) | Idle PP bubble | Idle PP bubble | Remaining `p2_mbs` ViT fwd hidden in early-stage bubbles (`no_grad` for decoupled MBs) |
| LLM 1F1B Steady + Cooldown | Idle `recv_bwd` / post-1F1B bubble | Idle bubble | `owner_b` (late stages) + optional `cd_bwd` micro-chunks execute ViT bwd inside bubbles |
| Phase 3 (after 1F1B) | Per-MB static ViT bwd | LPT image-sharded ViT bwd | Trailing `p3_mbs` (typically 1 MB) + any remaining Phase-1 backward |
| Encoder Memory during LLM Peak | Full ViT weights + grads + all MB activations | Balanced shard activations | `BubbleEncoderOffload`: offloads saved activations to pinned host + shrinks encoder DDP buffers |

## Quick Start API

Pass a configured `BubbleScheduleEngine` (optionally with `BubbleEncoderOffload`) to
`colocated_forward_backward_with_pp`:

```python
from megatron.core.models.mimo.bubble_schedule import (
    BubbleEncoderOffload,
    BubbleEngineConfig,
    BubbleScheduleEngine,
    DecoupledPlannerConfig,
    EncoderOffloadConfig,
)
from megatron.core.models.mimo.colocated_schedule import colocated_forward_backward_with_pp

planner_cfg = DecoupledPlannerConfig(
    stages=pp_size,
    microbatches=num_microbatches,
    phase1_winplan=True,
    phase3_winplan=True,
    hybrid_coupled_p2=True,
    min_b_hook=pp_size - 1,
)

offloader = BubbleEncoderOffload(
    EncoderOffloadConfig(
        offload_activations=True,
        offload_phase2_activations=True,
        offload_params=True,
        prefetch_depth=2,
        restore_lead=2,
    )
)

bubble_engine = BubbleScheduleEngine(
    BubbleEngineConfig(planner_config=planner_cfg, record_timing=False),
    offloader=offloader,
)

losses = colocated_forward_backward_with_pp(
    mimo_model=mimo_model,
    data_iterator=data_iterator,
    num_microbatches=num_microbatches,
    encoder_grid=encoder_grid,
    llm_grid=llm_grid,
    encoder_name="images",
    inputs_pre_sliced=True,
    bubble_engine=bubble_engine,
    p2p_communicator=p2p_comm,
    pg_collection=language_pg,
    seq_length=seq_length,
    micro_batch_size=1,
)
```

### Important Runtime Requirements

- **Per-step DDP buffer reset**: When `overlap_grad_reduce=True`, call
  `mimo_model.zero_grad_buffer()` before `optimizer.zero_grad()` on every training step so
  DDP bucket reduction flags reset cleanly across iterations.
- **Planner capacity scaling**: Default `DecoupledPlannerConfig` bubble millisecond budgets
  (`DEFAULT_PRE_CAP_MS_P8`, `DEFAULT_AW0_CAP_MS_P8`, `DEFAULT_BWD_CAP_MS_P8`) are calibrated for
  large 27B–30B PP=8 LLM stages. For smaller models, scale `pre_cap_ms`, `aw0_cap_ms`, and
  `bwd_cap_ms` proportionally to per-stage LLM forward/backward time (see `--planner-cap-scale`
  in `examples/mimo/run_colocated_bubble_benchmark.py`).
- **Distributed checkpointing (`torch_dist`)**: `BubbleScheduleEngine` and
  `BubbleEncoderOffload` are completely transparent to checkpoint state — `end_step()` always
  restores encoder DDP parameter/gradient buffers before `optimizer.step()` and checkpoint save,
  enabling bit-compatible save/reload parity across schedules.

## Reproducible Benchmarks (8× NVIDIA H20-3e, PP=8, M=32)

Run the self-contained zero-download benchmark on 8 GPUs:

```bash
bash examples/mimo/scripts/run_colocated_bubble_mock.sh
```

Or run against a local image manifest (e.g., DocVQA or MMMU JSONL exported with `images` and
`sizes` fields):

```bash
torchrun --nproc_per_node=8 examples/mimo/run_colocated_bubble_benchmark.py \
    --pp 8 --num-microbatches 32 --steps 6 --warmup-steps 2 \
    --vit-layers 24 --llm-layers 48 --llm-hidden 3072 --llm-ffn-hidden 12288 --llm-heads 24 \
    --seq-length 2048 --planner-cap-scale 0.6 \
    --manifest /path/to/docvqa_500/manifest.jsonl \
    --modes native winplan bubble bubble_offload
```

### Measured Results (`48L h=3072` LLM + Patch-Packed ViT, BF16, DistOpt + Overlap, PP=8, M=32)

| Dataset | Mode | Steady Median (ms) | Speedup vs Native | Peak GPU Alloc (GB) | Step-0 Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| **Synthetic Skewed** (`16L` ViT, 0..16 imgs/MB) | `native` | 4663.76 | 1.000× | 31.219 | 10.997521 |
| | `winplan` | 4352.00 | 1.072× | 26.554 | 10.997538 |
| | `bubble` | **4280.85** | **1.089×** | 26.644 | 10.997529 |
| | `bubble_offload` | 4458.06 | 1.046× | **25.085** (`-6.13 GB`) | 10.997529 |
| **DocVQA (500 real imgs)** (`24L` ViT) | `native` | 4806.65 | 1.000× | 33.433 | 10.989130 |
| | `winplan` | 4294.51 | 1.119× | 27.497 | 10.989130 |
| | `bubble` | **4191.14** | **1.147×** | 34.291 | 10.989130 |
| | `bubble_offload` | 5043.69 | 0.953× | **25.527** (`-7.91 GB`) | 10.989130 |
| **MMMU (300 real samples)** (`24L` ViT) | `native` | 4895.42 | 1.000× | 33.355 | 10.989244 |
| | `winplan` | 4388.17 | 1.116× | 27.493 | 10.989250 |
| | `bubble` | **4056.79** | **1.207×** | 32.707 | 10.989244 |
| | `bubble_offload` | 5117.04 | 0.957× | **25.523** (`-7.83 GB`) | 10.989244 |

*Note:* On smaller 8-GPU benchmarks where LLM 1F1B lasts ~3.5 s, PCIe D2H/H2D activation traffic
for `bubble_offload` adds ~10–15% wall time in exchange for up to **7.91 GB (23.7%)** lower peak
GPU memory; on larger 16–32 GPU models (27B–30B+ LLM) where LLM stages span >10 s, activation
offload/prefetch hides behind LLM compute with near-zero wall-time overhead while saving >6 GB
headroom per rank.
### Multi-Node Measured Results (2×8 NVIDIA H20-3e, `PP=8 × DP=2`, `M=32`, `GBS=64`, `64L h=4096` ~13B LLM + `24L h=1152` 386M ViT)

All five modes share bit-identical LLM and ViT initialization seeds (`_SeededGPTModel` /
`_SeededViT`), identical per-microbatch image/text tensors, `calculate_per_token_loss=True`,
`DistributedOptimizer` with `overlap_grad_reduce=True`, and `clip_grad=1.0`. The non-colocated
`plain` baseline places ViT inline on PP stage 0 only (DDP over `llm_dp=2`). In this 2-node
`order="tp-cp-pp-dp"` layout, PP P2P and colocated bridge/bubble transfers stay intra-node
(NVLink) while LLM `dp=2` and Encoder `dp=16` (`dp=2` for `plain`) span both nodes over InfiniBand
RDMA.

| Dataset (8 steps, 2 warmup) | Mode | Steady Median (ms) | vs `plain` | vs `native` | Peak Alloc (GB) | Stage-0 Peak (GB) | Step-0 Loss | Step-7 Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Synthetic Skewed** (`0..16` imgs/MB) | `plain` | 9536.5 | 1.000× | 0.959× | 45.68 | 45.68 | 11.184079 | 10.470459 |
| | `native` | 9149.5 | 1.042× | 1.000× | 46.10 | 46.10 | 11.184079 | 10.470464 |
| | `winplan` | **8419.5** | **1.133×** | **1.087×** | 39.19 | 39.19 | 11.184135 | 10.470365 |
| | `bubble` | 8545.8 | 1.116× | 1.071× | 40.08 | 39.19 | 11.184089 | 10.470448 |
| | `bubble_offload` | 8795.6 | 1.084× | 1.040× | **37.06** (`-8.62 GB`) | **37.06** | 11.184089 | 10.470415 |
| **DocVQA (500 real imgs)** | `plain` | 8902.0 | 1.000× | 1.013× | 48.09 | 48.09 | 11.191512 | 10.472645 |
| | `native` | 9016.5 | 0.987× | 1.000× | 46.88 | 46.88 | 11.191512 | 10.472627 |
| | `winplan` | **8241.9** | **1.080×** | **1.094×** | 39.22 | 39.22 | 11.191512 | 10.472578 |
| | `bubble` | 8279.8 | 1.075× | 1.089× | 41.92 | 39.21 | 11.191512 | 10.472631 |
| | `bubble_offload` | 8895.8 | 1.001× | 1.014× | **37.07** (`-11.02 GB`) | **37.07** | 11.191512 | 10.472625 |
| **MMMU (300 real samples)** | `plain` | 9273.7 | 1.000× | 0.974× | 50.99 | 50.99 | 11.191355 | 10.472770 |
| | `native` | 9029.5 | 1.027× | 1.000× | 46.28 | 46.28 | 11.191355 | 10.472772 |
| | `winplan` | 8679.2 | 1.069× | 1.040× | 39.22 | 39.22 | 11.191366 | 10.472764 |
| | `bubble` | **8340.2** | **1.112×** | **1.083×** | 42.34 | 39.21 | 11.191356 | 10.472792 |
| | `bubble_offload` | 10152.5 | 0.913× | 0.889× | **37.07** (`-13.92 GB`) | **37.07** | 11.191356 | 10.472814 |
