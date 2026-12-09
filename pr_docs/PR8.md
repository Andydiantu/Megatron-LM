<!-- Suggested PR Title: [MIMO] Add colocated ViT-in-PP-Bubble benchmark, functional resume test, and user guide -->
<!-- Branch: pr8-mimo-bubble-example-and-bench | Base: pr7-mimo-encoder-offload | Commit: 987cff9 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds a reproducible zero-download + manifest-capable 4-mode benchmark suite (`native` / `winplan` / `bubble` / `bubble_offload`), an 8-GPU `torch_dist` resume functional test case, and user-guide documentation for colocated MIMO ViT-in-PP-Bubble scheduling and encoder offload.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **`examples/mimo/data/variable_vlm_mock.py`**: Deterministic skewed variable-resolution VLM mock batch generator (0..16 images/MB, mixed `grid_thw`, text-only MBs) plus optional JSONL manifest image loader (`load_manifest_samples`, `build_manifest_step_batches`).
- **`examples/mimo/run_colocated_bubble_benchmark.py`** & **`examples/mimo/scripts/run_colocated_bubble_mock.sh`**: End-to-end 4-mode benchmark runner over standard `GPTModel` + `BenchmarkPatchPackedViT` with JSON output and optional `--checkpoint-dir` save/reload verification.
- **`tests/functional_tests/test_cases/mimo/mimo_colocated_pp_bubble_resume_torch_dist/`**: 8-GPU (`PP=4, DP=2, M=8`) continuous vs `torch_dist` save/reload functional test (`model_config.yaml`, `golden_values_h20.json`, `test_mimo_colocated_pp_bubble_resume.py`).
- **`docs/user-guide/features/mimo-colocated-bubble.md`** (linked in `docs/user-guide/features/index.md`): Architecture overview, Quick Start API, runtime notes, and reproducible H20-3e benchmarks.

## Verification

### Functional Resume Test (8× H20-3e)
```bash
pytest -v tests/functional_tests/test_cases/mimo/mimo_colocated_pp_bubble_resume_torch_dist/test_mimo_colocated_pp_bubble_resume.py
```
- Result: **1 passed** in 159.86s (`max_abs_diff = 9.4e-5` between continuous 6-step and step-2 `torch_dist` resume).

### Reproducible 8× H20-3e Benchmarks (PP=8, M=32, 48L h=3072 LLM + ViT, BF16, DistOpt + Overlap)
| Dataset | `native` | `winplan` | `bubble` | `bubble_offload` (Peak Mem) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic Skewed (16L ViT) | 4663.76 ms (31.22 GB) | 4352.00 ms (**1.072×**) | **4280.85 ms (1.089×)** | 4458.06 ms (**25.09 GB**, -6.13 GB) |
| DocVQA 500 (24L ViT) | 4806.65 ms (33.43 GB) | 4294.51 ms (**1.119×**) | **4191.14 ms (1.147×)** | 5043.69 ms (**25.53 GB**, -7.91 GB) |
| MMMU 300 (24L ViT) | 4895.42 ms (33.36 GB) | 4388.17 ms (**1.116×**) | **4056.79 ms (1.207×)** | 5117.04 ms (**25.52 GB**, -7.83 GB) |

- Cumulative post-lint 8-GPU unit regression (`PR-3..PR-7`): **90 passed, 0 failed, 0 skipped**.
- Guardrails: `tools/check_kernel_determinism_coverage.py --base-ref main` pass, `tests/unit_tests/test_check_process_group_usage.py` (29 passed), `tools/check_process_group_usage.py` (0 MIMO violations).
- Lint: `black`, `isort`, `ruff`, `pylint` all pass (`rc=0`).

## Code provenance

Original implementation authored for `NVIDIA/Megatron-LM` (no external code copied).

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [x] I have added relevant functional tests
- [x] Kernel determinism check (`tools/check_kernel_determinism_coverage.py`) verified (no custom GPU kernels modified)
- [x] Process group usage check (`tools/check_process_group_usage.py`) verified (0 new global `parallel_state` reads)
- [x] I have added proper typing to my code
- [x] I have added relevant documentation
- [x] I have run `black`, `isort`, `ruff`, and `pylint` matching `tools/autoformat.sh`
### Extended Verification (2026-12-06, SHA `a07b1e6`)

1. **True Cross-Process Cold `torch_dist` Resume (8× H20-3e, `PP=4 × DP=2, M=8, FP32, bubble_offload`)**:
   - 3 independent OS `torchrun --nproc_per_node=8` processes: Continuous (steps `0..5`) vs Save-and-Exit (steps `0..2`) → Cold-Start Load (steps `3..5`).
   - Result: **PASS (`1 passed in 236.67s`, `PR8_RESUME_RC=0`)** — 6-step Loss parity (`< 1e-4`), ALL 8-rank model parameters (`atol=1e-4`), and ALL 8-rank real optimizer state tensors (`exp_avg`, `exp_avg_sq`, master weights, non-empty asserted) match.
2. **Fair Non-Colocated `plain` Baseline + 5-Mode FP32 Parity (8× H20-3e, `PP=4 × DP=2, M=8, 3 steps`)**:
   - `plain` (ViT inline on PP stage 0 only, DDP over `llm_dp`), `native`, `winplan`, `bubble`, `bubble_offload` share bit-identical init (`_SeededGPTModel` / `_SeededViT`), inputs, `calculate_per_token_loss=True`, `DistributedOptimizer`, and `clip_grad=1.0`.
   - Step-0 Loss `10.417575` (`0.00e+00` diff), Step-0 global `grad_norm 1.351884` (`0.00e+00` diff), 3-step max loss diff `<= 6.00e-06`, all 54/54 Stage-0 params + 19/19 Stage-3 params `max_diff <= 2.35e-04`.
3. **2×8 NVIDIA H20-3e Multi-Node 5-Mode A/B (`PP=8 × DP=2, M=32, GBS=64, 64L h=4096 ~13B GPT + 24L h=1152 386M ViT, BF16, 8 steps / 2 warmup`)**:
   - Topology: `r0..r7` on `mccx201` (`dp=0`), `r8..r15` on `mccx202` (`dp=1`); `pp_groups_cross_node=False` (NVLink), `llm_dp_groups_cross_node=True`, `enc_dp_groups_cross_node=True` (InfiniBand RDMA).
   - **Synthetic Skewed**: `plain 9536.5 ms (45.68 GB)` | `native 9149.5 ms (46.10 GB)` | `winplan 8419.5 ms (1.133× vs plain, 39.19 GB)` | `bubble 8545.8 ms (1.116× vs plain, 40.08 GB / s0 39.19 GB)` | `bubble_offload 8795.6 ms (1.084× vs plain, 37.06 GB, -8.62 GB)`. Step-0 Loss `11.184079–11.184135`.
   - **DocVQA 500**: `plain 8902.0 ms (48.09 GB)` | `native 9016.5 ms (0.987×, 46.88 GB)` | `winplan 8241.9 ms (1.080× vs plain / 1.094× vs native, 39.22 GB)` | `bubble 8279.8 ms (1.075× vs plain / 1.089× vs native, 41.92 GB / s0 39.21 GB)` | `bubble_offload 8895.8 ms (1.001× vs plain, 37.07 GB, -11.02 GB)`. Step-0 Loss `11.191512` (exact `0.00e+00` across all 5 modes).
   - **MMMU 300**: `plain 9273.7 ms (50.99 GB)` | `native 9029.5 ms (46.28 GB)` | `winplan 8679.2 ms (1.069× vs plain, 39.22 GB)` | `bubble 8340.2 ms (1.112× vs plain / 1.083× vs native, 42.34 GB / s0 39.21 GB)` | `bubble_offload 10152.5 ms (0.913× vs plain, 37.07 GB, -13.92 GB)`. Step-0 Loss `11.191355–11.191366`.
