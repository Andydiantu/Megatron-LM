<!-- Suggested PR Title: [MIMO] Add colocated ViT-in-PP-Bubble benchmark, functional resume test, and user guide -->
<!-- Branch: pr8-mimo-bubble-example-and-bench | Base: pr7-mimo-encoder-offload | Commit: 0edd92551 -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Adds a zero-download + manifest-capable 5-mode colocated MIMO benchmark (`plain` / `native` / `winplan` / `bubble` / `bubble_offload`), a true 3-process cold `torch_dist` checkpoint resume functional test, and a MyST user guide for ViT-in-PP-Bubble scheduling and encoder offload.

## Issue tracking

Linked issue: <!-- Link RFC-2 issue after creation -->

## Motivation / Root Cause

To make the throughput, memory, and mathematical-equivalence claims of RFC-1 and RFC-2 independently reproducible on any standard Megatron-LM GPU setup without external checkpoints or private datasets—and to guard `torch_dist` save/load compatibility with `BubbleEncoderOffload` in CI—we provide a self-contained benchmark harness, a multi-process cold-resume functional test, and end-user documentation.

## Summary of Changes

- **`examples/mimo/data/variable_vlm_mock.py`**: Deterministic skewed variable-resolution VLM batch generator (`0..16` images/MB, mixed `grid_thw`, text-only MBs) + optional JSONL image manifest loader (`load_manifest_samples`, `build_manifest_step_batches`).
- **`examples/mimo/run_colocated_bubble_benchmark.py`** & **`examples/mimo/scripts/run_colocated_bubble_mock.sh`**: End-to-end 5-mode benchmark runner over standard `GPTModel` + patch-packed ViT with bit-identical initialization (`_SeededGPTModel` / `_SeededViT`), JSON output, and optional `--checkpoint-dir` save/reload verification.
- **`tests/functional_tests/test_cases/mimo/mimo_colocated_pp_bubble_resume_torch_dist/`**: True 3-process 8-GPU (`PP=4 × DP=2, M=8, FP32, bubble_offload`) continuous (`0..5`) vs save-and-exit (`0..2`) → cold-start load (`3..5`) functional test verifying 6-step loss, all 8-rank model parameters, and all 8-rank real optimizer state tensors (`exp_avg`, `exp_avg_sq`, master weights).
- **`docs/user-guide/features/mimo-colocated-bubble.md`** (linked in `docs/user-guide/features/index.md`): Architecture overview, Quick Start API, runtime notes, and reproducible H20-3e benchmarks.

## Verification & Minimal Reproducer

### 1. 3-Process Cold `torch_dist` Resume Functional Test (8× H20-3e)
```bash
pytest -v tests/functional_tests/test_cases/mimo/mimo_colocated_pp_bubble_resume_torch_dist/test_mimo_colocated_pp_bubble_resume.py
```
- Result: **1 passed in 245.0s** (`PR8_COLD_FINAL_RC=0`), verifying 6-step loss (`< 1e-4`), all 8-rank model weights (`atol=1e-4`), and all 8-rank real optimizer state tensors.

### 2. 5-Mode FP32 Split-Grad & All-Stage Parity (8× H20-3e, `PP=4 × DP=2, M=8, 3 steps, allow_tf32=False`)
- `plain`, `native`, `winplan`, `bubble`, `bubble_offload` agree on Step-0 ViT pre-clip grad norm (`0.309134`, `0.00e+00` diff; elementwise `<= 4.80e-07`), Step-0 LLM pre-clip grad across S0–S3 (`<= 4.57e-06`), and post-3-step params (`<= 4.00e-04`).

### 3. Reproducible Multi-Node 2×8 H20-3e Benchmarks (`PP=8 × DP=2, M=32, GBS=64, ~13B GPT + 386M ViT, BF16`)
| Dataset | `plain` | `native` | `winplan` | `bubble` | `bubble_offload` (Peak Mem) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic Skewed | 9536.5 ms (45.68 GB) | 9149.5 ms (46.10 GB) | **8419.5 ms (1.133×)** | 8545.8 ms (1.116×) | 8795.6 ms (**37.06 GB**, -8.62 GB) |
| DocVQA 500 | 8902.0 ms (48.09 GB) | 9016.5 ms (46.88 GB) | **8241.9 ms (1.080×)** | 8279.8 ms (1.075×) | 8895.8 ms (**37.07 GB**, -11.02 GB) |
| MMMU 300 | 9273.7 ms (50.99 GB) | 9029.5 ms (46.28 GB) | 8679.2 ms (1.069×) | **8340.2 ms (1.112×)** | 10152.5 ms (**37.07 GB**, -13.92 GB) |

- Single-node 8× H20-3e (`PP=8 × DP=1, M=32, 48L h=3072 GPT + ViT, --planner-cap-scale 0.6`): `bubble` reaches **1.089×** (Synthetic), **1.147×** (DocVQA 500), **1.207×** (MMMU 300) vs `native`; `bubble_offload` cuts peak memory by **-6.13 to -7.91 GB**.
- Guardrails & Lint: `check_kernel_determinism_coverage.py` pass, `check_process_group_usage.py` 0 MIMO violations, `black`/`isort`/`ruff`/`pylint` pass (`rc=0`).

## Code provenance

Original implementation authored for `NVIDIA/Megatron-LM` (no external code copied).

## Contribution process

### Pre-checks

- [x] I have added relevant unit tests
- [x] I have added relevant functional tests
- [x] Kernel determinism check (`tools/check_kernel_determinism_coverage.py`) verified (no custom GPU kernels modified)
- [x] Copyright header check (`tools/check_copyright.py`) verified
- [x] Process group usage check (`tools/check_process_group_usage.py`) verified (0 new global `parallel_state` reads)
- [x] I have added proper typing to my code
- [x] I have added relevant documentation
- [x] I have run `black`, `isort`, `ruff`, and `pylint` matching `tools/autoformat.sh`
