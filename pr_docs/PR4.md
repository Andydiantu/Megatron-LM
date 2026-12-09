<!-- Suggested PR Title: [MIMO] Support variable-row colocated bridge routing, dest CP>1 backward, and per-microbatch encoding -->
<!-- Branch: pr4-colocated-variable-rows-and-cp | Base: pr3-mimo-finalize-grad-scaling | Commit: d439c9e -->

- [x] I, the PR author, have personally reviewed every line of this PR.

# What does this PR do?

Extends colocated MIMO (`PP > 1`) bridge communication and 3-phase scheduling to support variable visual token row counts per rank/microbatch, destination Context Parallelism (`CP > 1`) gradient routing in backward, and `inputs_pre_sliced=True` per-microbatch encoding.

## Issue tracking

Linked issue: <!-- Link RFC issue after creation -->

## Details

- **`megatron/core/models/mimo/comm/colocated_communicator.py`**: Variable-row `all_to_all` routing preserving exact sample order across fan-in/fan-out and `CP > 1` destination scatter.
- **`megatron/core/models/mimo/colocated_schedule.py`**: Per-microbatch Phase-1 encode / Phase-3 backward path when `inputs_pre_sliced=True`, plus safe handling of zero-row and frozen encoders.
- **`megatron/core/models/mimo/model/base.py`**: Supports pre-sliced variable-row visual embeddings.
- **Unit Tests**: `tests/unit_tests/models/mimo/test_mimo_colocated_rows.py` and updated `tests/unit_tests/models/mimo/test_mimo_colocated_communicator.py`.

## Verification

```bash
torchrun --nproc_per_node=8 -m pytest -v tests/unit_tests/models/mimo/test_mimo_colocated_rows.py tests/unit_tests/models/mimo/test_mimo_colocated_communicator.py
```
- Result: **12 passed** (`test_mimo_colocated_rows.py`) + **25 passed** (`test_mimo_colocated_communicator.py`) across all 8 GPUs.
- Lint: `black`, `isort`, `ruff`, `pylint` all pass (`rc=0`).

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
