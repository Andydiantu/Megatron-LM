# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Functional cold-process resume test for colocated MIMO ViT-in-PP-Bubble + Offload v2.

Verifies true cross-process resume equivalence on 8 GPUs (PP=4, DP=2, M=8):
  1. Process A runs 6 continuous steps (0..5) and dumps per-rank params & optimizer state.
  2. Process B1 runs steps 0..2, saves a ``torch_dist`` model + optimizer checkpoint, and exits.
  3. Process B2 cold-starts fresh (different init seed), loads the checkpoint, runs steps 3..5,
     and dumps per-rank params & optimizer state.

Asserts 6-step loss parity, full per-rank model parameter parity, and full per-rank optimizer
state tensor parity (``exp_avg``, ``exp_avg_sq``, main params) across all 8 ranks.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).parents[5]
_RUNNER = _REPO_ROOT / "examples/mimo/run_colocated_bubble_benchmark.py"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 8,
    reason="Requires 8 CUDA GPUs for PP=4 DP=2 colocated bubble cold-resume functional test",
)
def test_mimo_colocated_pp_bubble_resume_torch_dist() -> None:
    """Compare 6-step continuous run vs true cold-process torch_dist resume."""
    common_args = [
        "--pp",
        "4",
        "--dp",
        "2",
        "--num-microbatches",
        "8",
        "--steps",
        "6",
        "--warmup-steps",
        "1",
        "--vit-layers",
        "8",
        "--vit-hidden",
        "512",
        "--vit-ffn-hidden",
        "2048",
        "--vit-heads",
        "8",
        "--llm-layers",
        "8",
        "--llm-hidden",
        "512",
        "--llm-ffn-hidden",
        "2048",
        "--llm-heads",
        "8",
        "--seq-length",
        "512",
        "--planner-cap-scale",
        "0.25",
        "--fp32",
        "--modes",
        "bubble_offload",
    ]
    env = {
        **os.environ,
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    with tempfile.TemporaryDirectory(prefix="mimo_bubble_cold_resume_") as tmpdir:
        tmp = Path(tmpdir)
        cont_json = tmp / "cont.json"
        part1_json = tmp / "part1.json"
        part2_json = tmp / "part2.json"
        ckpt_dir = tmp / "ckpt"
        state_cont = tmp / "state_cont"
        state_resm = tmp / "state_resm"

        # Process A: 6 continuous steps (0..5)
        subprocess.run(
            [
                "torchrun",
                "--nproc_per_node=8",
                "--master_port=29651",
                str(_RUNNER),
                *common_args,
                "--start-step",
                "0",
                "--stop-step",
                "6",
                "--dump-state-dir",
                str(state_cont),
                "--output-json",
                str(cont_json),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            check=True,
        )

        # Process B1: steps 0..2 -> save torch_dist checkpoint -> process exits
        subprocess.run(
            [
                "torchrun",
                "--nproc_per_node=8",
                "--master_port=29652",
                str(_RUNNER),
                *common_args,
                "--start-step",
                "0",
                "--stop-step",
                "3",
                "--save-checkpoint-dir",
                str(ckpt_dir),
                "--output-json",
                str(part1_json),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            check=True,
        )

        # Process B2: cold-start fresh process -> load torch_dist checkpoint -> steps 3..5
        subprocess.run(
            [
                "torchrun",
                "--nproc_per_node=8",
                "--master_port=29653",
                str(_RUNNER),
                *common_args,
                "--start-step",
                "3",
                "--stop-step",
                "6",
                "--load-checkpoint-dir",
                str(ckpt_dir),
                "--dump-state-dir",
                str(state_resm),
                "--output-json",
                str(part2_json),
            ],
            cwd=str(_REPO_ROOT),
            env=env,
            check=True,
        )

        cont_losses = json.loads(cont_json.read_text(encoding="utf-8"))["results"][
            "bubble_offload"
        ]["step_losses"]
        p1_losses = json.loads(part1_json.read_text(encoding="utf-8"))["results"]["bubble_offload"][
            "step_losses"
        ]
        p2_losses = json.loads(part2_json.read_text(encoding="utf-8"))["results"]["bubble_offload"][
            "step_losses"
        ]
        resm_losses = p1_losses + p2_losses

        assert len(cont_losses) == 6
        assert len(resm_losses) == 6
        max_loss_diff = max(abs(a - b) for a, b in zip(cont_losses, resm_losses))
        assert max_loss_diff < 1e-4, (
            f"Continuous vs cold-process resume loss diverged: max_diff={max_loss_diff:.6f} "
            f"(cont={cont_losses}, resm={resm_losses})"
        )

        # Verify ALL per-rank model parameters and optimizer states match across all 8 ranks
        for r in range(8):
            c_state = torch.load(
                state_cont / "bubble_offload" / f"rank{r}.pt", map_location="cpu", weights_only=True
            )
            r_state = torch.load(
                state_resm / "bubble_offload" / f"rank{r}.pt", map_location="cpu", weights_only=True
            )
            assert set(c_state["params"].keys()) == set(r_state["params"].keys())
            assert len(c_state["params"]) > 0
            for pname, p_ref in c_state["params"].items():
                torch.testing.assert_close(
                    r_state["params"][pname],
                    p_ref,
                    atol=1e-4,
                    rtol=1e-4,
                    msg=f"Rank {r} param {pname} diverged after cold-process resume",
                )

            assert set(c_state["optim"].keys()) == set(r_state["optim"].keys())
            assert len(c_state["optim"]) > 0
            for oname, o_ref in c_state["optim"].items():
                if o_ref.is_floating_point():
                    torch.testing.assert_close(
                        r_state["optim"][oname],
                        o_ref,
                        atol=1e-4,
                        rtol=1e-4,
                        msg=f"Rank {r} optim state {oname} diverged after cold-process resume",
                    )
                else:
                    assert torch.equal(
                        r_state["optim"][oname], o_ref
                    ), f"Rank {r} optim int state {oname} mismatch"
