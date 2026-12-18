# Colocated MIMO Upstream PR & RFC Package

This branch stores the RFC proposals, per-PR descriptions, and sanitized benchmark figure for the `NVIDIA/Megatron-LM` colocated MIMO contribution stack.

## Documents

- **RFC-1 (WinPlan & Foundation — PR-3..PR-5)**: [`RFC1_WINPLAN.md`](./RFC1_WINPLAN.md)
- **RFC-2 (ViT-in-PP-Bubble & Encoder Offload — PR-6a..PR-8)**: [`RFC2_VIT_BUBBLE.md`](./RFC2_VIT_BUBBLE.md)
- **Sanitized PP=8 Gantt Figure**: [`gantt_pp8_bubble_overview.png`](./gantt_pp8_bubble_overview.png)

## PR Stack & Single-PR Compare Links

| PR | Group | Branch | Base | PR Doc | Compare Diff |
| --- | --- | --- | --- | --- | --- |
| **PR-1** | Standalone (`main`) | `pr1-mimo-optimizer-decoupled-grad` (`dd9e2615f`, [#10350](https://github.com/NVIDIA/Megatron-LM/pull/10350) approved) | `main` | [`PR1.md`](./PR1.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/main...pr1-mimo-optimizer-decoupled-grad) |
| **PR-2** | Standalone (`main`) | `pr2-qwen3vl-empty-vision-grid` (`46287b3c3`, [#10351](https://github.com/NVIDIA/Megatron-LM/pull/10351) **merged**) | `main` | [`PR2.md`](./PR2.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/main...pr2-qwen3vl-empty-vision-grid) |
| **PR-3** | RFC-1 | `pr3-mimo-finalize-grad-scaling` (`208b9025a`) | `base-pr4784` | [`PR3.md`](./PR3.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/base-pr4784...pr3-mimo-finalize-grad-scaling) |
| **PR-4** | RFC-1 | `pr4-colocated-variable-rows-and-cp` (`b557d574b`) | `pr3` | [`PR4.md`](./PR4.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/pr3-mimo-finalize-grad-scaling...pr4-colocated-variable-rows-and-cp) |
| **PR-5** | RFC-1 | `pr5-mimo-colocated-winplan` (`1611fdb0a`) | `pr4` | [`PR5.md`](./PR5.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/pr4-colocated-variable-rows-and-cp...pr5-mimo-colocated-winplan) |
| **PR-6a** | RFC-2 | `pr6a-mimo-bubble-ir-transport` (`5c7c9ede4`) | `pr5` | [`PR6a.md`](./PR6a.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/pr5-mimo-colocated-winplan...pr6a-mimo-bubble-ir-transport) |
| **PR-6b** | RFC-2 | `pr6b-mimo-bubble-engine` (`85e48a5d4`) | `pr6a` | [`PR6b.md`](./PR6b.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/pr6a-mimo-bubble-ir-transport...pr6b-mimo-bubble-engine) |
| **PR-7** | RFC-2 | `pr7-mimo-encoder-offload` (`e8b4fa795`) | `pr6b` | [`PR7.md`](./PR7.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/pr6b-mimo-bubble-engine...pr7-mimo-encoder-offload) |
| **PR-8** | RFC-2 | `pr8-mimo-bubble-example-and-bench` (`0edd92551`) | `pr7` | [`PR8.md`](./PR8.md) | [diff](https://github.com/Andydiantu/Megatron-LM/compare/pr7-mimo-encoder-offload...pr8-mimo-bubble-example-and-bench) |
