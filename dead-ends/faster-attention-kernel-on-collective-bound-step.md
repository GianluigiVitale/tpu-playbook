---
id: DE-faster-attention-kernel-on-collective-bound-step
title: Faster attention (Pallas decode kernel, sparse attention) to speed up decode when the step is collective-bound
date: 2026-06-17 (DeepSeek-V4); 2026-07-26..31 (GLM 256K)
projects: [deepseek-v4, glm-5.x]
tags: [layer:kernel, layer:collectives, hw:v4-64, stack:pallas, stack:tpu-inference]
verdict: dead-on-this-hw for single-stream decode (fine for correctness, prefill, FLOP-bound regimes)
---

# Faster attention on a collective-bound decode step

## The idea
Attention is the textbook decode hotspot; a faster kernel or sparse selection should raise tok/s.

## What was tried
- DeepSeek-V4: Pallas decode kernel (1.4-4.3x faster at the core) on 32 chips.
- GLM-5.2: sparse DSA decode vs dense MLA at 262,144 tokens, dcp=8.

## Why it failed
| attempt | result | label |
|---|---|---|
| DSV4 Pallas decode | 1.000x end to end (step ~61.2 ms, comm/MoE-bound) | reported |
| GLM sparse vs dense, 256K decode | sparse 1.90-2.19 tok/s vs dense 3.83 tok/s (dense 1.8x faster) | reported |
| GLM sparse vs dense, 256K prefill | 1,340 s vs 983 s | reported |

GLM: a common-mode floor of 232 TP-32 single-token all-reduces x ~0.55 ms (~127 ms/step) in both arms; DCP already made
dense attend cheap (8.8 ms); sparse selection cost ~94 ms to save at most 8.8 ms.

## Cost
DSV4: one A/B increment; GLM: ~6 days (2026-07-26 to 07-31) of 256K runs, including the trace-capture work, and a fleet XPlane breakdown (64 cores x 15 steps per arm). [reported]

## Revisit only if
The step is no longer collective-bound (e.g. after a mesh redesign, at high batch, or in prefill). Measure the collective
floor first: collectives per step x latency bounds tok/s before any kernel work
([proven](../proven-paths/step-breakdown-before-tuning.md)). The DSV4 Pallas kernel stayed useful for generation quality
(MATH-500 82/100).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 21 (private commit); `ergo-private/notes/playbook-src/glm.md` incident 23
- `docs/19-256k-throughput-verdict.md` ([private notes: glm-5.x])
- [private notes: deepseek-v4-port] A.1
