---
id: DE-synthetic-weight-speed-numbers
title: Trusting speed (or correctness) numbers measured on synthetic / random weights
date: 2026-08 .. 2026-09-19 (GLM); 2026-10 (DeepSeek-V4.1)
projects: [glm-5.x, deepseek-v4.1]
tags: [layer:kernel, layer:evaluation, hw:v4-64, stack:pallas, stack:jax]
verdict: dead as final evidence; fine for early timing with checks
---

# Synthetic-weight speed numbers

## The idea
Timing is value-independent, so benchmark with generated weights at real shapes and skip the slow real load.

## What was tried
GLM perf microbenchmarks and early full-step speed numbers on synthetic weights; DeepSeek-V4.1 end-to-end bars on random weights.

## Why it failed
- GLM (a): the generator seeded replicas differently, so replicas were unequal and early speed numbers invalid.
- GLM (b): the grouped-MoE "speedup" ran with an empty-owner bug: on TPU the unwritten output window of a forced dummy grid
  row is NOT zero even though the aliased buffer was zero-initialised (16,384 nonzero f32 per host, occasional non-finite).
  CPU interpret mode cannot see it.
- V4.1: random-weight end-to-end bars are invalid: one fp32 value 1 ulp from a bf16 midpoint gave logits rel 0.054; 1 bf16
  ulp injected gave argmax 0.73-0.85 in 4/12 trials.

## Cost
Re-measurement of the affected speed numbers; a kernel fix (explicitly store the zero accumulator at the last K tile). [reported]

## Revisit only if
Use synthetic weights only for early timing, with equal replicas asserted, an all-empty expert group tested on TPU for
exact zeros, and every claimed win re-measured on real weights (GLM `REAL_WEIGHT_VALIDATION_20260919.md`).

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incidents 32, 33; `ergo-private/notes/h1-glm-family.md` §A item 12
- `ergo-private/notes/k3-deepseek.md` §3 item 11
