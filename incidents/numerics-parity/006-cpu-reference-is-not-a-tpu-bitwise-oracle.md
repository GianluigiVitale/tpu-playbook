---
id: INC-num-2026-09-20-cpu-reference-is-not-a-tpu-bitwise-oracle
title: CPU bitwise agreement did not transfer to TPU (fused reductions produced zero tokens on TPU); the CPU reference itself varied with M and thread count
date: by 2026-09-20 (glm-tpu RESULTS_AND_DECISIONS) / recurring 2026-10-12 (mxu-numerics), 2026-10-26 (deepseek-v4.1)
project: glm-5.x, deepseek-v4.1, mxu-numerics
tags: [symptom:parity-mismatch, symptom:wrong-output, layer:evaluation, layer:collectives, hw:cpu, hw:v4-64, stack:jax, stack:xla]
status: mitigated
---

# The CPU is the semantic oracle, not the TPU numeric oracle

## Context
CPU runs used as references or as pre-TPU validation: glm-tpu greenfield perf work (fused feature reductions),
DSV4.1 official CPU reference (`inference/model.py`) for long-context scoring, mxu-numerics PINSERVE design.

## Symptom
- glm: "fused feature reductions" (Q-a/KV-a/WK/head in one collective) were bitwise on CPU (real projection geometry)
  but the synthetic TPU full-step candidate produced zero tokens and was slower (~122 vs 64 ms, measured against a later
  bug-affected comparator, so not an equal-output perf comparison) [reported].
- DSV4.1: CPU BLAS rounding depends on M: prefill 128 vs 129 diverged from layer 20/24 on via top-k/route flips. The official
  long-context CPU reference was not reproducible across runs/thread counts (L16k ranks flipped, margin 0.35 vs 1.72).
- mxu: the same `exp` gave 1-ulp differences eager vs fused on CPU (206/2048) from FMA contraction.

## Root cause
CPU and TPU use different reduction orders, fusion and contraction (FMA) rules; CPU BLAS blocking depends on M and
thread count. A restructured collective that is order-safe on CPU is not on the TPU, and a CPU reference is only
reproducible at fixed M and thread count.

## How it was attacked
- What worked: a TPU full-step A/B before adoption (glm; it exposed the fused-reduction failure); pinning threads and recording thread count, comparing at
  fixed M (DSV4.1); FP64 adjudication instead of CPU bitwise equality (glm Gate D).
- Dead ends: shipping a reduction refactor on CPU evidence alone.

## Fix
Use the CPU for semantics (fp32/fp64, fixed M, pinned threads, recorded), and validate every numerics-relevant
refactor on TPU with real-weight token parity. For bitwise reduction refactors use integer-valued operands, whose sums
are order-independent (glm `live_rows_psum.py` trick).

## Cost
glm: one perf lever built and rejected [reported]; DSV4.1: oracle runs repeated; one 18.4k-token CPU reference took
31:44 for 26 layers and 113 GiB RSS [reported].

## Generalizable rule
CPU agreement proves semantics, not TPU bits. Fix M and thread count when using a CPU reference, allow ulp-level
elementwise differences unless both sides fix op order, and require a TPU run before accepting any reduction or fusion
refactor.

## Evidence
- `git -C glm-tpu show archive/research-20260922:docs/perf/frozen-20260920/RESULTS_AND_DECISIONS.md`
- [private notes: deepseek-v4-port] §12; tpu-inference fork [private notes: tpu-inference fork]
- [private notes: mxu-numerics] §5
- `ergo-private/notes/playbook-src/glm.md` "Dead ends" (fused feature reductions); `ergo-private/notes/h2-moe-qwen.md` §3 item 4; `ergo-private/notes/k3-deepseek.md` §3 item 14; `ergo-private/notes/k5-mxu.md` §3 item 14; `ergo-private/notes/k4-qwen.md` §3 items 10, 12; `ergo-private/notes/LESSONS.md` §1 item 11
- Related: [../collectives-sharding-perf/013-narrowed-collective-axis-invisible-on-cpu.md](../collectives-sharding-perf/013-narrowed-collective-axis-invisible-on-cpu.md), [../../dead-ends/cpu-bitwise-decode-rewrites.md](../../dead-ends/cpu-bitwise-decode-rewrites.md), [014](014-cross-generation-drift-below-identical-hlo.md)
