---
id: INC-num-2026-09-23-end-to-end-tolerances-on-random-weights
title: End-to-end parity bars on random/tiny-weight models failed correct implementations (one fp32 ulp -> logits rel 0.054; engine-vs-engine failed rtol 0.02)
date: 2026-09-23..27 (glm-tpu reference validation) / 2026-10-25..26 (deepseek-v4.1 p3)
project: glm-5.x, deepseek-v4.1
tags: [symptom:parity-mismatch, layer:evaluation, layer:model-math, hw:v4, hw:cpu, stack:jax]
status: fixed
---

# End-to-end tolerances on random weights are not a valid gate

## Context
Tiny random-weight fixtures used as end-to-end parity gates: glm-tpu reference validation (CPU, fp32/fp64) and the
DSV4.1 per-op harness and G5 end-to-end gate (fixture seed 41017, real topology, v4 + CPU oracles).

## Symptom
- DSV4.1 G5 end-to-end failed: logits rel 0.0543 against a < 5e-2 bar [reported].
- DSV4.1 quantized goldens on random weights were chaotic: fp8 vs bf16 logits rel 0.70, argmax agreement 0.08, route
  overlap 0.81.
- glm: absolute tolerances (rtol 0.02 / atol 0.0625) failed even engine-vs-engine (two accepted engines) and
  reference-vs-itself under a different block partition (1/9 tokens, 5/32 selection sets differ).

## Root cause
Random weights give near-tie routing and selections everywhere (router margins of 1.5e-5 occur); one rounding change
moves a row to another expert and amplifies. DSV4.1: the G5 failure was ONE fp32 value 1.0 fp32 ulp from a bf16
rounding midpoint at L3. Amplification control: inject 1 bf16 ulp at a random element of the reference, 12 trials ->
8 absorbed, 4 give logits rel 0.12-0.17 and argmax 0.73-0.85 [reported].

## How it was attacked
- What worked: the amplification control above; glm "impose decisions after checking them" (verify each reference
  routing/selection is an exact top-k of FP64 scores within regret 0.02 of score scale, then force those decisions into
  the FP64 run); per-row `first_excess` diagnostics (7 of 11 out-of-bound rows sat right after a router margin <= 1.8e-4).
- Dead ends: tightening or loosening absolute end-to-end bars.

## Fix
- DSV4.1: gate per layer, teacher-forced (<= 1 bf16 ulp per element, <= 1 row per layer), quantized modes only per op
  with tolerance = measured floor rel(fp8, fp32nq); end-to-end only on real weights.
- glm: floor-relative acceptance: candidate bound ratio <= 1.15 x engine-vs-engine floor, fraction outside <= 2 x floor,
  set-unequal steps <= floor; constants tightened to measured worst (1.087, 1.71) plus margin.

## Cost
unknown [reported as several review rounds].

## Generalizable rule
No end-to-end tolerance bars on random weights. Gate tiny fixtures per op/per layer teacher-forced against a measured
floor, force discrete decisions before comparing continuous outputs, and run end-to-end checks only on real weights.

## Evidence
- [private notes: deepseek-v4-port] §2; [private notes: deepseek-v4-port] (fp8 vs bf16 rel 0.70 / argmax 0.08 / route overlap 0.81); [private notes: deepseek-v4-port] (seed 41017)
- [private notes: glm-5.x]
- `ergo-private/notes/k3-deepseek.md` §1.3, §3 item 11; `ergo-private/notes/k1-glm-main.md` §A5; `ergo-private/notes/LESSONS.md` §8 items 7, 9
- Related: [proc 007](../process-agents-evaluation/007-tests-that-cannot-fail.md), [../../proven-paths/parity-ladder-op-to-real-weights.md](../../proven-paths/parity-ladder-op-to-real-weights.md),
  [../collectives-sharding-perf/017-synthetic-weight-timings-invalid.md](../collectives-sharding-perf/017-synthetic-weight-timings-invalid.md)
