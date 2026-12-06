---
id: INC-num-2026-12-03-massive-activation-row-amplification
title: One prompt row decorrelates from the oracle mid-stack (rel err 0.05 -> 0.97, router overlap 0/8) although every engine layer is correct
date: 2026-12-02 / 2026-12-03 (not a bug)
project: amazon-ergo
tags: [symptom:parity-mismatch, symptom:drift, layer:model-math, layer:evaluation, hw:v4-64, stack:jax]
status: wont-fix
---

# Massive-activation row diverges, every layer correct

## Context
Ergo 1.1T MoE (64 layers, MXFP4 experts, MXFP8 act qdq) on v4-64, jax 0.11.2. Prefill of a 1030-token code prompt
vs a CPU f64 streaming oracle that runs the same math (engine mode). Two rows (655, 613) failed the per-token
target-logprob bar; row 655 is an attention-sink-like row (one hidden dim ~ +-900..1300 from layer 8 on).

## Symptom
Per-layer taps (engine h_out vs oracle h_out at the same row): rel err 0.005 up to L15, then 0.33 at L16, ~0.97 from
L21; routed expert overlap 0/8 from L21. Looks like a kernel bug in layer 16 for large-magnitude rows. With MXFP8 act
off the jump at L16 is still 0.22 (so not the qdq).

## Root cause
Amplification, not a bug. Test that decided it ("own_rel_err"): dump the ENGINE's layer-(L-1) output at all rows,
run the oracle's layer L on that exact input (CPU), compare with the engine's layer-L output.
- Engine layer vs oracle layer on the same input: L8 median 0.0012 / max 0.014; L16 median 0.0019 / max 0.044
  [measured]. Row 655 at L16: input err 0.090 -> own err 0.0079 but chained err 0.353.
- So a 9 % upstream difference at that row becomes 35 % after one correct layer; the oracle does the same thing
  under +-1 bf16 ulp input perturbation (target logprob moves ~1 nat at p90 [measured]).
Evidence: ergo-private/notes/r1-tpu-results.md rows "L2 taps dump" and "own_rel_err" @ 7692817; runs
l2d-20261203-132145, l2own-20261203-150313.

## How it was attacked
- Worked: taps dump of only the rows of interest (in-program row gather, small KV so 64 layers fit admission), then
  own_rel_err on the first divergent layer. ~20 min TPU + ~13 min CPU per 2 layers.
- Dead ends: MXFP8 off (jump persists), stale-KV hypothesis (score after a dirty lane bitwise equal), chasing the
  chained per-layer error (it cannot tell bug from amplification).

## Fix
None needed. Gate per-token correctness with a noise-calibrated, multi-seed / categorical criterion instead of
fixed per-row bars on chaotic rows.

## Cost
The decisive own_rel_err test took ~20 min TPU + ~13 min CPU per 2 layers [measured]; the time spent chasing the
chained per-layer error before it is not recorded.

## Generalizable rule
A chained per-layer tap comparison cannot separate a bug from amplification. Before calling a layer buggy, feed the
oracle layer the engine's own input (own_rel_err). If own error is bf16-level the layer is correct. Rows with
massive activations / attention sinks amplify tiny differences: expect them to be the first to diverge.

## Evidence
- `ergo-private/notes/r1-tpu-results.md` rows "L2 taps dump" and "own_rel_err"; runs l2d-20261203-132145,
  l2own-20261203-150313
- Related: [num 018](018-mxfp4-kernel-gate-one-bf16-ulp-vs-xla-is-wrong-on-tpu.md),
  [../../dead-ends/long-greedy-equality-as-gate.md](../../dead-ends/long-greedy-equality-as-gate.md),
  [../../dead-ends/zero-tolerance-bitwise-parity.md](../../dead-ends/zero-tolerance-bitwise-parity.md)
