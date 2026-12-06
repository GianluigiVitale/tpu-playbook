---
id: DE-router-onehot-select-at-b16
title: Bitwise one-hot select of router weights (router_onehot) instead of a gather, decode b16 on v4-64
date: 2026-12-04
projects: [amazon-ergo]
tags: [layer:model-math, layer:compiler, hw:v4-64, stack:jax, stack:xla]
verdict: dead-on-this-hw (NO-GO: not bitwise in-program at b16)
---

# Router one-hot select at b16

## The idea
Replace the router weight gather with `w0 = OR_e where(idx == e, bits(s), 0)` bitcast back: exact for every value
(+-0, denormals, inf, NaN payloads) and gather-free. A float add-reduce instead is NOT exact (XLA:CPU flushes denormal
sums; a +0 fill loses -0.0). Shipped together with `rope_roll` as "glue2".

## What was tried
- glue2-20261204-050115 (rope_roll + router_onehot on top of production): b16 47.32 -> 46.18 ms, b6 -0.88 ms, b1 flat
  [measured]; variant_parity FAIL: b16 greedy 7/16 lanes and sampled 8/16 lanes differ (first diffs at tokens 4-27);
  score 8/8 and b1 bitwise; A-vs-A equal, control differs.
- Single-flag parity: vprr-20261204-053639 rope_roll alone PASS; vpro-20261204-055246 router_onehot alone FAIL with
  the identical glue2 divergences.

## Why it failed
Exact on CPU (9 tests) and standalone, but inside the compiled b16 decode program on TPU the change moves bits
(fusion context; same class as [ker-022](../incidents/kernels-pallas-mosaic/022-standalone-equal-kernel-differs-in-model.md)).
The pre-registered rule required bitwise parity at b1 and b16, so the flag was dropped; its speed share was never
isolated (the combined gain is mostly rope_roll's: rr1 -0.79 ms at b16).

## Cost
One glue2 pod run + one single-flag parity run (~1 h of pod time) plus the CPU build. [estimate]

## Revisit only if
Bitwise-vs-old-path stops being the adoption gate (e.g. certification against the oracle, as done for the glue
bundle under rs1: [num-022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md))
AND a single-flag A/B shows a gain above the A/A noise floor.

## Evidence
- `ergo-private/notes/r1-tpu-results.md` rows glue2, vprr/vpro; `notes/glue2-handover.md` (change, outcome)
- `ergo-private` (private history 946481f) (glue2 NO-GO), 4e21715 (router_onehot dropped)
- Related: [lane-table-rope-roll](../proven-paths/lane-table-rope-roll.md)
