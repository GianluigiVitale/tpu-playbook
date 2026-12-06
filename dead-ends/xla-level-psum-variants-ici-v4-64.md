---
id: DE-xla-level-psum-variants-ici-v4-64
title: Replacing the per-layer chip psum with hierarchical / barrier-pinned / recursive-doubling variants at the XLA level (v4-64 ICI, 32 chips)
date: 2026-12-03
projects: [amazon-ergo]
tags: [layer:collectives, layer:sharding, hw:v4-64, stack:jax, stack:xla, symptom:slow]
verdict: dead-on-this-hw; the flat psum is the fastest of the XLA-expressible forms
---

# XLA-level psum variants on a collective-bound MoE decode step

## The idea
Ergo 1.1T MoE decode on v4-64 (mesh (8,4) expert x feature, 32 chips) runs ~129 chip-wide f32 psums per token
(64 attention-out [b,8192] + 63 MoE combine [b,9,8192]); in-program ~70 us each vs 46 us in a micro-bench, and a
6.7 us ppermute in the micro-bench. Hypothesis: a two-stage psum (feature then expert), the same with an
optimization_barrier so XLA cannot re-fuse it, or recursive doubling via ppermute (log2 32 = 5 hops) beats the flat
32-chip all-reduce.

## What was tried
`ergo_tpu/model/layers.py psum_chip` impls flat / hier / hier_ob / rd / hier_rd (bitwise-equal replicas on CPU, census
checked: rd = 0 all-reduce + 5 collective-permute per psum), A/B'd in one decode_bench ladder with an A/A spread
<= 0.9 % [measured]. Evidence: ergo-private/notes/r1-tpu-results.md "psum impl A/B" @ 37daef5, run
psl2b-20261203-123325; jax 0.11.2.

## Why it failed
ms/step, flat / hier_ob / rd / hier_rd [measured]:
- b1 22.27 / 22.09 / 23.37 / 23.24 (hier_ob -0.8 %, within ~1x the A/A spread)
- R4 35.8 / 38.4 / 38.1 / 37.6; R8 39.0 / 46.1 / 58.1 / 55.7; b16 56.6 / 72.0 / 99.1 / 95.0
- The 6.7 us micro-bench ppermute does not survive in-program: each of the 5 hops pays the straggler wait the flat
  all-reduce pays once. Offline 8-host xprof (all 64 core planes) of the same program: C1 44.8 us/op with 0.07 ms/step
  wait (= the micro-bench floor), C2 5.92 ms/step of which 2.48 ms is straggler wait from expert load imbalance
  [measured, notes/audit/offline-xprof-load-2026-12-03.md]. The cost is wait, not the algorithm.
- See incidents/collectives-sharding-perf/009 (in-program slower than micro-bench = straggler wait).

## Cost
~0.5 day: impls + tests + one 40-min ladder.

## Follow-up: custom Pallas one-shot / two-shot all-reduce (2026-12-03), same verdict
Micro-bench on 32 chips: two-shot 12.9 vs XLA 44.9 us at 32 KiB, 29.8 vs 45.8 us at 288 KiB [measured]; bitwise-equal
replicas; census confirms 138 -> 9 XLA all-reduces per b1 step. Decode step: b1 22.38 vs 22.32/22.25 ms (A/A), b16 60.1
vs 56.6 ms [measured] (ergo-private/notes/r1-tpu-results.md "P7" @ 9939a30, run p7ab-20261203-173035). A faster
collective kernel does not shorten a step whose collective time is straggler wait; fix the imbalance first.

## Revisit only if
The expert load imbalance is fixed (then the wire floor, 6.4 ms/step at b1, is what a custom Pallas one-shot
all-reduce would attack), or the mesh changes so the feature axis spans hosts. Parse ALL hosts' xplanes before
deciding: a host-0-only parse showed 0.07 ms wait and hid the 2.5 ms (dead-ends/observing-the-production-program).
