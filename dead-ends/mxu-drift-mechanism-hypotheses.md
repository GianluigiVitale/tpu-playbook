---
id: DE-mxu-drift-mechanism-hypotheses
title: Mechanism hypotheses for cross-generation TPU drift that were falsified (subnormal FTZ, col16 order, famA emulator at large K, ORDER-ISO, moonshot pilots, judge noise)
date: 2026-06 .. 2026-10
projects: [mxu-numerics]
tags: [layer:model-math, layer:evaluation, hw:v4, hw:v5e, hw:v6e, stack:jax, stack:vllm]
verdict: dead (each falsified with pre-registered tests)
---

# Falsified MXU drift mechanisms

## What was tried and why each failed
| hypothesis | outcome | label | evidence |
|---|---|---|---|
| Subnormal FTZ drives drift | never fires: 0 of 4e8 weights and products in the band | reported | [private notes: mxu-numerics] |
| Fit the within-group 26-bit tree / align / sticky rule | 40+ variants; residual left until a post hoc group rule | reported | [private notes: mxu-numerics] |
| col16 stride-16 model for v6e cross-pass order | superseded; 13 named hypotheses scored on held-out data; the chosen xhalf only matches at M >= 8 (28.5 % / 26.8 % at M=1) | reported | [private notes: mxu-numerics] |
| famA per-row emulator at K >= 768 | 93.7 % -> 85.0 %, failed the pre-registered >= 94 % | reported | `ergo-private/notes/playbook-src/mxu.md` "Dead ends" |
| ORDER-ISO H1 as an order effect | a harness confound (Pallas arms never rounded logits to bf16); H2 null (38.8 % vs 42.2 %, p=0.76, power 45 %) | reported | same; incident 30 |
| Moonshot pilots (finish_reason predictor, batch as canary, layer localization, prompt-specific churn, first-token margin bridge) | all killed: drift is uniform across layers, prompt-agnostic, accrues by cascade; FP8 is batch-fragile | reported | [private notes: mxu-numerics] |
| "Judge noise" explains output flips | overturned: flipped outputs have similarity 0.13 | reported | [private notes: mxu-numerics] |

## Cost
Weeks of a research project; pre-registration kept each one cheap to kill. [reported]

## Revisit only if
New hardware generation or libtpu changes the arithmetic. What held: the bit-exact emulator and order pinning
([proven](../proven-paths/mxu-probing-and-bit-exact-emulator.md), [proven](../proven-paths/pinned-order-deterministic-serving.md));
the remaining v4-vs-v5e model-level difference is in f32 row sums of RMSNorm/softmax.

## Evidence
- `ergo-private/notes/playbook-src/mxu.md` "Dead ends"; incidents 19, 30
- `ergo-private/notes/k5-mxu.md` §3
