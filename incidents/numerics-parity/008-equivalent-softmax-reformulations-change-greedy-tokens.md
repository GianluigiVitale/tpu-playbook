---
id: INC-num-2026-09-19-equivalent-softmax-reformulations-change-greedy-tokens
title: Algebraically equivalent attention reformulations (local log-sum-exp merge, global-max softmax) changed greedy tokens on real weights
date: 2026-09-19 / 2026-09-19 (both kept disabled)
project: glm-5.x
tags: [symptom:parity-mismatch, symptom:wrong-output, layer:model-math, layer:kernel, hw:v4-64, stack:jax, stack:pallas]
status: wont-fix
---

# "Equivalent" softmax rewrites are different bf16 numerical paths

## Context
glm-tpu GLM-5.2 FP8 perf campaign on the frozen WS32 path (v4-64), levers D1/D5/D8/D10, real weights, fixed DB610 token
trail suite; plus a Kaggle-derived global-max attention variant.

## Symptom
- D1/D8/D5 reproduced 17/29 reference tokens; D1/D8 and D1/D8/D10 passed 29/29 [reported].
- Kaggle global-max attention: a 1.2-2.4x faster primitive, but tokens differed at index 5 in the verifier [reported].

## Root cause
Local normalization plus bf16 rounding (decode local LSE merge) and a different max/exponent scaling (global-max) round
the exponent weights differently. CPU fixture error bounds held, but real-weight greedy tokens changed.

## How it was attacked
- What worked: real-weight token parity over a fixed suite (DB610 trails) per lever combination, isolating D5.
- Dead ends: CPU fixture bounds as acceptance (did not predict the flip).

## Fix
D5 kept disabled for decode (its separately qualified prefill composition kept); global-max attention rejected.

## Cost
Two perf levers lost [reported]; the D5 isolation took part of 2026-09-19 [estimate].

## Generalizable rule
Validate any numerical reformulation (softmax/LSE merge, max trick, accumulation order) by real-weight token parity
over a fixed suite before counting its speedup; fixture error bounds are not enough.

## Evidence
- [private notes: glm-5.x] ("isolate decode D5 divergence")
- `git -C glm-tpu show archive/research-20260922:docs/perf/frozen-20260920/RESULTS_AND_DECISIONS.md`
- `ergo-private/notes/playbook-src/glm.md` §34 and "Dead ends" (Decode D5, Kaggle global-max attention)
- Related: [002](002-near-tie-flips-misjudged.md), [../serving-api-engine/015-health-flags-green-on-garbage-tokens.md](../serving-api-engine/015-health-flags-green-on-garbage-tokens.md)
