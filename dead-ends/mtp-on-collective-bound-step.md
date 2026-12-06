---
id: DE-mtp-on-collective-bound-step
title: MTP speculative decoding on a collective/latency-bound MoE decode step (GLM R1-R3)
date: 2026-09-19/20
projects: [glm-5.x]
tags: [layer:serving, layer:sampler, hw:v4-64, stack:jax]
verdict: dead-on-this-hw for GLM's step shape
---

# MTP on a collective-bound step

## The idea
GLM has MTP heads; acceptance was high (0.84-0.90, up to 2.924 of 3 tokens/round), so 2-3x decode looked available.

## What was tried
MTP rounds R2/R3 on the native GLM engine (WS32_2D), same-prefix replay against ordinary decode.

## Why it failed
| arm | 6-case suite tok/s | label |
|---|---|---|
| ordinary | 14.32 | reported |
| R2 | 13.55 | reported |
| R3 | 14.61 | reported |

The verify step cost ~120 ms vs ~70 ms ordinary (0.95-1.02x); in one run verification took 114 s of a 128.7 s decode wall.
Long outputs diverged from ordinary decode (divergence localized to target evaluation before acceptance). Layer
instrumentation (R1) changed hidden outputs itself, so no root cause could be claimed.

## Cost
Part of the D-ladder campaign, 2026-09. [reported]

## Revisit only if
The step becomes weight-streaming bound (then a k-row verify costs ~one step: Qwen got 2.29x,
[proven](../proven-paths/lossless-mtp-weight-streaming-bound.md)), and the verify path is proven bitwise-consistent with
ordinary decode. For MoE, model verify cost as a function of distinct experts touched before building.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Dead ends" (MTP row); `RESULTS_AND_DECISIONS.md` (tag `archive/research-20260922`)
- `ergo-private/notes/k1-glm-main.md` §B item 7; `ergo-private/notes/LESSONS.md` §5b


## Not universal (2026-12-03)
Amazon Ergo on the same hardware class (collective-bound MoE decode, ~129 psums/token) got 2.02x b1 from a
separate draft model: verify round 1.55-1.8x an ordinary step with accepted length 3.4. Decide by measuring round cost
vs L, not by the step being collective bound: [draft-model-spec-decode-collective-bound-moe-v4](../proven-paths/draft-model-spec-decode-collective-bound-moe-v4.md).
