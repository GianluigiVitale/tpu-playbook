---
id: INC-coll-2026-09-20-mtp-no-speedup-on-latency-bound-step
title: MTP speculative decoding accepted 71-99 % of drafts but gave 0.95-1.02x; the verify step cost ~120-163 vs ~70 ms
date: 2026-09-20 / 2026-09-20
project: glm-5.x
tags: [symptom:slow, symptom:drift, layer:serving, layer:collectives, hw:v4-64, stack:jax, stack:pallas]
status: wont-fix
---

# MTP gave no speedup on a collective/latency-bound decode step

## Context
GLM-5.2 native engine (WS32_2D) on v4-64, MTP speculative decoding variants R1-R3, Sept 2026 perf campaign.

## Symptom
Draft acceptance R2 0.84-0.99, R3 0.71-0.96 (one R3 case 2.924 of max 3 tokens/round) but the mean verifier step took
~120-122 ms (R2) and ~159-163 ms (R3) vs ~70 ms for an ordinary step [measured, MEASUREMENTS.md]:
0.95-1.02x [reported]. Suite: R2 13.55 and R3 14.61 tok/s vs 14.32 ordinary; in one run verification took 114 s of a
128.7 s decode wall; long outputs diverged from ordinary decoding [reported].

## Root cause
The GLM step was collective/latency-bound, so a multi-row verify cost far more than one ordinary step and ate the
acceptance gain. Contrast: Qwen3.8-27B on v4 (weight-streaming-bound step) got lossless MTP k=3 + async 2.29x (47 -> 108 tok/s),
because a 4-row verify costs about one step there [measured in that project]. For MoE, verify rows also touch more
distinct experts (more expert bytes streamed) [estimate].

## How it was attacked
- What worked: same-prefix replay (reset ordinary and R1/R2/R3 to identical committed state, compare per commit) localized
  the divergence to target evaluation before acceptance; 1,344 full-vs-written-span cache checks.
- Dead ends: layer instrumentation (R1) changed hidden outputs itself, so it could not claim a root cause.

## Fix
Not adopted ("no qualified gain").

## Cost
unknown.

## Generalizable rule
Before building speculative decoding, model the verify-step cost on the real step: speedup ~= tokens per round / (verify
cost / ordinary step). GLM's R2/R3 (verify 1.7-2.3x, <= 3 tokens/round) netted 0.95-1.02x, while Ergo's draft model
(verify 1.55-1.8x, L = 3.4) netted ~2x on a collective-bound step.

## Evidence
- [private notes: glm-5.x] (per-run accepted/proposed drafts and mean verifier ms)
- `ergo-private/notes/playbook-src/glm.md` dead-ends table (MTP R2/R3); `ergo-private/notes/k1-glm-main.md` §B7; `ergo-private/notes/k4-qwen.md` §1c
- [private notes: Qwen3.8-27B] (lossless MTP, contrast)
- Related: [001](001-tp32-decode-bound-by-tiny-global-combines.md), [022](022-faster-kernels-no-end-to-end-gain-when-collective-bound.md),
  [draft-model spec decode (counter-example)](../../proven-paths/draft-model-spec-decode-collective-bound-moe-v4.md)
