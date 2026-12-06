---
id: INC-xla-undated-unrolled-layer-program-compile-blowup
title: Fully unrolled whole-model programs: minutes per compile, ~20 min cold start, and once the XLA compiler was SIGKILLed
date: unknown / mitigated (program granularity)
project: glm-5.x, other
tags: [symptom:compile-timeout, symptom:slow, symptom:crash, layer:compiler, hw:v4-64, hw:v5e, stack:jax, stack:xla]
status: mitigated
---

# Fully unrolled whole-model programs: minutes per compile, ~20 min cold start, and once the XLA compiler was SIGKILLed

## Context
- GLM-5.x native engine (`glm_tpu`) on v4-64: the decode body is a Python loop over all 78 layers (fully unrolled), one
  compiled program per token step; no persistent compile cache in production.
- kaggle-tpu-lab `glm53-flash/engine` (a public third-party GitHub repo, MIT; pure JAX, v5e), 45-layer model, reviewed in the Qwen3.8-27B analysis.
Exact dates unknown.

## Symptom
- GLM: unrolled 78-layer programs took 163-250 s each to compile, cold 1,171 s [reported in u2 only; primary source not
  located] (unverified); whole cold start ~20 min including sha256 of ~100 GB/host (u1 §8; u1 gives
  "cold start verify+load+compile 1,219.9 s") [reported].
- kaggle engine: "A single unrolled 45-layer program got the XLA compiler SIGKILLed" [reported].

## Root cause
Program size grows linearly with unrolled layers; compile time and compiler memory grow with it. The kaggle kill reason
(host OOM or other) is unknown.

## How it was attacked
- What worked (kaggle engine): one jitted program per layer kind with layer params as program arguments
  (`layers_per_program=4` for decode, 1 for prefill), ~6 programs for 45 layers, caches donated; ~2 ms dispatch per
  launch amortized.
- Dead ends: one unrolled 45-layer program.

## Fix
- kaggle engine: per-layer-kind programs (`resident.py:235-263`).
- GLM: unchanged in the release (unrolled, accepted cold start). Recommendation for new ports: `lax.scan` over repeated
  layer groups (untested trade vs unrolled performance) plus a per-host persistent cache; but see 013 for the scan
  weight-copy cost.

## Cost
~20 min cold start per GLM engine session [reported].

## Generalizable rule
Do not compile a whole deep model as one unrolled program by default: group layers into a few programs per layer kind
(params as arguments, caches donated) or scan, and budget compile time per program before the first pod run.

## Evidence
- [private notes: Qwen3.8-27B] §2 (`resident.py` row)
- `notes/u1-glm-tpu-methodology.md` §8; `notes/u2-other-repos.md` recommendation 6; `notes/k4-qwen.md` §4b
- Related: [013](013-lax-scan-stacked-weight-slice-copies.md), [016](016-128k-program-compile-stall-hours.md),
  [002](002-persistent-cache-zero-hits-on-followers.md)
