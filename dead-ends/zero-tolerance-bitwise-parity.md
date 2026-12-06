---
id: DE-zero-tolerance-bitwise-parity
title: Zero-tolerance / bitwise parity with another implementation as a gate (before a full-model run, or against a legacy engine)
date: 2026-08-29..09-04 (qwen-flash-v6e); 2026-08-16..09-04 (GLM Gate D)
projects: [qwen-flash-v6e, glm-5.x]
tags: [layer:model-math, layer:evaluation, layer:agent-workflow, hw:v6e, hw:v4-64, stack:jax, stack:tpu-inference]
verdict: dead (as a gate); bitwise checks stay useful within one engine
---

# Zero-tolerance bitwise parity as a gate

## The idea
If every intermediate matches the reference bit for bit (or within 0.01-0.0156 log-prob on a fixture, with exact sparse
selection IDs), correctness is proven and nothing can hide.

## What was tried
- qwen-flash-v6e (Qwen3.8-Flash-Next-FP8, v6e-8): hierarchical exact parity on a 4-layer, 512-hidden fixture (exact QSA ids,
  frozen 0.015625 then 0.01 budget) required BEFORE any full-model smoke run; Gated Residual "boundary variants" (no-inline,
  BF16x6, ReducePrecision, Pallas materialize, Pallas dataflow); HLO acquisition v1..v4; parsers v1..v3.
- GLM greenfield Gate D: bitwise-identical DSA selections with the legacy vLLM-path engine.
- A reviewer's "margin-aware relaxation" of exact QSA ids (rejected as hiding drift).

## Why it failed
BF16 rounding, XLA fusion, excess-precision folding and tie-breaks differ between correct implementations.
- qwen-flash-v6e: best 4-layer max |dlogprob| 0.005; all 5 boundary variants bit-identical in the public runner (family closed,
  [private notes: qwen-flash-v6e]). Never loaded the full checkpoint, never served a prompt, no perf number.
- GLM: WS32 8K runs gave exact 20/20 tokens but were refused because layer-1 DSA swapped 7 of 2048 positions; one bf16 ulp
  at hidden index 2795 flipped selections. An independent PyTorch FP32 scorer and the greenfield FP32 scorer, both within
  bounds, already disagreed on 2/2048 cutoff members. The legacy engine's own error vs fp32 had never been measured.
- The relaxation was rejected, but the exact-id gate stayed, so neither route resolved.

## Cost
qwen-flash-v6e: ~7 days of a v6e-8 (4 on sub-ulp drift, 3 on test plumbing); paused by the owner ([private notes: qwen-flash-v6e]).
GLM: ~3 weeks, > 10 protected tags with no decoder result. [reported]

## Revisit only if
Never as an entry gate. Use: full model first, then an fp32 oracle with a near-tie rule
([proven](../proven-paths/hf-fp32-oracle-score-every-token.md)); for disputed selections, adjudicate against an independent
FP64 reference (GLM contract §21.2, Gate D closed 2026-09-05 at `8d137413`). Time-box sub-ulp localization to <= 1 day;
if 2 variants of one hypothesis are bit-identical, stop the family. Bitwise remains right within one engine
(determinism pairs, refactor identity).

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incident A1; "Dead ends" rows 1-3
- `ergo-private/notes/playbook-src/glm.md` incident 27; "Dead ends" (bitwise parity of DSA selections)
- [private notes: Qwen3.8-27B] §5; revolution spec §21.1-21.6 ([private notes: glm-5.x], research archive of 2026-09-22)
