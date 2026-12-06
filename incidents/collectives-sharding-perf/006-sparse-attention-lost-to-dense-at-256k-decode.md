---
id: INC-coll-2026-07-26-sparse-attention-lost-to-dense-at-256k-decode
title: Sparse (DSA top-2048) attention decoded 1.8x slower than dense MLA at 256K context
date: 2026-07-26 / 2026-07-31
project: glm-5.x
tags: [symptom:slow, layer:collectives, layer:model-math, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: wont-fix
---

# Sparse (DSA top-2048) attention decoded 1.8x slower than dense MLA at 256K context

## Context
GLM-5.2-FP8 (MLA + DeepSeek Sparse Attention, top-2048) on v4-64, vLLM + tpu-inference fork, TP-32, decode context
parallelism dcp=8, 262,144-token context. Expectation: sparse attention should win at long context.

## Symptom
[measured, 64 cores x 15 decode steps per arm]

| | sparse DSA | dense MLA |
|---|---|---|
| decode wall | 1.90-2.19 tok/s (455-526 ms/step) | 3.83 tok/s (260.8 ms/step) |
| collectives | 183.7 ms | 171.0 ms |
| all-reduce invocations | 232/step | 232/step |
| selection (gathers + top-k/sort + glue) | ~94 ms | ~1 ms |
| attend kernel | 12.7 ms | 8.8 ms (full 262K stripe) |
| prefill | ~1,340 s | 983 s |

## Root cause
Structural, three parts: (1) a common-mode TP-32 single-token all-reduce floor, 232 x ~0.55 ms ~= 127 ms/step in both arms;
(2) context parallelism already made dense attend nearly free (8.8 ms, contiguous HBM streaming); (3) exact sparse
selection (scoring, distributed exact top-2048, position restore, selected-KV gathers) costs ~94 ms to save at most
8.8 ms. The best possible exact-semantics sparse outcome is parity; measured slopes do not cross before ~1M tokens on v4.

## How it was attacked
- What worked: fleet XPlane breakdown per arm with `scripts/analysis/parse_xplane.py` (agrees with xprof `hlo_stats`
  within 1 %); an in-worker tracer (`GLM_JAX_TRACE`) after a 2-day trace-capture saga.
- Dead ends: none beyond the A/B itself; a pre-measurement experiment ladder (`docs/18-sparse-decode-256k-ladder.md`)
  was replaced by the measurement.

## Fix
Accepted as an honest null (owner, 2026-07-31). Sparse wins live in prefill (after the gather fix, sparse prefill ~220
tok/s beat dense 140 at 128K, see [019](019-xla-scalar-gathers-dominate-sparse-prefill.md)), in quality, and in FLOP-bound regimes.

## Cost
~6 days (2026-07-26 to 07-31) of 256K campaign time, including the trace-capture work [reported].

## Generalizable rule
Before optimizing an attention variant, measure the collective floor and the attend share of the step. When per-layer
collective latency dominates single-token decode and KV is context-sharded, kernel FLOP savings evaporate.

## Evidence
- [private notes: glm-5.x]
- [private notes: glm-5.x] 2026-07-27 04:20, 2026-07-31 05:10 / 06:00
- `ergo-private/notes/playbook-src/glm.md` §23, dead-ends table
- Related: [022](022-faster-kernels-no-end-to-end-gain-when-collective-bound.md), [001](001-tp32-decode-bound-by-tiny-global-combines.md), `case-studies/glm-5.x.md`
