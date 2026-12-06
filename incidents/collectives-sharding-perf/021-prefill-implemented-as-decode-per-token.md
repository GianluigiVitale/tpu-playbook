---
id: INC-coll-2026-09-07-prefill-implemented-as-decode-per-token
title: Long-context prefill ran at 32-45 tok/s because the prompt was fed through the batch-1 decode step one token at a time
date: 2026-09-07 / 2026-09-19
project: glm-5.x
tags: [symptom:slow, layer:model-math, layer:serving, hw:v4-64, stack:jax, stack:pallas]
status: fixed
---

# Prefill implemented as the decode step called once per prompt token

## Context
GLM-5.2 greenfield native engine (WS32_2D) on v4-64, 2026-08 to 09. The decoder was built and validated batch-1 first;
prompt ingestion reused it ("serial prompt processing"). Long-context gates (128K, 256K) needed full prompts.

## Symptom
256K E0 prefill: 262,144 tokens in 8,152 s = 32.2 tok/s; 128K ~2,800 s = 45.5 tok/s [reported]. Each long-context
evidence run cost hours of the shared pod.

## Root cause
Design, not a bug: decode-per-token cannot reuse a weight tile across rows, so every prompt token pays the full
batch-1 step (collective floor included). Bigger chunks or `vmap` over a stateful decode step do not change this.

## How it was attacked
- What worked: owner pivot (spec §24, 2026-09-07): a separate, default-off, token-batched, layer-major prefill executable
  (multiple causal positions per layer, weight tiles reused across rows, MoE correct when all routes hit one owner,
  bounded scratch), measured on bounded tests before long runs.
- Dead ends: "merely increasing chunk size or applying vmap to a stateful decode step" (rejected in the spec).

## Fix
P1 prefill integrated (glm-tpu `45dbf17f`, 2026-09-19): research prefill 138.85 tok/s on a 2,034-token prompt, 2.2x the
62.76 tok/s of DB610 [reported]; prefill MoE row pooling B512 gave 174.1 vs 123.3 prompt tok/s (+41 %) [measured].

## Cost
Hours of shared-pod time per long-context run (8,152 s at 256K, unverified against raw logs); the pivot avoided
"another two days on serial prompt processing" (spec §24 wording) [reported]. Total time spent before the pivot: unknown.

## Generalizable rule
Build prefill as a token-batched, layer-major program from day 1; never ship decode-per-token as the prompt path, even
temporarily for long-context gates.

## Evidence
- [private notes: glm-5.x] §24.2 ("Genuine prefill, not a renamed token scan"), §25
- [private notes: glm-5.x]
- `ergo-private/notes/k1-glm-main.md` §A3, §B2 (8,152 s and 2,800 s figures: UNVERIFIED against raw logs)
- Related: [009](009-moe-combine-psum-is-straggler-wait.md), `case-studies/glm-5.x.md`
