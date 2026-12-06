---
id: INC-xla-2026-07-08-lax-cond-arena-both-branches-compile-oom
title: E1000 CompileTimeHbmOom because a lax.cond reserves memory for its never-taken branch
date: 2026-07-08 / 2026-07-08
project: glm-5.x
tags: [symptom:oom-hbm, layer:compiler, hw:v4-64, stack:jax, stack:xla, stack:tpu-inference]
status: fixed
---

# E1000 CompileTimeHbmOom because a lax.cond reserves memory for its never-taken branch

## Context
GLM-5.2-FP8 sparse (DSA) engine on v4-64 via vLLM + tpu-inference fork, building at `max_model_len` 33024, round-7 of
the DSA work, jax 0.10.1. 2026-07-08.

## Symptom
Engine build dies in compile with `E1000 CompileTimeHbmOom`. Every prefill-bucket program (T=64..512) was over budget.

## Root cause
XLA sizes a `lax.cond`'s memory arena over BOTH branches. Every prefill-bucket program reserved the never-taken
sparse-decode branch's gather arena (`seg_kv [T, topk=2048, width=640]` bf16, ~1.3 GB/layer at T=512) on top of its own
live buffers. Confirmed by the fix: the RESEARCH_LOG records the F1 static elision as "hardware-proven" (the 33K
sparse engine that E1000-OOM'd at compile then built).

## How it was attacked
- What worked: reasoning from the arena size per branch; proving the invariant that a program traced at token bucket
  T can only execute a pure-decode step if T <= the decode-step padding bound (mirrors the runner's padding functions).
- Dead ends: none recorded.

## Fix
Static branch elision (fork commit): `num_tokens` is trace-time static, so above the decode padding bound the decode
cond is not traced; at or below it the graph is unchanged; a missing config keeps the old cond. The remaining
sparse-prefill/dense cond arenas are ~17 MB at T=512/S=33K.

## Cost
unknown [reported as one fix commit].

## Generalizable rule
Do not put large alternative paths (prefill vs decode, sliding vs global) behind a runtime `lax.cond`: dispatch
statically per program, and check `compiled.memory_analysis()` temp bytes per program.

## Evidence
- [private notes: tpu-inference fork] (commit message has the full invariant)
- RESEARCH_LOG [private notes: glm-5.x] (~L3899, 2026-07-08: F1 hardware-proven)
- `notes/playbook-src/qwen.md` D4; `notes/k4-qwen.md` §3 item 2; `notes/LESSONS.md` 8.28
- Related: [011](011-xla-kv-cache-copy-compile-time-oom.md), [015](015-sparse-prefill-chunk-compile-hbm-oom.md)
