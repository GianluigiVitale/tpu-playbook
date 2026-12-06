---
id: INC-load-2026-09-20-xla-copies-undonated-or-shared-state-compile-oom
title: Long-context prefill fails to compile by under 1 GiB ("needed 31.45 GiB against 30.75 GiB"): XLA kept a second copy of the multi-GB cache
date: 2026-09-20 (GLM) / 2026-10-26 (DSV4.1 fixed)
project: glm-5.x, deepseek-v4.1, amazon-ergo
tags: [symptom:oom-hbm, symptom:crash, layer:compiler, layer:serving, hw:v4-64, stack:xla, stack:jax, stack:tpu-inference]
status: fixed
---

# Long-context prefill fails to compile by under 1 GiB: XLA kept a second copy of the multi-GB cache

## Context
v4-64, usable HBM `bytes_limit` 30.75 GiB per chip. Two engines, same root cause (a multi-GB state buffer the program
both reads and produces, not aliased in place):
- GLM-5.2 greenfield JAX engine (GLM paper repository), 2026-09-20: first 128K input (131,072 tokens) on the ordinary
  question path, 8 hosts, jax 0.10.1 / libtpu 0.0.41.
- DeepSeek-V4.1 vLLM runner (tpu-inference fork), 2026-10-26: one KV pool shared by 51 cache groups as 3 aliased arrays.

## Symptom
```
B128 prefill compilation needed 31.45 GiB against 30.75 GiB          # GLM, exceeding HBM by 720.25 MiB
r1f_oom: temps 31.31 > 30.75 GiB                                     # DSV4.1, EXIT 1
```
All eight GLM workers exited before any answer [reported].

## Root cause
- GLM: the new ordinary path did not donate the prefill/decode state, so XLA kept the input cache alive and materialized
  an output copy. The legacy long-context path already used exclusive state donation.
- DSV4.1: a layer read a shared cache array before writing it (and a ring was read after its write), so XLA could not
  update in place and copied the whole shared array.
Confirmed by the compile-time memory report and by the fix removing the excess with numerics unchanged.

## How it was attacked
- What worked: compile-time `memory_analysis()` / admission numbers per program; reasoning about which buffers are live
  across the update.
- Dead ends: see [018](018-hbm-fragmentation-not-capacity.md) for the GLM vLLM-era lesson that inner-jit donation and
  `out_shardings` do not alias anything (only the outermost jit's donation counts).

## Fix
- GLM: reuse exclusive state donation for runtimes whose capacity exceeds 8,192 tokens (prefill donates arg 2, decode
  arg 1; cache updated per layer with `.at[layer].set` to keep donation effective). Commit `b3ced443`.
- DSV4.1: every cache write of a layer before its first read, ring rows read before the ring write, ordered by
  `lax.optimization_barrier` (fork commit, 2026-10-26).

## Cost
GLM: one failed 8-host real-weight run (cold load + compile ~18 min class) [estimate from the 1,095 s cold start of the
preceding 8K run]. DSV4.1: one failed gate run [reported].

## Generalizable rule
Donate every multi-GB state at the OUTERMOST jit and update it in place; in a step that shares one cache array between
several logical caches, write before the first read (or order with `optimization_barrier`) so XLA never needs a copy.
Check compiled temp bytes against `bytes_limit` per program before the first real-weight run.

## Evidence
- [private notes: glm-5.x] (`docs/release/STATUS.md` diff: "needed 31.45 GiB against 30.75 GiB ... exceeding HBM by 720.25 MiB")
- [private notes: deepseek-v4-port] §Done item 2; fork [private notes: tpu-inference fork]
- `ergo-private/notes/u1-glm-tpu-methodology.md` §8, §15 item 6; `notes/h2-moe-qwen.md` §2 table; `notes/LESSONS.md` §4 item 8
- 2026-12-03 ergo-tpu-v4-64 (v4-64, jax 0.11.2, libtpu 0.0.48.1): the diagnostic program `check_replicas` took the KV state without donating it and touched it, so XLA copied it (temp 4.43 GB) and the program got an AdmissionError on the full model (run r20261202-235152) [measured]. Fix: donate the state, masked writes, return the state; next run admitted it (temp 494 MB, 49.7 s live compile). `ergo-private @ 1bb4542`; `notes/r1-tpu-results.md` row "L3 attempt 2". Diagnostic programs are programs too: donate state in them.
- Related: [025](025-executor-reset-allocates-new-kv-before-freeing-old.md), [018](018-hbm-fragmentation-not-capacity.md), [serving-api-engine/012](../serving-api-engine/012-kv-cache-budget-miscounted.md)
