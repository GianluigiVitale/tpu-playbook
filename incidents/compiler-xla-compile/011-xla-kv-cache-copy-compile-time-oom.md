---
id: INC-xla-2026-09-21-xla-kv-cache-copy-compile-time-oom
title: Compile-time HBM OOM because XLA inserts a copy of a whole (shared or donated) KV cache
date: 2026-09-21 (glm) ; 2026-10-26 (deepseek-v4.1) / 2026-10-26 (v4.1 fixed); glm open
project: glm-5.x, deepseek-v4.1
tags: [symptom:oom-hbm, layer:compiler, layer:runtime, hw:v4-64, hw:v4, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# Compile-time HBM OOM because XLA inserts a copy of a whole (shared or donated) KV cache

## Context
- GLM-5.3 FP8 release engine (native JAX/Pallas, WS32 mesh) on v4-64, release batching at 32K context per
  conversation, 2026-09-21.
- DeepSeek-V4.1 paged path in the vLLM runner (P4 lane, a fork branch), v4 hosts,
  jax 0.11.2, libtpu 0.0.48, 2026-10-26. vLLM's 51 KV groups were overlaid onto one pool; holders of one per-block shape
  share an array.

## Symptom
- GLM: 8 concurrent conversations failed at TPU compilation of `batch_decode` (per chip), although cache allocation
  alone had passed. Compiler report [measured]: required 34.09 GiB vs available 30.75 (arguments 27.77, program 6.31,
  temporary_kv_copy 3.05, fragmentation 2.87, excess 3.34). Four conversations worked (4.89-5.12 tok/s each).
- DSV4.1: OOM with temps 31.31 GiB > 30.75 GiB (`r1f_oom`).

## Root cause
- DSV4.1: with several logical caches aliasing one shared array, a cache read that preceded the write in program order
  made XLA copy the whole shared array. Confirmed by the fix (write before first read + barrier ordering) removing it.
- GLM: the compiler report shows a 3.05 GiB temporary KV copy plus fragmentation; why XLA copied the cache in the batch
  decoder was not established (unknown).

## How it was attacked
- What worked (DSV4.1): order every cache write of a layer before its first read; order ring read -> write with an
  `optimization_barrier`.
- Dead ends: unknown.

## Fix
- DSV4.1: `paged.py` writes each layer's caches before the first read, ring read -> write ordered by an optimization
  barrier; one KV pool with 3 shared arrays (`kv_cache_manager._slot_key`).
- GLM: not fixed; the release supports 4 concurrent conversations (failure record kept as JSON).

## Cost
GLM: 8-conversation release target dropped to 4 [reported]. DSV4.1: unknown.

## Generalizable rule
A cache allocation that fits does not prove the compiled program fits: compile the full serving program in the capacity
test and read `memory_analysis()` temps. With aliased/shared or donated caches, write before read (or add an
`optimization_barrier` ordering) so XLA can update in place instead of copying the whole cache.

## Evidence
- [private notes: glm-5.x] (compiler_report_rounded_gib),
  `docs/release/CONCURRENT.md`; `@ fd5e8a74` (four-conversation release, 4.89-5.12 tok/s per active conversation)
- [private notes: deepseek-v4-port] "Done" item 2
- `notes/playbook-src/glm.md` §36; `notes/h2-moe-qwen.md` §2 table ("Shared cache array copied by XLA");
  `notes/LESSONS.md` 4.8
- Related: [008](008-lax-cond-arena-both-branches-compile-oom.md), [010](010-inner-donation-and-sharding-pin-inert.md),
  [012](012-narrow-minor-dim-relayout-copies.md)
