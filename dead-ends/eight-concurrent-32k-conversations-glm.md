---
id: DE-eight-concurrent-32k-conversations-glm
title: Eight concurrent 32K-context conversations on GLM-5.3 FP8 (v4-64 native engine)
date: 2026-09-21
projects: [glm-5.x]
tags: [layer:serving, layer:compiler, hw:v4-64, stack:jax]
verdict: dead-on-this-hw at that config (4 concurrent works)
---

# Eight concurrent 32K conversations

## The idea
Raise concurrency from 4 to 8 chats at 32K context for more aggregate throughput.

## What was tried
8 concurrent 32K conversations on the release engine.

## Why it failed
TPU OOM at decoder compile (`compile_batch_decode`, including 2.87 GiB of fragmentation) although the cache allocation
alone had passed: fragmentation (2.87 GiB), program memory and a 3.05 GiB temporary KV copy XLA inserted (34.09 vs
30.75 GiB; see [xla-011](../incidents/compiler-xla-compile/011-xla-kv-cache-copy-compile-time-oom.md)). The 4-chat
release peak was already 28.23 GB (26.3 GiB) per chip against a 30.75 GiB usable `bytes_limit` (`ergo-private/notes/u1-glm-tpu-methodology.md` table).

## Cost
One attempt, recorded and main preserved ([private notes: glm-5.x]). [reported]

## Revisit only if
KV is shrunk (fp8 KV, shorter max context per slot), programs are consolidated, or the whole-cache copy is removed; check compile-time memory with CPU AOT
`memory_analysis()` before trying on the pod ([proven](../proven-paths/cpu-lowered-program-fingerprints-and-aot.md)).
Working point: 4 concurrent chats at 4.89-5.12 tok/s each ([proven](../proven-paths/ws32-2d-all-chips-every-layer.md)).

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incident 36; "Dead ends"; [private notes: glm-5.x]
- `docs/release/CONCURRENT.md`, `docs/release/concurrent-failure-20260921.json` ([private notes: glm-5.x])
