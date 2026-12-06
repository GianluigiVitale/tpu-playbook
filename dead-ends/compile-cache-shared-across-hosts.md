---
id: DE-compile-cache-shared-across-hosts
title: Sharing one persistent compile cache across hosts or projects (copying rank 0's cache; a shared GCS JAX cache; torch_xla cache on libtpu 0.0.17)
date: 2026-10-26 (V4.1 followers); 2026-11 (torch_xla)
projects: [deepseek-v4.1, co-tenant project, mxu-numerics]
tags: [layer:compiler, hw:v4-64, stack:jax, stack:torch-xla, stack:libtpu]
verdict: dead (copy/shared); per-host caches work
---

# Sharing one compile cache across hosts or projects

## The idea
Compile once on rank 0, copy the cache directory to the followers (or point every project at one GCS cache), and skip
cold compiles everywhere.

## What was tried
- DeepSeek-V4.1: rank 0's persistent compile cache copied to the 5 followers.
- co-tenant project: torch_xla persistent cache with libtpu 0.0.17.
- An old queued-resource startup script that pointed at a shared GCS JAX cache.

## Why it failed
- V4.1 followers: 0 hits (per-host keys/entries differ; JAX writes only from process 0 by default).
- torch_xla / libtpu 0.0.17: entries failed to deserialize; every "hit" recompiled.
- Shared GCS cache: would defeat cold-cache HLO dumps and mix caches across projects (and a cache hit hides the HLO dump).

## Cost
Small per attempt; the risk is silent: a wrong-profile cache once cost 12.3 quality points. [reported]

## Revisit only if
A JAX release documents portable cache entries across processes/hosts. Meanwhile write a per-host cache on every host,
keyed by a sha of versions + code + model args + compile env
([proven](../proven-paths/persistent-compile-cache-all-hosts.md)), and count real hits plus compile time after a hit.

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 35; "Dead ends"
- `ergo-private/notes/playbook-src/ops-infra.md` incident 29; "Dead ends" (TPU_ALLOCATION item 9)
- `ergo-private/notes/LESSONS.md` §3 item 13
