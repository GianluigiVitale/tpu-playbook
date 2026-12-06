---
id: INC-xla-2026-10-26-persistent-cache-zero-hits-on-followers
title: Copying rank 0's persistent compile cache to the other hosts gave 0 hits
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:recompile, symptom:slow, layer:compiler, layer:runtime, hw:v4, stack:jax, stack:xla, stack:vllm, stack:tpu-inference, hw:v4-64]
status: fixed
---

# Copying rank 0's persistent compile cache to the other hosts gave 0 hits

## Context
DeepSeek-V4.1-Flash served through vLLM with a Ray-free SPMD executor on 1-6 v4 hosts (one-host slices over DCN),
tpu-inference v0.32.0, jax/jaxlib 0.11.2, libtpu 0.0.48. Goal: cut cold start and first-request latency.

## Symptom
With rank 0's `VLLM_XLA_CACHE_PATH` directory copied to the followers, the followers got 0/121 cache hits (run
`gate3c4`) and recompiled everything. Cold: 133 programs, 1,615 s compile, first-request TTFT 213 s [measured].

## Root cause
JAX writes persistent-cache entries only from process 0 by default, and the cache keys differ per process, so a copy of
rank 0's entries never matches a follower's keys. Confirmed by the hit counts per rank before and after letting every
host write.

## How it was attacked
- What worked: per-rank hit counting; letting every host write its own entries with min compile time 0.
- Dead ends: copying rank 0's cache dir to followers (0/121 hits).

## Fix
Every host writes its own cache on local disk (`VLLM_XLA_CACHE_PATH=~/dsv41-xla-cache/serve`), all programs cached
(min compile time 0). The fork's `dsv41_serve.py` (`_cache_write_on_every_host`, L591-648) monkeypatches
`jax._src.compiler._cache_write` to set process id 0 temporarily; set `jax_persistent_cache_min_compile_time_secs=0` and
`jax_persistent_cache_min_entry_size_bytes=-1` (h2 §1.3). Result [measured]: hits 114/118 on rank 0 and 117/121 on
ranks 1-2; backend compile 2.0 s per process (cold 44-52 s); first request 22-26 s -> 2.4-6.6 s on a 3-layer subset;
full 40-layer server: 117/121 hits, 25 s compile, TTFT 213 s -> 29.8 s. Cache size 90-142 MB per host.

## Cost
unknown (a few serving runs) [estimate: under one session].

## Generalizable rule
On multi-host JAX, compile caches are per process: let every host write its own cache dir, set the min compile time
to 0, and count real hits per rank (jax.monitoring `/jax/compilation_cache/cache_hits`) in the run receipt.

## Evidence
- [private notes: deepseek-v4-port] ("Compile cache", "Compile cache hit rates")
- [private notes: deepseek-v4-port] §4
- `notes/playbook-src/deepseek.md` §35 and dead ends; `notes/h2-moe-qwen.md` §1.3; `notes/LESSONS.md` 3.13
- Fork [private notes: tpu-inference fork]
  L591-648: `install_compile_cache_monitor` (hit counting) from L591, `_cache_write_on_every_host` L627-648 (same
  function at L594-615 on a fork branch). The min-compile-time / min-entry-size settings are cited from h2 §1.3.
- Related: [003](003-compile-cache-dir-key-hygiene.md), [004](004-cache-key-hashes-pallas-source-locations.md),
  [005](005-torch-xla-persistent-cache-never-deserializes.md)

## Second report of the same event (formerly mh-019)

This event was filed twice in the working notes, once as mh-019 (Persistent compile cache copied from rank 0 gave 0/121 hits on the other hosts). The second report is kept below, unedited apart from heading levels and links.

### Context
DeepSeek-V4.1 SPMD serving on w0-w5 of the v4-64, tpu-inference v0.32.0, jax 0.11.2, `VLLM_XLA_CACHE_PATH` on local
disk, 2026-10-26 (gates gate3c4 / gate3c8).

### Symptom
Rank 0's cache dir copied to the followers gave 0/121 hits; every host recompiled everything at start.

### Root cause
JAX writes the persistent cache only from process 0 by default, and the cache keys differ per process. Confirmed by the
gate3c8 A/B (every host writing its own cache).

### How it was attacked
- What worked: every host writes its own cache, all programs cached (`JAX_PERSISTENT_CACHE_MIN_*=0`).
- Dead ends: copying rank 0's cache to the followers.

### Fix
Per-host `VLLM_XLA_CACHE_PATH` on local disk, written by every host, min compile time 0. gate3c8 (3-layer subset):
hits 114/118 on rank 0 and 117/121 on ranks 1-2; first request 22-26 s cold -> 6.6 s (T=65) / 2.4 s (T=512)
[reported]. P4 perf servers: TTFT 213 s cold -> 29.8 s warm, 117/121 hits [reported]. The private fork
patches `compiler._cache_write` so all processes write (`dsv41_serve.py:591-648`).

### Cost
unknown

### Generalizable rule
On multi-host, compile caches are per process: let every host write its own cache, key the directory by versions, code
and compile env, and check the hit count per host.

### Evidence
- [private notes: deepseek-v4-port] "Done" item 4
- tpu-inference fork (private branch) `dsv41_serve.py:591-648` (via `ergo-private/notes/LESSONS.md` §3 item 13)
- `ergo-private/notes/playbook-src/deepseek.md` #35
- Related: [001](001-serving-live-compile-launch-id-halt.md)
