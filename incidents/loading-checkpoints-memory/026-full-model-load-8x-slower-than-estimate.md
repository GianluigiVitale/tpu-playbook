---
id: INC-load-2026-12-03-full-model-load-8x-slower-than-estimate
title: Full-model load took 622-651 s against an 80 s estimate (about 145 MB/s per host)
date: 2026-12-02 / 2026-12-03
project: amazon-ergo
tags: [symptom:slow, layer:loader, layer:storage, hw:v4-64, stack:jax]
status: fixed
---

# Full-model load 8x slower than the plan estimate

## Context
ergo-tpu-v4-64 on v4-64, 8 hosts, jax 0.11.2, libtpu 0.0.48.1. `load_check --plan-only` on real headers: 94.3 GB per host,
about 1,900 ranged GETs per host, estimate 79 s at 1.2 GB/s [estimate]. Source: the single allowed bucket, ranged reads.

## Symptom
L3 attempt 1 (r20261202-232505) full 64-layer load took 651 s; a later run 622 s [measured]. That is about 145 MB/s per host, roughly 8x the estimate. The 4-layer run
(+ head/embeddings) took 129.7 s.

## Root cause
The default loader read with too little concurrency: 1.41 GB/s aggregate across 8 hosts in the LD1 sweep [measured].
Host-side checks were single-threaded. The 1.2 GB/s per-host rate was an assumption, not measured on this pod/bucket
path.

## How it was attacked
- What worked: the plan-only tool gave the byte and request counts that made the gap visible; a pre-registered
  load-path sweep (LD1, 12 configs on 8 ranks) varied read threads, read processes and host checks.
- Dead ends: a load leak was excluded (HBM after load equals live weights).

## Fix
Multi-process ranged reads (`read_procs 32`, `threads 32`: 9.00 GB/s aggregate, 1.125 GB/s per host), local checks and
`host_threads 16`. The full 64-layer load now takes 81 s on every rank (94.3-94.6 GB/host, 9.28 GB/s aggregate), with
bit-identical outputs; adopted as the production default (LD1 ld1-20261203-214522, diag2-20261203-222302) [measured].

## Cost
About 10-11 min per full-model launch until the fix (one day of launches) [measured]; 81 s since.

## Generalizable rule
Never plan a load from the link's peak rate. Measure end-to-end GB/s per host with a short ranged-read probe before
sizing relaunch loops, and keep a per-host packed cache for reruns.

## Evidence
- `ergo-private/notes/r1-tpu-results.md` rows "load plan", "L2 timings", "L3 attempt 1", "Load-path sweep LD1",
  "Full 64-layer load with LD1 knobs"
- Related: [../../proven-paths/per-host-packed-weight-cache.md](../../proven-paths/per-host-packed-weight-cache.md),
  [013](013-gcsfuse-model-load-unusably-slow.md)
