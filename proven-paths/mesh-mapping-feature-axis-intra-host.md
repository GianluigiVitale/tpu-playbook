---
id: PP-mesh-mapping-feature-axis-intra-host
title: On the v4-64 pod, put the feature (TP) axis on the 4 chips of one host and the expert axis across the 8 hosts
projects: [amazon-ergo, glm-5.x]
tags: [layer:sharding, layer:collectives, hw:v4-64, stack:jax, stack:libtpu]
last-verified: 2026-12-02 on YOUR_TPU_NAME, jax 0.11.2, libtpu 0.0.48.1
---

# Mesh mapping: feature axis intra-host, expert axis across hosts

## When to use
A 2D (expert x feature) mesh over the 32 chips of `YOUR_TPU_NAME` (topology 2x4x4, 8 hosts x 4 chips, no wraparound).
Decode at small batch is collective-latency-bound, so the mapping of mesh axes to physical coords matters.

## Recipe
- Order devices by coords; build feature = the 2x2 chips of one host (x, y%2), expert = (y//2, z) across 8 hosts.
- Each host then owns exactly one expert group (1/8 of experts, contiguous): host-local weight reads at load.
- Count collectives, not axes, and measure on your mapping: on the intra-host mapping (warm) an expert + feature psum
  pair is ~36 us (23.0 + 13.1) vs ~55 us for one all-32 psum; with the glm-tpu mapping (cold) it was ~84 vs 63 us.
- Never all-gather big tensors over 32 chips in decode (853 us/MiB).
- `jax.process_index()` != worker number (w0 reported index 3): derive device placement from `jax.devices()` coords, pick
  rank-0 duties by worker number, and pass explicit `coordinator_address=<w0>:8476, num_processes=8, process_id=<worker>`
  (auto-detect failed with RegisterTask DEADLINE_EXCEEDED).

## Numbers (psum, us, fp32 payload per chip; second "warm" run)
| mapping | hosts per feature / expert group | expert 4K | expert 64K | feature 4K | feature 64K | all-32 4K | label |
|---|---|---|---|---|---|---|---|
| feat=z, exp=(x,y) (glm-tpu default) | 4 / 2 | 38.4 | 35.7 | 15.2 | 20.2 | 52.6 | measured |
| **feat=intra-host (x, y%2), exp=(y//2, z)** | **1 / 8** | **23.0** | 37.9 | **13.1** | 18.8 | 55.5 | measured |
| feat=y, exp=(x,z) | 2 / 4 | 33.2 | 33.4 | 13.1 | 21.8 | 53.7 | measured |

First run (same day) gave ~2x higher single-axis numbers (e.g. expert psum 45.0 us at 4 KiB, all-32 psum 63.0 us,
all-32 all_gather 853 us at 1 MiB): treat absolute values as +-2x and re-verify in the perf phase.

## Pitfalls
- The 13 us per collective assumed in earlier notes was up to ~3x optimistic for cross-host collectives: warm
  single-axis psums spanning hosts were ~13-38 us (a 2-host feature axis 13.1 us at 4 KiB, expert axes 23.0-38.4 us),
  and ~31-47 us in the cold first run. The intra-host mapping wins on the expert axis (23.0 vs 33-38 us at 4 KiB) and
  on the feature axis at 64 KiB (18.8 vs 20-22 us); at 4 KiB a 2-host feature axis matched it. Each per-layer
  cross-host collective in a 64-layer model costs ~2.2 ms/token [estimate, at ~35 us].
- Benchmark with a `fori_loop` of dependent collectives inside one `jit(shard_map)`; isolated calls measure dispatch.

## Evidence
- `ergo-private/notes/m1-collectives-measured.md` (M1, M1b; scripts `scratch/collbench.py`, `collbench2.py`), measured 2026-12-02
- Related: [hardware/v4-64-pod.md](../hardware/v4-64-pod.md), [fewer, larger collectives](fewer-larger-collectives.md)
