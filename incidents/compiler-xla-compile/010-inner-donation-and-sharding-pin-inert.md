---
id: INC-xla-2026-07-09-inner-donation-and-sharding-pin-inert
title: 128K KV OOM fixes via inner-jit donation and out_shardings pin did nothing (only outermost donation counts)
date: 2026-07-09 / 2026-07-09 (closed as dead end; cache shrunk instead)
project: glm-5.x
tags: [symptom:oom-hbm, layer:compiler, layer:runtime, hw:v4-64, hw:v5e, stack:jax, stack:xla, stack:tpu-inference]
status: mitigated
---

# 128K KV OOM fixes via inner-jit donation and out_shardings pin did nothing (only outermost donation counts)

## Context
GLM-5.2-FP8 on v4-64, vLLM + tpu-inference fork (torchax), 128K context with dense bf16 KV at dcp=1, jax 0.10.1.
2026-07-09.

## Symptom
```
Attempting to allocate 2.15G. There are 5.54G free. The largest contiguous region is 2.09G due to fragmentation.
```
At 96K success depended on luck (largest contiguous free ~114M to 157M); at 64K with dcp=1, `E1000`/OOM at compile.
A residual 161M copy was blamed on a broken donation chain.

## Root cause
- A 161M copy came from TPU XLA buffer assignment DECLINING a may-alias (physical layout) at the outer executable; no
  Python source line causes it.
- `donate_argnums` on an inner jit materializes nothing at the outer executable boundary: only the OUTERMOST donation
  counts (CPU-proven with a faithful HLO repro).
- `out_shardings` pins sharding, not physical layout; at dcp=1 input and output were both replicated, so there was no
  mismatch to fix (the same pin worked for dcp>1 striped caches).
- The wall was fragmentation, not capacity.

## How it was attacked
- What worked: four fit-checks; a CPU agent with a faithful HLO repro that proved both fixes inert by construction.
- Dead ends: L1 `out_shardings` pin and L2 inner `donate_argnums=(4,)` (`GLM_MLA_ALIAS_KV`), both inert on metal.
  Caveat: at 15:20 the same day the log found workers 1-7 had run stale code all night, which invalidated that night's
  fix tests; the inertness verdict rests on the CPU proof. An end-to-end `jax.experimental.layout` pin was left untried.

## Fix
Shrink the cache instead (fp8-KV, DCP, block_size). With the DCP fix the dense 128K gate went 77/77. The alias changes
stayed gated and byte-identical when off, as documented no-ops.

## Cost
~1 day [reported].

## Generalizable rule
Only the outermost jit's donation counts, and a sharding pin is not a layout pin. On a TPU OOM read "largest contiguous
region": if fragmentation is the wall, reduce buffer sizes rather than hunting copies. Donation effects show only on
device (dropping donation at 2 sites raised peak HBM 384.16 -> 447.15 MiB, +16.4%, on v5e 2x2 with identical outputs;
CPU tests were blind), so record per-chip peak HBM in every receipt.

## Evidence
- [private notes: glm-5.x]; RESEARCH_LOG (`git show a7293fd9^:docs/RESEARCH_LOG.md`) 2026-07-09
  12:50, 13:15, 14:00, 14:25, 15:20
- Donation-only-on-device measurement: [private notes: glm-5.x decision log] (iv) (per k2 §2)
- `notes/playbook-src/glm.md` §12 and dead ends; `notes/h1-glm-family.md` item 23; `notes/k2-glm-research.md` §2, §8 item 12
- Related: [011](011-xla-kv-cache-copy-compile-time-oom.md), [018](018-pageloop-masked-rmw-scatter-mislowering.md),
  `../loading-checkpoints-memory/`
