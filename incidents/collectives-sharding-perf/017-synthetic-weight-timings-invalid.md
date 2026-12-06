---
id: INC-coll-2026-09-19-synthetic-weight-timings-invalid
title: Headline speedups measured on synthetic weights were invalid (unequal replicas; an empty-owner kernel bug)
date: 2026-09-19 / 2026-09-20
project: glm-5.x
tags: [symptom:wrong-output, symptom:silent-failure, layer:evaluation, layer:sharding, hw:v4-64, stack:jax, stack:pallas]
status: fixed
---

# Synthetic-weight speed numbers were invalid

## Context
GLM-5.2 native engine perf campaign on v4-64, 2026-09-19. Microbenches and step timings used synthetic weights at real
shapes ("timing is value-independent").

## Symptom
Headline figures 72.1 ms, 64.3 ms and 15.57-15.60 tok/s [reported], later downgraded. A grouped-MoE "speedup" also ran
on synthetic weights.

## Root cause
1. The synthetic-weight generator folded both mesh axes into partially sharded weights, so nominal replicas held
   different values (replicated layout violated).
2. The grouped-MoE kernel left the output window of a forced dummy grid row (empty owner) unwritten; on TPU that window
   is NOT zero even though the aliased HBM buffer was zero-initialised (16,384 nonzero f32 per host, occasionally
   non-finite) [measured]. CPU interpret mode could not see it. The "speedup" ran with this bug.

## How it was attacked
- What worked: real-weight validation of the same configs (`REAL_WEIGHT_VALIDATION_20260919.md`).
- Dead ends: trusting value-independence of timing without checking the replication layout.

## Fix
Fold only the partitioned axes (glm-tpu `45dbf17f`, "fix ... synthetic replicas"); explicitly store the zero accumulator
at the last K tile for empty owners. Old receipts downgraded to exploratory.

## Cost
Exploratory receipts withdrawn; unknown wall time.

## Generalizable rule
Synthetic weights must respect the replication layout, and an all-empty expert group must be tested on TPU for exact
zeros. Never quote synthetic timings as serving baselines; confirm every speedup on real weights.

## Evidence
- [private notes: glm-5.x]; `docs/perf/frozen-20260920/RESULTS_AND_DECISIONS.md @ archive/research-20260922`
- [private notes: glm-5.x]
- `ergo-private/notes/playbook-src/glm.md` §32, §33; `ergo-private/notes/h1-glm-family.md` §A item 12
- Related: `incidents/kernels-pallas-mosaic/` (empty-owner kernel bug), [018](018-host-sync-and-profiler-distort-timings.md)
