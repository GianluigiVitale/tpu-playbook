---
id: INC-ker-2026-07-07-vmem-estimator-undercount
title: CompileTimeScopedVmemOom by a few percent: kernel VMEM estimators and the 0.7x-limit heuristic under-count real Mosaic usage on v4
date: 2026-07-07 / recurring (last seen 2026-10-25)
project: glm-5.x, deepseek-v4, qwen3.8-27b, deepseek-v4.1
tags: [symptom:crash, layer:kernel, hw:v4, hw:v4-64, stack:pallas, stack:mosaic, stack:tpu-inference]
status: mitigated
---

# VMEM estimators under-count real Mosaic usage on v4

## Context
Auto-tilers and VMEM budgets in borrowed kernels pick tiles from an analytic estimate. Occurrences:
1. tpu-inference `gmm_v2` FP8-RHS dequantize-in-VMEM path on v4 at GLM dims, 2026-07-07 (fork; earlier V4-Flash fork fix
   [fork commit], re-applied for the Tokamax tiler on 2026-10-25).
2. Qwen3.8-27B GDN v3 on v4, tpu-inference v0.30.0, 2026-10-03.
3. tpu-inference RPA v3 on v4 (Qwen analysis T3), 2026-10-03.
4. GLM fused EP MoE, 2026-09-19/20 (declared scratch estimate).

## Symptom
```
CompileTimeScopedVmemOom: 11.44 MiB needed vs 11.20 MiB allowed        (2: 0.7 x 16 MiB)
```
(1) the tiler chose tile_k = size_k (6144 at GLM dims): ~25 MiB real use, scoped-VMEM OOM. (2) at mixed tile 64 the
PER_SEQ kernel needs 11.41-11.44 MiB, so every bucket of >= 64 tokens fails to compile. (3) estimate 6-8 MiB below
real use. (4) declared 10,234,880 B; real 35.39 MiB.

## Root cause
- (1) `_gmm_vmem_estimate` did not model the f32 dequant copy and scale-product intermediate of the dequant-in-VMEM path;
  and the tile_k shrink loop only ran when tile_n stepped below its floor, so at the floor tile_k stayed at size_k.
  Tokamax's `_gmm_vmem_estimate` also under-counts (2026-10-25).
- (2) the kernel's budget is a 0.7 x VMEM fraction; real use is a few percent above it.
- (4) layout padding, temporaries and 4.99 MiB of spills are not in the declared scratch.
Notes summarize real Mosaic use as 2-3x the declared estimate [reported].

## How it was attacked
- What worked: compile at real model dims (not toy dims) on v4; read the estimator against the actual path
  (dequant-in-VMEM intermediates).
- Dead ends: unknown.

## Fix
- (1) model the dequant intermediates, always run the tile_k shrink loop (fork commit); give the Tokamax tiler 0.8/0.9
  of `vmem_limit_bytes` on 16 MiB chips, compiler limit unchanged (fork commit).
- (2) overlay `gdn-v4-vmem-fraction`: 0.9 x VMEM on parts with <= 16 MiB; tile 64 at 0.9 was the fastest working
  setting ([private notes: Qwen3.8-27B]).
- (3) measured v4 tiles; keep declared estimates <= ~8 MiB (rule from `playbook-src/qwen.md` §B2; see 009).
- The mxu cluster prefiltered Pallas tile sweeps at a 14 MiB estimate (of 16) ([private notes: mxu-numerics] L89, `vmem_budget=14 << 20`).

## Cost
Unknown per occurrence; small each time.

## Generalizable rule
Treat any VMEM estimate as a lower bound. A VMEM OOM by a few percent on v4 is usually the 0.7x heuristic or an
estimator that misses intermediates: raise the fraction for that kernel only and re-verify correctness at every bucket;
admit configs by a real v4 compile, not by the estimate.

## Evidence
- [private notes: tpu-inference fork] (commit bodies)
- [private notes: Qwen3.8-27B] table row 2; `docs/ANALYSIS.md` T3, T6
- [private notes: glm-5.x] "Public fused EP MoE"
- `ergo-private/notes/playbook-src/qwen.md` §B3; `notes/h3-mxu-misc.md` §B.10; `notes/LESSONS.md` §2 item 4
- Related: [007 VMEM OOM](007-vmem-oom-v5-v6-sized-kernel-tiles-on-v4.md), [009 RPA v3](009-rpa-v3-notimplementederror-tpu-version-4.md)
