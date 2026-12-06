---
id: INC-coll-2026-08-06-pipeline-parallel-pp8-2x-slower-single-stream
title: Pipeline-parallel decoder (PP8) 2x slower than all-chips-per-layer; 206 of 246 ms looked like collective-permute time
date: 2026-08-06 / 2026-09-05
project: glm-5.x
tags: [symptom:slow, layer:sharding, layer:collectives, hw:v4-64, stack:jax, stack:pallas]
status: wont-fix
---

# Pipeline-parallel decoder (PP8) 2x slower than all-chips-per-layer

## Context
GLM greenfield native JAX/Pallas engine on v4-64 (32 chips), jax 0.10.1, libtpu 0.0.41. The design doc recommended
PP8_LP4 (8 stages x 4 chips); the alternative was WS32_2D (all 32 chips on every layer, mesh expert=8 x feature=4).
Workload: batch-1 (one live sequence) decode.

## Symptom
PP8_LP4: 2K decode p50 245.64 ms/token vs WS32_2D 122.63 ms (2.003x slower) [measured, profiler-free, fleet]. In its
64-core XPlane, 206.35 of 245.64 ms were 17 collective-permutes, which read like slow inter-stage wire time. An earlier
PP8 Pallas variant took 58.8 s per 78-layer body, 47.3 s of it stage-permute waiting (86.55 % backpressure), with
whole-matrix FP8 dequant on the critical path [measured].

## Root cause
With one live sequence, pipeline stages run strictly in series: each core waits while the other 7 stages run. One stage
transfer costs only 0.28-0.32 ms (p50 ~0.41 ms for the 2-transfer boundary) [measured]; local all-reduces totalled
0.464 ms. The "collective" time was waiting, not wire time. Separately, an 8 KiB control vector moved by 8 separate
ppermutes added launches: a small payload is not cheap when it is its own collective.

## How it was attacked
- What worked: per-op XPlane of the PP8 step showing permute count x per-transfer time far below the permute total;
  measured per-layer cost at 2 and 4 chips.
- PP16_LP2 rejected by bound without building: per-layer 3.835-3.873 ms on 2 chips vs 2.165-2.197 ms on 4 (1.75x);
  78 x 3.84 ms ~= 300 ms of stage compute alone, >= 2.3x slower than WS32 [measured inputs, bound derived]. The
  spec's Definition of Done was amended to accept a documented, evidence-backed rejection gate.

## Fix
WS32_2D promoted (glm-tpu `8a0d6f76`, Gate G closed 2026-09-05): 122.63 ms at 2K, 130.37 ms at 8K, peak HBM 24.8-26.4 GB/chip
[measured]. Pack control/health flags into an existing exchange (owner-health rode on the LSE exchange at no measurable cost).

## Cost
Weeks of the greenfield phase on the PP8 track (2026-08) [estimate]; PP16 cost nothing because it was bounded, not built.

## Generalizable rule
Pipeline parallelism cannot cut single-stream decode latency: stages serialize. In a trace, separate wire time from
wait time before calling a collective slow. Reject alternative meshes from one-layer measurements plus a bound.

## Evidence
- [private notes: glm-5.x] (gate-g CLOSED offline, §22 plan adjudication)
- [private notes: glm-5.x] §22.2, §22.3
- [private notes: glm-5.x] entry "2026-08-06 09:07" (PP8 Pallas body 58.804 s, 47,294 ms = 86.55 % stage-permute); `docs/greenfield/GATE_D_LESSONS.md @ 1101451b^` ~line 145 (8 KiB vector, eight separate ppermutes)
- `ergo-private/notes/playbook-src/glm.md` §26; `ergo-private/notes/k1-glm-main.md` §A2; `ergo-private/notes/h1-glm-family.md` §A items 4, 11
- Related: [001](001-tp32-decode-bound-by-tiny-global-combines.md), `case-studies/glm-5.x.md`
