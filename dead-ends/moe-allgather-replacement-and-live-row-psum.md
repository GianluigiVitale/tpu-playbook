---
id: DE-moe-allgather-replacement-and-live-row-psum
title: MoE all-gather replacement and "live-row psum" on the GLM vLLM TP-32 path, judged by profiler event names
date: 2026-08-03..05
projects: [glm-5.x]
tags: [layer:collectives, hw:v4-64, stack:xla, stack:tpu-inference]
verdict: dead
---

# MoE all-gather replacement and live-row psum

## The idea
Cut collective time on the TP-32 decode path by replacing the MoE all-gather and by reducing only live rows.

## What was tried
- MoE all-gather replacement (an exact HLO change).
- Live-row psum as a standalone change.

## Why it failed
- All-gather replacement: 290.76 ms/token, a device regression although the HLO change was exact.
- Live-row psum: the named `all-reduce` count fell from 232 to 157 and latency improved 4.65 %, but gate-on reported 231
  `psum` events and the physical HLO reductions rose from 391 to 466. A profiler-name illusion.

## Cost
~2 days in the August vLLM-path perf push, which ended in the engine rewrite. [reported]

## Revisit only if
Never judged by profiler display names. Count collectives from optimized HLO / XPlane ops by call site
([proven](../proven-paths/fewer-larger-collectives.md)); the structural fix was a topology-first mesh
([proven](../proven-paths/ws32-2d-all-chips-every-layer.md)).

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incidents 24, 25; "Dead ends" (MoE all-gather, live-row psum)
- RESEARCH_LOG 2026-08-03 16:02, 2026-08-05 04:36 ([private notes: glm-5.x])
