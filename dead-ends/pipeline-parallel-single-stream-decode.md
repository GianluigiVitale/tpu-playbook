---
id: DE-pipeline-parallel-single-stream-decode
title: Pipeline parallelism (PP8 / PP16) for batch-1 decode of a 750B MoE on the v4-64 pod
date: 2026-08-06 (PP8 Pallas variant attributed); 2026-08-27 (PP8_LP4, DB563); 2026-09-05 (Gate G: PP16 rejected unbuilt)
projects: [glm-5.x]
tags: [layer:sharding, layer:collectives, hw:v4-64, stack:jax, stack:pallas]
verdict: dead for single-stream latency
---

# Pipeline parallelism for single-stream decode

## The idea
The design doc recommended PP8 (8 stages x 4 chips): each stage holds 1/8 of the layers, inter-stage traffic is one
activation per token, so collectives stay intra-stage.

## What was tried
- PP8_LP4 greenfield decoder (DB563), including an early Pallas variant.
- PP16_LP2 was bounded from measurements and never built.

## Why it failed
With one live sequence the stages run strictly in series; each permute is ~0.3-0.4 ms of wire, the rest is waiting on
the other 7 stages.
| variant | result | label |
|---|---|---|
| Early PP8 Pallas variant | 58.8 s per 78-layer body; 47.3 s stage waits (86.55 % backpressure); whole-matrix FP8 dequant on the critical path | reported |
| PP8_LP4 | 245.6 ms/token, 206.4 ms in 17 collective-permutes | reported |
| WS32_2D (all chips every layer) | 130.4 ms/token | reported |
| PP16 bound | >= 245.6 ms (layer cost 3.84 ms on 2 chips vs 2.17 ms on 4) | reported |

## Cost
Weeks of protected TPU work on the PP8 branch before adjudication. [estimate]

## Revisit only if
Throughput serving with many concurrent sequences in flight (pipeline bubbles filled), or a model too large for
all-chips-every-layer HBM. For latency, use [WS32_2D](../proven-paths/ws32-2d-all-chips-every-layer.md) and reject plans
from measured per-layer bounds before building them.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incident 26; "Dead ends" rows PP8_LP4, PP16_LP2
- [private notes: glm-5.x] (Gate G closed); revolution spec §22.2-22.3 (tag `archive/research-20260922`)
- [private notes: glm-5.x] (DB563 245.6 / 206.4 ms)
- Same ref, `docs/RESEARCH_LOG.md` 2026-08-06 09:36 (DB442: 58.8 s body, 47.3 s = 86.55 % stage-permute waits)
