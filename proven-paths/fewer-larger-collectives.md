---
id: PP-fewer-larger-collectives
title: On a latency-bound pod, cut the number of collectives per layer - stack small same-axis reductions, pack flags into existing exchanges, replicate instead of per-step all-gather
projects: [glm-5.x, deepseek-v4.1, qwen3.8-27b]
tags: [layer:collectives, layer:sharding, hw:v4-64, stack:jax, stack:xla]
last-verified: 2026-09-19 on v4-64 (GLM-5.2 FP8 native engine); 2026-10-26 on 24 v4 chips (DeepSeek-V4.1)
---

# Fewer, larger collectives

## When to use
Small-batch decode on multi-host TPU, where each collective costs 13-85 us on ICI (1.3-1.5 ms on DCN) regardless of
payload. The count of collectives, not bytes, sets the floor.

## Recipe
- Build a per-call-site collective table from optimized HLO or XPlane ops (count x shape x us). Never count from profiler
  display names ([dead end](../dead-ends/moe-allgather-replacement-and-live-row-psum.md)).
- Stack same-axis reductions of a layer into one psum (8 gate/up feature psums -> one `[9,2,2048]`).
- Pack health/flags into an existing exchange (GLM packed owner-health into the LSE exchange: no measurable cost); 8
  separate ppermutes of an 8 KiB control vector helped make 17 launches cost 206 of 245.6 ms.
- Replicate explicitly at load rather than letting XLA all-gather a weight every step.
- Shrink token buckets for b1 decode: padding taxes every collective (`bf16[bucket,5120]` all-reduce 26.7 us at bucket 64
  vs 17.3 us at 16).
- Measure the gain in the full step: removed ops stop serialising neighbours (~2x the isolated estimate).

## Numbers
| change | before -> after | label | hardware / date | evidence |
|---|---|---|---|---|
| Grouped MoE: per layer 10 collectives + 27 launches -> 2 collectives + 2-4 launches (release code 2; frozen design table 4) | -13.6 ms (-11.3 %), ~2x isolated estimate | reported | v4-64, 2026-09-19 | `REFERENCE_LOWHANGING_FRUIT_20260919.md` §6 ([private notes: glm-5.x], research archive of 2026-09-22) |
| 8 gate/up psums stacked | 2.0 -> 1.0 ms | reported | same | `REFERENCE_LOWHANGING_FRUIT_20260919.md` §6 (same dir) |
| 157 scalar RMSNorm psums | cost 1.8-2.4 ms/step | reported | same | same |
| XLA all-gathered a 315 MB weight per step | 2 x 2.9 ms removed by replication (+0.44 GiB/chip) | reported | 24 v4 chips, 2026-10-26 | [private notes: deepseek-v4-port] §2b |
| b1 token bucket T=16 -> 2 | ITL 239 -> 151 ms | reported | same | same §2c |
| Qwen `MIN_TOKEN_BUCKET=16` (+ two copy fixes) | step 21.9 -> 18.65 ms | reported | v4-8, 2026-10-04 | [private notes: Qwen3.8-27B] |

## Pitfalls
- The MoE combine psum is mostly straggler wait: 27 us wire vs 238-374 us observed because the busiest owner holds 2-3
  of 8 routes (~30 ms of a 70 ms step). Log max-routes-per-owner per layer.
- Hierarchical psum / reduce-scatter+all-gather did not beat the DCN floor; f32 costs the same as bf16
  ([dead end](../dead-ends/hierarchical-collectives-dcn-floor.md)).
- A narrowed collective axis (`("expert","feature")` -> `("expert",)`) is invisible on CPU and on layouts where an axis
  has size 1; only a one-bad-chip probe on a real 2x2+ layout exposes it.

## Evidence
- `ergo-private/notes/h1-glm-family.md` §A items 2-5; `ergo-private/notes/h2-moe-qwen.md` §2
- `ergo-private/notes/LESSONS.md` §5a items 3-6, 9; `ergo-private/notes/k4-qwen.md` §1c
- [mesh mapping](mesh-mapping-feature-axis-intra-host.md)
