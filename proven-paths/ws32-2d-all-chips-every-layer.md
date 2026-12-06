---
id: PP-ws32-2d-all-chips-every-layer
title: Single-stream decode of a 750B MoE with all 32 chips on every layer (expert=8 x feature=4, "WS32_2D") instead of pipeline stages
projects: [glm-5.x]
tags: [layer:sharding, layer:collectives, hw:v4-64, stack:jax, stack:pallas]
last-verified: 2026-09-29 on YOUR_TPU_NAME (GLM-5.3 FP8 release v1.0.1), jax 0.10.1, libtpu 0.0.41
---

# WS32_2D: all 32 chips on every layer

## When to use
Latency-oriented decode (batch 1 to a few) of a model that needs the whole pod. Pipeline parallelism cannot cut
single-stream latency ([dead end](../dead-ends/pipeline-parallel-single-stream-decode.md)), and flat TP-32 is bound by
the count of tiny global reductions (75 MoE combines = 106.5 ms/token on the vLLM path).

## Recipe
- Native JAX/Pallas engine (`glm_tpu/`), mesh expert=8 x feature=4; routed experts owned by expert groups, dense math split
  on the feature axis; topology-local collectives.
- Routed experts stay FP8 bytes in HBM, decoded per tile in a grouped Pallas kernel that only touches owned slots
  (`kernels/fp8_grouped_matmul/kernel.py::fp8_routed_projection`); non-routed weights decoded once to resident bf16.
- Reject alternatives from measured per-layer costs before building (PP16 bounded at >= 245.6 ms from 1-layer timings).
- Later perf ladder: [GLM D1-D10](glm-decode-perf-ladder-d1-d10.md).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Gate D, 8K context | p50 130.4 ms/token (7.67 tok/s); peak HBM 26.4 GB/chip | reported | v4-64, 2026-08 | revolution spec §21.6, §22 ([private notes: glm-5.x], research archive of 2026-09-22) |
| PP8_LP4 vs WS32_2D on the same model, 2K context | 245.6 vs 122.6 ms/token (2.0x) | reported | same | same §22 table (line ~1899 of the revolution spec) |
| Decode vs context (WS32) | 2K 122.6 ms; 8K 130.4; 128K 143.7-145.5; 256K 162.6 ms p50 | reported | same | `ergo-private/notes/k1-glm-main.md` §B item 6 |
| Release GLM-5.3 FP8, 32K context | single chat 13.57 tok/s; 770 GSM8K 740/770 (96.1 %) at 13.50 tok/s; cold start 1,219.9 s; peak HBM 28.23 GB/chip; 4 concurrent chats 4.89-5.12 tok/s each | reported | v4-64, 2026-09 | [private notes: glm-5.x] `v1.0.1` |
| vLLM TP-32 path before rewrite | 3.3-3.5 tok/s | reported | v4-64, 2026-08-05 | `docs/20-low-throughput-deep-research-brief.md` ([private notes: glm-5.x]) |

## Pitfalls
- Each 128K run archived ~2.85 GB of evidence (8 XPlanes / 64 cores): budget evidence size before enabling traces.
- Eight concurrent 32K conversations OOM'd at decoder compile ([dead end](../dead-ends/eight-concurrent-32k-conversations-glm.md)).
- The rewrite took weeks and owner pivots; see [case study](../case-studies/glm-5.x.md).

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (greenfield row, release row); incidents 24, 26
- `ergo-private/notes/u1-glm-tpu-methodology.md` §1, §4, §6
