---
id: INC-coll-2026-08-03-tp32-decode-bound-by-tiny-global-combines
title: Single-stream decode stuck at ~3.4 tok/s on 32 chips; the time went to 75 tiny 32-chip MoE combines per token
date: 2026-08-03 / 2026-09-05
project: glm-5.x
tags: [symptom:slow, layer:collectives, layer:sharding, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# Single-stream decode stuck at ~3.4 tok/s on 32 chips; the time went to 75 tiny 32-chip MoE combines per token

## Context
GLM-5.2-FP8 (753B, 78 layers, 256 routed experts top-8) on v4-64 `YOUR_TPU_NAME` (32 chips, 8 hosts), vLLM LKG `a30addc7`
plus the `tpu-inference` fork, TP-32 over all chips, Ray compiled DAG, jax 0.10.1, libtpu 0.0.41. Goal: single-chat decode speed.

## Symptom
3.3-3.5 tok/s even after accepted optimizations (390.9 -> 287.7 ms/token, +35.9 % device rate) [reported]. 161 ms/token was
collectives [reported]. Published 30-50 tok/s numbers for similar models looked like an engineering gap; they turned out
not to be like-for-like.

## Root cause
75 sequential MoE output combines per token, each an all-reduce of only `bf16[2,6144]` across all 32 chips:
~1.42 ms each, 106.5 ms/token, an effective ~0.02 GB/s [reported]. The step is bound by the COUNT of tiny global
reductions (latency), not by bytes. A v4-64 is distributed memory, not one coherent 1 TiB device (primary-source audit, Pope et al.).

## How it was attacked
- What worked: per-op XPlane breakdown of the decode step; a primary-source audit of what other engines measured;
  then a spec-first rewrite with a topology-first mesh.
- Dead ends: MoE all-gather replacement for the combine: exact HLO change but 290.76 ms/token, a device regression
  (RESEARCH_LOG 2026-08-05 04:36). Live-row psum: see [007](007-profiler-name-illusion-fewer-allreduce-events.md).
  MoE compute-row narrowing helped (390.9 -> 280.6 ms/token) but stayed collective-bound.

## Fix
Greenfield native JAX/Pallas engine with mesh expert=8 x feature=4 (WS32_2D), every per-layer collective on one mesh
axis (feature psum of gate/up partials, expert psum of the weighted sum; 2 collectives + 2 kernel launches per MoE
layer). Contract reset at glm-tpu `36c020ae` (2026-08-05). Result: 8K Gate D p50 130.4 ms/token = 7.67 tok/s [measured];
later the 32K release reached 13.5-14.3 tok/s (GLM-5.3, `v1.0.x`) [reported]. Same model through vLLM+Ray stayed ~3.3 tok/s.

## Cost
About one month of the vLLM path (2026-07 to 2026-08-05) before the rewrite decision [estimate]; the rewrite itself
took 2026-08-05 to 2026-09-22 [reported].

## Generalizable rule
For single-stream decode on a multi-host pod, (collectives per token) x (latency per collective) is the floor. Design
the mesh so per-layer collectives stay inside one axis/subgroup and count them per layer before writing kernels.

## Evidence
- [private notes: glm-5.x]
- [private notes: glm-5.x] (greenfield: reset topology-first project contract)
- [private notes: glm-5.x] (main)
- `ergo-private/notes/playbook-src/glm.md` §24; `ergo-private/notes/u2-other-repos.md` §3, §7 item 4;
  `ergo-private/notes/u1-glm-tpu-methodology.md` §4, §6
- Related: [002](002-dcn-psum-latency-floor-caps-decode.md), [003](003-collective-latency-estimate-3x-optimistic.md),
  [004](004-pipeline-parallel-pp8-2x-slower-single-stream.md), [008](008-hundreds-of-tiny-same-axis-psums-per-token.md),
  `case-studies/glm-5.x.md`
