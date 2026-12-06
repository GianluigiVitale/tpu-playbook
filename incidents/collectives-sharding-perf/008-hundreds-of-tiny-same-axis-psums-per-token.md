---
id: INC-coll-2026-09-19-hundreds-of-tiny-same-axis-psums-per-token
title: Collectives were 52 % of the device decode step even on a topology-local mesh; hundreds of tiny psums per token
date: 2026-09-19 / 2026-09-20
project: glm-5.x
tags: [symptom:slow, layer:collectives, hw:v4-64, stack:jax, stack:xla]
status: fixed
---

# Collectives were 52 % of the device decode step: hundreds of tiny psums per token

## Context
GLM-5.2 FP8 native engine (WS32_2D, expert=8 x feature=4) on v4-64, perf campaign 2026-09-19/20, after D1 (grouped
routed experts) and D8 (resident bf16 non-routed weights). jax 0.10.1, libtpu 0.0.41.

## Symptom
Collectives were 35.4 of a 70.3 ms device step (52 %) [measured], although each collective stayed on one mesh axis.

## Root cause
Count, not bytes: per-call-site table (count x shape x us) found 157 RMSNorm `f32[1,1]` psums = 1.8-2.4 ms; a router-logit
all-reduce called 75 times = 2 ms; 8 separate conditional gate/up feature psums per layer; the per-expert MoE form used
10 collectives + up to 27 kernel launches per layer [measured]. Each small collective pays the full latency and
serializes its neighbours.

## How it was attacked
- What worked: collective breakdown by call site from XPlane; an op census (`tools/perf_op_census.py`, 1,341 -> 741
  psums/step); slope microbench (`tools/perf_tpu_microbench.py`) for per-layer costs.
- Dead ends: fused feature reductions (Q-a / KV-a / WK / head in ONE collective): bitwise on CPU but 0 matching tokens on TPU
  and slower (~122 vs 64 ms) [reported; the source notes the 64 ms comparator was later found bug-affected, so this is not an equal-output comparison]; CPU bitwise equality did not transfer for restructured collectives.

## Fix
- Stack same-axis reductions of one layer into one psum: 8 gate/up psums -> one `[9,2,2048]` psum (2.0 -> 1.0 ms) [measured].
- Grouped MoE: 10 collectives + up to 27 launches -> 2 collectives + 2 routed kernel launches per layer (u1 §6; the LHF D1 row counts 27 launches/10 collectives/8 conds -> 4/2/0), saved 13.6 ms (-11.3 %), ~2x the isolated estimate
  (75 x 0.08 ms) because removed ops stop serializing neighbours [measured].
- Pack flags/health into an existing exchange.
Tools evidence: [private notes: glm-5.x], 2026-09-20.

## Cost
unknown.

## Generalizable rule
Budget collectives per layer by count; pack every small same-axis reduction of a layer into one stacked psum, and
measure removals in the full step (gains can be ~2x the isolated estimate). Validate restructured collectives on TPU,
not on CPU.

## Evidence
- [private notes: glm-5.x] §6
- [private notes: glm-5.x]; [private notes: glm-5.x] "Fused feature reductions"
- [private notes: glm-5.x], `tools/perf_op_census.py @ 9dedce4b`
- `ergo-private/notes/h1-glm-family.md` §A items 3, 5; `ergo-private/notes/LESSONS.md` §5a items 3-4, §5b; `ergo-private/notes/u1-glm-tpu-methodology.md` §6
- Related: [001](001-tp32-decode-bound-by-tiny-global-combines.md), [007](007-profiler-name-illusion-fewer-allreduce-events.md), [009](009-moe-combine-psum-is-straggler-wait.md)
