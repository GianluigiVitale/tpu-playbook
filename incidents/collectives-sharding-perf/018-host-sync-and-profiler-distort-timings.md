---
id: INC-coll-2026-10-12-host-sync-and-profiler-distort-timings
title: Wall-clock timing said a kernel cost 1.1x; device time said 2.3-5.7x. Host sync and the profiler distort small costs
date: 2026-10-12 / 2026-10-12
project: mxu-numerics, qwen3.8-27b, glm-5.x, deepseek-v4
tags: [symptom:slow, layer:evaluation, layer:runtime, hw:v4, hw:v5e, hw:v6e, stack:jax, stack:pallas, stack:xla]
status: fixed
---

# Host sync and the profiler distort small-kernel and inter-step timings

## Context
Four measurement traps, same root cause (fixed host costs mixed into what is meant to be device cost):
1. mxu-numerics: pin-cost of Pallas order-pinned matmuls vs XLA dot on v4 / v5e / v6e, 2026-10-11/12.
2. Qwen3.8-27B: decode-step profiling on v4-8, 2026-10.
3. GLM native engine: one-program microbenchmarks of layer bodies on v4-64, 2026-09.
4. DeepSeek-V4: decode throughput including prefill and compile, 2026-06-17.

## Symptom
1. Host timing around a synced call: total cost 1.11x (v6e median), 1.10x (v4). Device time (round 3): v6e 2.30x at
   compute-bound shapes and 5.7x at M <= 64; v4 2.83x [measured].
2. The profiler inflated the inter-step gap 0.73 -> 4.24 ms at b1 [reported].
3. A one-body program carries a ~0.35 ms host-dispatch floor [measured].
4. Per-token time contaminated by prefill and compile.

## Root cause
~138 us of fixed host sync per call (`block_until_ready`) dominates small kernels; profilers add host-side gaps; one
dispatch floor per program hides per-body cost.

## How it was attacked
- What worked: profiler device time per op; slope methods that cancel fixed costs:
  GLM runs the body n=1 and n=17 times in ONE program, per-body = difference/16 (fleet spread < 1 % across 8 ranks);
  DSV4 `step = (T(N2)-T(N1))/(N2-N1)` with N1=8, N2=72, min of 3; `coll_chain` uses (t(L=40)-t(L=1))/39.
- Dead ends: wall clock around a synced call.

## Fix
Report profiler device time, with host and pipelined numbers next to it; derive host overhead as TPOT minus device
step, never from a trace; headline tok/s profiler-free, slowest host, excluding the first token, >= 2 repeats.

## Cost
Would have understated the pinning cost ~2-5x [measured ratio].

## Generalizable rule
Measure kernel and collective cost with profiler device time or a slope inside one program; never with wall clock
around a synced call, and never read host overhead off a profiled run.

## Evidence
- [private notes: mxu-numerics] 2026-10-12 round-3 results; [private notes: mxu-numerics]
- [private notes: Qwen3.8-27B] (W8A16 section)
- [private notes: glm-5.x]
- [private notes: deepseek-v4-port] L1613-1675
- `ergo-private/notes/playbook-src/mxu.md` §29; `ergo-private/notes/k4-qwen.md` §1c; `ergo-private/notes/h1-glm-family.md` §A item 1; `ergo-private/notes/LESSONS.md` §6 item 16
- Related: [005](005-host-overhead-dominates-decode-step.md), [017](017-synthetic-weight-timings-invalid.md), `case-studies/mxu-numerics.md`
