---
id: INC-coll-2026-10-03-fixed-per-step-overhead-copies-casts-tiny-ops
title: Milliseconds per decode step lost to hidden copies, whole-pool casts, stale padding and thousands of tiny ops
date: 2026-10-03 / open
project: qwen3.8-27b, mxu-numerics, deepseek-v4.1, deepseek-v4
tags: [symptom:slow, layer:compiler, layer:model-math, hw:v4, hw:v4-64, hw:v6e, stack:xla, stack:jax, stack:tpu-inference]
status: mitigated
---

# Fixed per-step overhead: hidden copies, casts, stale padding and tiny ops

## Context
Step breakdowns on several projects found time outside matmuls and collectives:
Qwen3.8-27B on v4-8 (vllm-tpu 0.30.0, 2026-10-03); mxu-numerics Llama forward on v6e (2026-10); DeepSeek-V4.1 on 24 v4 chips
(2026-10-26); DeepSeek-V4 on 32 v4 chips (2026-06).

## Symptom
[measured unless noted]
- Qwen: ~6,700 ops/step, ~5 ms at b1 in copies, small fusions, converts and 288+ collective-permutes; the GDN wrapper cast
  the WHOLE conv-state pool to f32 on entry (~1.5 ms/step, scales with pool size, not batch); XLA picked a transposed layout
  for the narrow rope table (`bf16[1M,64]`) and copied it every forward (0.253 ms/step in the trace; the `ROPE_CACHE_ROW_MAJOR=1` fix was adopted in the W8A16 server settings, but its gain
  was never measured alone, see [xla-012](../compiler-xla-compile/012-narrow-minor-dim-relayout-copies.md)).
- mxu-numerics: `lax.scan` over stacked layer weights materialised each layer's weight slice: ~3.73-3.77 ms per call, HBM-bound
  at ~1.36 TB/s (v6e).
- DSV4.1: ~22 ms of compute in ~11k tiny fusions (mHC Sinkhorn: 2,640 divide_reduce + 3,120 broadcast_add); padding slots
  kept stale positions, raising kernel trip count up to 8x (outputs identical) [reported, AUDIT item 12].
- DSV4: `fori_loop` blocked recompute 3.6x slower (232 vs 64 ms/step): loop overhead dominated small terms [reported].

## Root cause
XLA layout/copy decisions and wrapper code that scale with buffer size instead of active work, plus per-op overhead of
many tiny ops. None is visible without a per-op step breakdown.

## How it was attacked
- What worked: hlo_stats / XPlane classifier into {matmul, collectives, copies, small fusions, ...} with top signatures
  (`tests/perf/xplane_summary.py`, [private notes: mxu-numerics]); weight-streaming bandwidth vs roofline (1.12-1.16 TB/s).
- Dead ends: DSV4.1 explicit-add Sinkhorn and upstream Pallas mHC: same ITL, tokens differ.

## Fix
- Qwen: `--mamba-cache-dtype float32` makes the cast a no-op (with bucket 16: b1 21.9 -> 18.65 ms) [measured];
  `ROPE_CACHE_ROW_MAJOR=1` was adopted in the W8A16 settings, but its gain (~0.25 ms/step estimate) was never measured
  alone ([xla-012](../compiler-xla-compile/012-narrow-minor-dim-relayout-copies.md)); proper fix = alias the pool in place / gather active rows (not done).
- mxu/Ergo guidance: pass the whole stacked array to the kernel and select the layer by a prefetched index; gate
  "copy bytes/step ~= 0".
- DSV4.1: zero padding positions; a fused mHC kernel is open.

## Cost
Qwen: b1 21.9 -> 18.65 ms (-15 %) together with bucket 16 [measured]; mxu: ~3.7 ms per call [measured]. Others: unknown.

## Generalizable rule
Classify every decode step into matmul / collective / copy / small-op time before tuning. Gate on copy bytes per step
~= 0, no whole-pool casts, no per-step relayout of tables, and an op-count budget.

## Evidence
- [private notes: Qwen3.8-27B] §2-4
- [private notes: mxu-numerics] "Forward 'copies' audit"
- [private notes: deepseek-v4-port] §1; [private notes: deepseek-v4-port] item 12; [private notes: deepseek-v4-port] L586 (blocked recompute 232.37 vs 64.06 ms/step)
- `ergo-private/notes/h2-moe-qwen.md` §2; `ergo-private/notes/h3-mxu-misc.md` §B item 8; `ergo-private/notes/LESSONS.md` §5a items 8, 11, 12
- Related: [010](010-decode-token-bucket-padding-taxes-collectives.md), [018](018-host-sync-and-profiler-distort-timings.md)
