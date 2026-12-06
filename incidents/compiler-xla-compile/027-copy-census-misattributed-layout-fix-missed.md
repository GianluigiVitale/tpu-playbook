---
id: INC-xla-2026-12-04-copy-census-misattributed-layout-fix
title: A layout fix aimed at 186 KV-ring "copies" in decode_b16 was bitwise-correct and 1 % faster at b1 but left the census at exactly 186: the copies were transposes of the lane-gather output, not the dot operand
date: 2026-12-04 / 2026-12-04 (fix NO-GO; real source located, not yet removed)
project: amazon-ergo
tags: [symptom:slow, layer:compiler, layer:evaluation, hw:v4-64, stack:xla, stack:jax]
status: open
---

# Copy census misattributed: the layout fix targeted the wrong value

## Context
Ergo 1.1T on v4-64 (jax 0.11.2, libtpu 0.0.48.1). The `kv_copy` HLO admission check (`hlo_checks.py`, rejects copies
and transposes of weight / cache buffers in the decode loop) listed ~186 transposes of the local KV ring in the
`decode_b16` program; the step is collective-bound, so per-step copies are one of the few levers left
([coll-020](../collectives-sharding-perf/020-fixed-per-step-overhead-copies-casts-tiny-ops.md)).

## Symptom
Hypothesis H1: XLA relayouts K for the Q.K score dot. Fix `kernels.local_ring_k_lhs` (default OFF): K as the dot's LHS,
behind an optimization barrier so XLA keeps the operand order. Run kv1l-20261204-200738-r4 (main @ 7003ccc):
- variant_parity PASS (bitwise);
- b1 slope 18.331 vs 18.514 / 18.560 ms/step (-0.99 % vs the faster production arm, margin 0.5 %); b16 neutral
  (46.405 vs 46.232 / 46.401) [measured];
- census: variant **186** = production **186** (loop 90 + loop/fused 96); the pre-registered census criterion failed ->
  NO-GO, flag stays OFF.

## Root cause
The copies were never the dot operand. The census row form (read post-run) shows:
```
transpose bf16[16,512,128]{2,1,0:T(8,128)(2,1)} @loop fused [jit(_take)/gather] <- gather ... -> reshape
```
transposes of the **lane-gather output** (`jnp.take` over lanes) feeding a reshape. H1 was designed from the copy
count and shape alone; the enclosing computation, fusion membership, `op_name` and consumer were not recorded before
the fix was built. The exact-count match (186 = 186) made the refutation unambiguous.

## How it was attacked
- Worked: a census readout that records, for each copy, `where` (entry vs while-loop body: loop rows cost per step,
  entry rows only per call), fusion membership (`loop` vs `loop/fused`), the JAX `op_name` tail, the producing op
  (parameter / get-tuple-element = the ring itself; gather / fusion = a gathered copy) and the consumer (score dot =
  K, P.V dot = V), plus the physical layout vs the native one (`ergo-private` (private history 2c5cc37), ring_layout_census).
- Pitfalls found on the way: an exact-shape copy match misses permuted-shape relayouts and relayouts folded into
  fusions (the review widened the criterion to count materialized and in-fusion non-native ring values); counts
  divided by the layer count mislead (K and V copies share a shape; a while-loop boundary relayout appears twice per
  call); the admission error message lists at most 10 offending copies (`"; ".join(bad[:10])`), so its text is not a
  count.
- Dead end: K-as-LHS dot behind an optimization barrier (this incident). Follow-up kvt2 (`kv_take_fast`, reads the
  ring in place): removes the 96 b16 KV gathers but is not bitwise at b16 under current defaults, so still NO-GO; its
  config did not emit the layout census, so whether it removes the 186 transposes is open.

## Fix
None adopted. The flag stays OFF; the next lever targets the take/gather -> reshape path, not the dot.

## Cost
One pod A/B run plus the flag's implementation and review [reported]; the 1 % b1 gain could not be taken because the
pre-registered census criterion failed.

## Generalizable rule
Before designing a layout fix for HLO copies, record for each copy its enclosing computation (entry vs loop body),
fusion membership, metadata `op_name`, producer and consumer, and its physical layout; design from those fields, not
from count and shape. Census by layout property, not exact shape, and never read a count from a truncated error list.

## Evidence
- `ergo-private/notes/kv1-layout-handover.md` "What the census forms decide next", "RESULT kv1l-20261204-200738-r4",
  kvt2 pre-registration and result
- `ergo-private/notes/r1-tpu-results.md` rows "KV1 local_ring_k_lhs A/B", "kv_take_fast census diagnostic (kvt2)"
- `ergo-private` (private history 6143d7e) (flag + census readout), 2c5cc37 (review fixes), 16c6243 (result recorded);
  `ergo_tpu/runtime/hlo_checks.py:199` (message truncation)
- Related: [xla-012](012-narrow-minor-dim-relayout-copies.md), [xla-011](011-xla-kv-cache-copy-compile-time-oom.md),
  [coll-020](../collectives-sharding-perf/020-fixed-per-step-overhead-copies-casts-tiny-ops.md),
  [coll-007](../collectives-sharding-perf/007-profiler-name-illusion-fewer-allreduce-events.md),
  [TOOL-ergo-compile-hlo](../../toolbox/compile-hlo.md#tool-ergo-compile-hlo-ergo-aot-compile-with-memory-and-hlo-admission-production)
