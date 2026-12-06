---
id: INC-xla-2026-07-11-headsplit-shard-map-mislowering
title: Head-sharded shard_map around the segment attend gave pred=None on v4 at dcp=2 while CPU was bit-exact
date: 2026-07-11 / 2026-07-12 (headsplit dropped from the gate config)
project: glm-5.x
tags: [symptom:wrong-output, symptom:parity-mismatch, layer:compiler, layer:sharding, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# Head-sharded shard_map around the segment attend gave pred=None on v4 at dcp=2 while CPU was bit-exact

## Context
GLM-5.2-FP8 sparse DSA prefill on v4-64 with DCP, `GLM_DSA_DCP_HEADSPLIT=1` (head-shards the two attend shard_map bodies,
landed [fork commit]), jax 0.10.1. 2026-07-11/12. The "third pageloop-family defect".

## Symptom
- Headsplit A/B at dcp=2: 0/3 needles, `pred=None`; at dcp=4 (H_local=8) needles were exact.
- At 128K with DCP=4, segment attend + headsplit (12 July 08:00): request 1 exact, later requests `pred=None`; changing TBLOCK changed behavior on metal
  but was bitwise invariant on CPU (59/59).

## Root cause
The shard_map head-split specs wrapping the segment attend's `lax.map`/flat gather mislowered on v4 at that shape; which
request failed depended on layout. The kernel itself was exonerated at H=4 and H=8 by single-chip units; the fault is the
GSPMD composition at that shape. The exact compiler mechanism is unknown.

## How it was attacked
- What worked: a one-variable A/B on metal (headsplit on vs off); single-chip kernel units at H=4 and H=8.
- Dead ends: CPU equivalence (bit-exact) could not see it.

## Fix
Drop headsplit for the gate. It cost nothing under segment attend (3228 s vs 3225 s per needle). Gate config: dcp=4,
segment, headsplit off, flat scatter. A refusal for the failing shape was planned ("refusal to be added").

## Cost
Part of a ~1 day of A/B runs [estimate].

## Generalizable rule
When an optimization composes with another sharding trick, A/B each one alone on metal; CPU equivalence does not cover
TPU lowering of shard_map/GSPMD compositions.

## Evidence
- [private notes: glm-5.x] (headsplit dcp=2 A/B failed), `@ b0afe0b5` (TBLOCK behavior-changing on metal)
- RESEARCH_LOG ([private notes: glm-5.x]) 2026-07-11 21:10, 23:55; 2026-07-12 08:00, 12:40, 14:00
- `notes/playbook-src/glm.md` §6 and dead ends
- Related: [018](018-pageloop-masked-rmw-scatter-mislowering.md), [016](016-128k-program-compile-stall-hours.md)
