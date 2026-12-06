---
id: INC-xla-2026-07-11-128k-program-compile-stall-hours
title: XLA compile of the sparse 128K step program ran single-threaded for 3.7 h with no end in sight
date: 2026-07-11 / 2026-07-11 (killed; program shrunk by head-split)
project: glm-5.x
tags: [symptom:compile-timeout, symptom:hang, layer:compiler, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# XLA compile of the sparse 128K step program ran single-threaded for 3.7 h with no end in sight

## Context
GLM-5.2-FP8 sparse DSA 128K smoke (take-3 and take-4), dcp=4, chunk 1024, v4-64 (vLLM + tpu-inference fork),
jax 0.10.1, libtpu 0.0.41. 2026-07-11.

## Symptom
The w-1 compile worker burned CPU single-threaded on the sparse 128K / chunk-1024 `jit_step`: 2h+ at 14:45, 223
CPU-minutes at 100% by 15:50, vs ~45 min for every earlier program including the dense 128K gate. Take-3 had been killed
earlier during w-0 disk pressure, possibly prematurely, because the driver log was quiet.

## Root cause
Super-linear compile of a very large per-shard program; the exploding pass was not identified (suspected: the
candidate-arena / masked-prefill structures at 128 chunks) [unknown, suspicion only]. The head-split change (shrinking the
per-shard program) was chosen partly to address it.

## How it was attacked
- What worked: a pre-armed decision rule in the watcher (summary -> decide; error -> diagnose; compile idle without
  output -> hung; total compile > ~3h -> pivot); using the compile worker's CPU time growth (`/proc/<pid>/stat` utime /
  TIME+) as the stall discriminator, not log silence.
- Dead ends: waiting on log output.

## Fix
Take-4 killed at 3.7 h by the rule; pivot to the head-split perf stage (`GLM_DSA_DCP_HEADSPLIT`). With head-split at dcp=4
the 128K smoke later ran (needles exact; prefill became the next wall). Head-split was later dropped from the gate
config because of a mislowering ([019](019-headsplit-shard-map-mislowering.md)); the final 128K gate ran segment
attend with headsplit off. Whether the compile time itself became normal is
not recorded in the sources read (unknown).

## Cost
~3.7 h of compile on the pod plus the earlier killed take-3 [reported].

## Generalizable rule
Arm a compile-time budget before launching a new large program, and judge compile progress by compiler CPU time, not
by log silence. A compile that is much slower than its siblings is itself evidence the program is too big.

## Evidence
- RESEARCH_LOG [private notes: glm-5.x], entries 2026-07-11 14:45, 15:50, 23:55
- `notes/h1-glm-family.md` item 22; `notes/LESSONS.md` 3.14
- Related: [015](015-sparse-prefill-chunk-compile-hbm-oom.md), [017](017-unrolled-layer-program-compile-blowup.md),
  [019](019-headsplit-shard-map-mislowering.md)
