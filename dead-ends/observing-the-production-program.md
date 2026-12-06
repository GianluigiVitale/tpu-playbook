---
id: DE-observing-the-production-program
title: Capturing internal state of the production program with debug callbacks, hidden callbacks, layer instrumentation or interpreter/barrier arms
date: 2026-07-19 (GLM arms); 2026-08 (GLM DB551); 2026-08-29 (qwen-flash-v6e); 2026-09 (GLM MTP R1)
projects: [glm-5.x, qwen-flash-v6e, amazon-ergo]
tags: [layer:compiler, layer:evaluation, hw:v4-64, hw:v6e, stack:jax, stack:xla, stack:pallas]
verdict: dead as root-cause evidence for the production executable
---

# Observing the production program from inside

## The idea
Add `jax.debug.callback`, a hidden callback, per-layer instrumentation, a Pallas-interpreter decode arm or a gather
barrier to see intermediate tensors of the failing run.

## What was tried
| attempt | outcome | label |
|---|---|---|
| `jax.debug.callback` in the backbone (qwen-flash-v6e A6) | changed XLA fusion; the instrumented run was not the run being debugged | reported |
| Hidden callback to capture state (GLM DB551) | changed the executable class; permanently rejected | reported |
| Layer instrumentation in MTP R1 (GLM) | changed hidden outputs itself; no root cause claimable | reported |
| Pallas interpreter decode arm at production shape (GLM) | init OOM or SIGSEGV: the interpreter cannot trace that shape | reported |
| Gather-barrier arm (GLM) | forced a ~29 GB/chip cache-slice copy | reported |
| Gate-only checksum probe programs, decode b16 (Ergo mxfp8_probe, 2026-12-04) | the rs1 divergence of the plain program was absent inside the probe programs (extra outputs change compilation); the one differing checksum was dead-slot padding (same in the identity control) | measured |
| HLO dump with compile cache on (qwen-flash-v6e A7) | dump had no backbone (cache hit); tpu-inference also rewrites `XLA_FLAGS` | reported |

## Why it failed
Observation changes the compiled program (fusion, buffer assignment, executable class), so the bug can move or vanish.

## Cost
Hours to days per attempt across both projects. [reported]

## Revisit only if
Never as evidence about the production executable. Instead: one post-run device-to-host copy of device buffers, banked
dumps analysed offline ([proven](../proven-paths/determinism-pair-and-offline-dumps.md)), and always compare the
instrumented run's program fingerprint and tokens with the plain run. Capture HLO with the compile cache off.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incident 28; "Dead ends" (interpreter / gather-barrier arms, hidden callback)
- `ergo-private/notes/mxfp8-rs1-handover.md` CORRECTION; [num-022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md)
- `ergo-private/notes/playbook-src/qwen.md` incidents A6, A7; `ergo-private/notes/LESSONS.md` §6 item 13
