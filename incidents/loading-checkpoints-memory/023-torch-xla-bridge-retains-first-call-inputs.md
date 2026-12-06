---
id: INC-load-2026-11-11-torch-xla-bridge-retains-first-call-inputs
title: RESOURCE_EXHAUSTED on HBM0 although live tensors are small; chip memory climbs by one KV cache per new shape (torch_xla)
date: 2026-11-11 / 2026-11-11
project: other
tags: [symptom:oom-hbm, symptom:crash, layer:runtime, layer:compiler, hw:v4-64, stack:torch-xla, stack:xla, hw:v4, hw:cpu]
status: fixed
---

# RESOURCE_EXHAUSTED on HBM0 although live tensors are small (torch_xla)

## Context
KV-cache decode with `torch.compile` through the torch_xla dynamo bridge on one v4 chip, torch 2.8 / torch_xla 2.8 /
libtpu 0.0.17, Python 3.10.

## Symptom
```
RESOURCE_EXHAUSTED ... HBM0
```
After one top-bucket check the chip held about four times the weights: the weights plus the first-call inputs of three
graphs; a few more shape buckets would fill the chip [measured in the source]. After the fix a slower creep remained: a
small amount per group of work, only in groups with new XLA compiles.

## Root cause
The torch_xla dynamo bridge keeps references to the real input tensors of the FIRST call of each compiled graph
(`xla_model.xla_args`, `SpecialReturnHandler.trace_inputs`). For a decode graph those inputs include a whole KV cache, so
every (shape bucket, graph kind) pins one cache for the life of the process. Confirmed on CPU-XLA with a tiny model:
9 of 9 first-call caches stay alive without the fix, 0 with it. Residual creep: each compiled executable leaves memory
on the chip; a fresh process returns to the after-load level.

## How it was attacked
- What worked: log chip memory in use after each new shape; reproduce on CPU-XLA; correlate the residual creep with
  compile events (groups without compiles rose by 0).
- Dead ends: none recorded.

## Fix
Drop the two bridge references after compile; fallback `torch._dynamo.reset()` (~10 s retrace per graph). For the
creep: a light supervisor that never opens the chip runs the work in child processes and restarts at a group boundary
past a memory budget; outputs byte-equal to the single-process build.

## Cost
~0.1 chip-h of recompiles per restart without a persistent compile cache [reported]; diagnosis time unknown.

## Generalizable rule
Under torch_xla, log HBM in use after each new shape: if it climbs by one input set per shape, release the bridge
references or recycle the process. Keep long jobs restartable in child processes so a memory budget can trigger a clean
restart, and count loaded executables in the memory budget.

## Evidence
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- Related: [022](022-engine-hbm-not-released-within-process.md), [xla 023](../compiler-xla-compile/023-program-per-microbatch-index.md), [xla 021](../compiler-xla-compile/021-torch-xla-program-reuse-wrong-wiring.md), [serve 018](../serving-api-engine/018-sampler-rng-depends-on-batch-rows.md)
