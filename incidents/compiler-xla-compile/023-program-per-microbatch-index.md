---
id: INC-xla-2026-11-12-program-per-microbatch-index
title: One compiled XLA program per micro-batch index filled chip memory at about a hundred programs
date: 2026-11-12 / unknown
project: other
tags: [symptom:oom-hbm, symptom:recompile, layer:compiler, hw:v4, stack:torch-xla, stack:xla, symptom:crash, symptom:slow, layer:runtime, hw:v4-64]
status: open
---

# One compiled XLA program per micro-batch index filled chip memory at about a hundred programs

## Context
A torch_xla training step on one v4 chip (~32 GiB HBM), torch_xla 2.8.

## Symptom
Runs with on the order of a hundred micro-batches per step die with `RESOURCE_EXHAUSTED` during the first step or the
first eval. Compile time also grows linearly with the number of micro-batches (tens of minutes at tens of programs)
[reported].

## Root cause
The step takes the micro-batch as `xs[i]` with `i` a Python integer. The index is a graph constant, so torch_xla
compiles and loads one program per micro-batch index. Each loaded program takes on the order of 100 MiB of device memory, so
beyond about a hundred programs the step no longer fits next to its working set. Confirmed from the program-load byte counts in the
libtpu INFO log.

## How it was attacked
- What worked: reading program-load sizes in the libtpu INFO log; counting programs vs micro-batches.
- Dead ends: config-only changes (none exists).

## Fix
None applied. Rule of thumb: count programs x per-program size against free HBM, and budget compile time per
program. Smallest proposed change: pass each micro-batch as its own tensor, or index with a device tensor, so one
program serves all.

## Cost
Several failed runs; a large share of the chip-hours went to compiles [reported].

## Generalizable rule
Never index with a Python integer inside a compiled step when the index varies: it becomes a constant and multiplies
programs. Keep the number of distinct compiled programs bounded and count them (and their HBM) before scaling a loop.

## Evidence
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- Related: [load 023](../loading-checkpoints-memory/023-torch-xla-bridge-retains-first-call-inputs.md), [001](001-serving-live-compile-launch-id-halt.md)
