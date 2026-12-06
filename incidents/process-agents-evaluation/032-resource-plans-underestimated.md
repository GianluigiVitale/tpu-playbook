---
id: INC-proc-2026-10-25-resource-plans-underestimated
title: Unpiloted memory and chip-hour plans were about 2x too low
date: 2026-10-25 (first seen, DSV4.1) / open as a class
project: deepseek-v4.1, other (co-tenant project)
tags: [symptom:oom-hbm, symptom:slow, layer:agent-workflow, layer:evaluation, hw:v4-64, stack:jax, stack:torch-xla]
status: mitigated
---

# Unpiloted memory and chip-hour plans were about 2x too low

## Context
Planning documents written by agents before a measured pilot: per-chip HBM for dense weights (DSV4.1 on v4) and
chip-hours for a multi-chip job on the shared v4-64 pod (another project).

## Symptom
- DSV4.1 P0 plan: dense weights 1.7 to 3.4 GiB per chip. P1 measured 5.92 GiB [reported].
- A multi-chip job on the shared pod: measured chip-hours about 2x or more above its plan [reported].

## Root cause
Estimates under-counted dense or replicated weights and overheads, and were used before a pilot. Confirmed by the
measurements above.

## How it was attacked
- What worked: decisions from measurement, not plan (DSV4.1 memory decision D1 came from P1 numbers); a calibration
  pilot.
- Dead ends: none recorded.

## Fix
Window requests to the owner use pilot-measured chip-hours, or 2x the estimate until a pilot exists. Memory plans are
checked with a one-layer `memory_analysis` before committing to a layout.

## Cost
Unknown beyond the deltas above.

## Generalizable rule
Treat any unpiloted memory or chip-hour plan as about 2x optimistic; run a small pilot and size requests from it.

## Evidence
- [private notes: deepseek-v4-port]; `ergo-private/notes/k3-deepseek.md` §1.2
- [private notes: co-tenant project]; `ergo-private/notes/LESSONS.md` §8 #73; `ergo-private/notes/METHODOLOGY.md` §4
- Related: [019](019-source-read-claims-treated-as-facts.md), [../loading-checkpoints-memory/](../loading-checkpoints-memory/)
