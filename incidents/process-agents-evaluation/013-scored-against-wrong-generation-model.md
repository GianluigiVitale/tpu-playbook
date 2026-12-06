---
id: INC-proc-2026-06-03-wrong-generation-model
title: Hardware validation was scored against the wrong TPU generation's model
date: 2026-06-03 / 2026-10-11
project: mxu-numerics
tags: [symptom:wrong-output, layer:evaluation, hw:v5e, hw:v6e, stack:jax]
status: fixed
---

# Hardware validation was scored against the wrong TPU generation's model

## Context
[private notes: mxu-numerics]: an MXU numerics emulator validated against real hardware outputs on v5e
(commit `9889c62`, 2026-06-03).

## Symptom
A bit-exact "roll-off" beyond K=128 (K=192 0.39, K=256 0.33, K=4096 0.17) was attributed to an unresolved micro-rule of
the hardware and went into tables.

## Root cause
The scorer's K>128 path was the v6e col16 model, so v5e hardware was scored against a v6e model (a wrong-generation
placebo). Confirmed by a per-generation own-model vs placebo split.

## How it was attacked
- What worked: an independent re-implementation (`xhalf_check.py`) and an own-generation vs wrong-generation table.
- Dead ends: searching for a hardware micro-rule to explain the roll-off.

## Fix
[private notes: mxu-numerics] from [private notes: mxu-numerics]. The paper plan requires
every generation-labelled number to trace to a file whose meta `device_kind` matches.

## Cost
A wrong table entry and a false hypothesis in the June draft [reported]; hours unknown.

## Generalizable rule
Every emulator, model or reference names the hardware generation it was fitted on, asserts it at run time against
`device_kind`, and is reported next to a wrong-generation placebo.

## Evidence
- [private notes: mxu-numerics] E5; [private notes: mxu-numerics] §8
- `ergo-private/notes/playbook-src/mxu.md` §17; `playbook-src/ops-infra.md` §33; `ergo-private/notes/k5-mxu.md` §3 item 7
- Related: [011](011-comparator-analysis-bugs-flipped-claims.md), [../numerics-parity/](../numerics-parity/)
