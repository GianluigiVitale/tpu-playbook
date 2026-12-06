---
id: INC-serve-2026-08-31-runner-pads-buckets-instrumentation-mismatch
title: Instrumentation declared "wrong shapes" ([8,32] with -1 rows, renumbered slots) because the real runner pads to buckets
date: 2026-08-31 / 2026-08-31
project: qwen-flash-v6e
tags: [symptom:parity-mismatch, layer:serving, layer:evaluation, hw:v6e, stack:vllm, stack:tpu-inference]
status: fixed
---

# The real runner pads requests to buckets; exact-shape schemas failed

## Context
qwen-flash-v6e: Qwen3.8-Flash-Next-FP8 on v6e-8 via vLLM + tpu-inference (TorchAX path), "selected-ID" acquisitions v3 and v6 that
captured internal tensors (history slots, selected ids) from the serving runner, 2026-08-31.

## Symptom
- v3: `history_slots` had shape `[8,32]` with all-`-1` padding rows where the declaration expected `[n_req, ...]`.
- v6: physical slot numbers were renumbered between repeats, so exact comparisons failed.

## Root cause
The vLLM/tpu-inference runner pads to request buckets (with `-1` sentinel rows) and reassigns physical cache slots between
runs. These were declaration errors in the instrumentation, not model errors.

## How it was attacked
- What worked: reading the runner's bucketing and slot assignment; comparing by logical request/position.
- Dead ends: treating the shape mismatch as a model/runner bug.

## Fix
Schemas admit padding rows and physical-slot renumbering; comparisons use logical content ([private commit]).

## Cost
Unknown in hours; part of the week-long qwen-flash-v6e stall ([proc-002](../process-agents-evaluation/002-evidence-bureaucracy-stalled-port.md)) [reported].

## Generalizable rule
Instrumentation of a serving runner must expect padded buckets, `-1` sentinel rows and physical-slot permutation; compare by
logical request and position, never by physical row or slot.

## Evidence
- [private notes: qwen-flash-v6e]
- `ergo-private/notes/playbook-src/qwen.md` §A14
- Related: [coll 010](../collectives-sharding-perf/010-decode-token-bucket-padding-taxes-collectives.md)
