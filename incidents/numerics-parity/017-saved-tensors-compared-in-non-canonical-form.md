---
id: INC-num-2026-08-29-saved-tensors-compared-in-non-canonical-form
title: Correct runs failed parity because compared artifacts were not canonical (transposed non-C-contiguous tensors in safetensors, physical slot ids across repeats)
date: 2026-08-29 / 2026-08-31
project: qwen-flash-v6e
tags: [symptom:parity-mismatch, layer:evaluation, hw:v6e, stack:jax, stack:tpu-inference]
status: fixed
---

# Compare canonical values, not storage layout or allocator identity

## Context
qwen-flash-v6e Gated Residual fresh confirmation and curator checks on v6e-8 (TorchAX path of tpu-inference `de4362d`),
2026-08-29..31.

## Symptom
- 24 persisted tensors recomputed exactly, but all 8 combine-module injection tensors were non-exact, with a
  transpose-flatten signature.
- A curator failed a correct run because physical slot ids differed between repetitions (64..68 vs 16..20).

## Root cause
- Host copies of device arrays were written to safetensors without being materialized in C order.
- The validator compared allocator identity (physical slots) instead of the relational lifecycle (each decode reads its
  own prefill slots).

## How it was attacked
- What worked: recomputing the persisted tensors offline and spotting the transpose signature; reviewing the curator's
  comparison keys.
- Dead ends: none recorded.

## Fix
`qwen_flash/artifact_io.py`: force C-order host copies (`np.ascontiguousarray`), assert C-contiguity, reload every written
key after the write (`tests/test_artifact_io.py`; [private commits], 2026-08-29). The curator admits physical-slot
renumbering and compares slot lifecycles per repetition ([private commit], 2026-08-31).

## Cost
unknown (part of a day) [estimate].

## Generalizable rule
When saving device arrays for comparison, write C-contiguous copies and verify by reloading; compare by logical
request/position and canonicalized mappings, never by physical row, slot or memory layout.

## Evidence
- [private notes: qwen-flash-v6e] ~L8397-8401 (slots 64..68 vs 16..20)
- `ergo-private/notes/playbook-src/qwen.md` A12; `ergo-private/notes/k4-qwen.md` §2b item 6
- Related: [../serving-api-engine/023-runner-pads-buckets-instrumentation-mismatch.md](../serving-api-engine/023-runner-pads-buckets-instrumentation-mismatch.md), [proc 006](../process-agents-evaluation/006-fail-open-gates.md)
