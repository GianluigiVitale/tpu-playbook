---
id: INC-xla-2026-06-14-jit-trace-host-read-tracer-error
title: TracerArrayConversionError when the model's paged forward read metadata on the host under the runner's jit
date: 2026-06-14 / 2026-06-14
project: deepseek-v4
tags: [symptom:crash, layer:compiler, layer:model-math, hw:v4, stack:jax, stack:vllm, stack:tpu-inference]
status: fixed
---

# TracerArrayConversionError when the model's paged forward read metadata on the host under the runner's jit

## Context
DeepSeek-V4-Flash production runner integration (vLLM + tpu-inference fork), jax 0.10.1. The model code had been
validated eagerly in parity harnesses. 2026-06-14.

## Symptom
```
TracerArrayConversionError int32[20]
```

## Root cause
`_paged_forward` used `np.asarray(jax.device_get(query_start_loc))` and a Python per-request loop. Under the runner's jit
the metadata is traced, so it cannot be converted to a host array.

## How it was attacked
- What worked: rewriting the step as one data-independent program over the padded flat batch.
- Dead ends: none recorded.

## Fix
Run the validated core once over the padded flat batch with a block-diagonal causal + sliding mask built by
`jnp.searchsorted` (`_ragged_block_mask`); the eager per-request loops stay only in parity harnesses. Ragged-mask parity
max_abs 7e-9 [measured] ([private commit]).

## Cost
unknown (within one session) [estimate].

## Generalizable rule
Write model code for the jitted runner from day one: no host reads of metadata, no data-dependent Python loops; ragged
batches become segment masks.

## Evidence
- [private notes: deepseek-v4-port] 2026-06-14 (pm)
- `notes/playbook-src/deepseek.md` §13
- Related: [001](001-serving-live-compile-launch-id-halt.md)
