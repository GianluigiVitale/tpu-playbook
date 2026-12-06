---
id: INC-xla-2026-07-11-sparse-prefill-chunk-compile-hbm-oom
title: CompileTimeHbmOom for sparse prefill chunk 2048 at >=64K context
date: 2026-07-11 / 2026-07-11 (mitigated by chunk 1024)
project: glm-5.x
tags: [symptom:oom-hbm, layer:compiler, layer:model-math, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# CompileTimeHbmOom for sparse prefill chunk 2048 at >=64K context

## Context
GLM-5.2-FP8 sparse DSA path on v4-64 (vLLM + tpu-inference fork), long-context gates with DCP. 2026-07-11.

## Symptom
`CompileTimeHbmOom` at `max_num_batched_tokens=2048` for both dcp=2 at 64K and dcp=4 at 128K.

## Root cause
The per-layer sparse prefill chunk transient (bf16[T,512,256] class) grows with chunk size; the dense gate's chunk-2048
geometry does not carry over to the sparse path. Confirmed by chunk 1024 compiling.

## How it was attacked
- What worked: reducing the chunk to 1024.
- Dead ends: reusing the dense path's chunk size.

## Fix
Chunk 1024 is mandatory for sparse at >= 64K. Later prefill work (after head-split shrank the attend transient) reopened
chunk 2048 ("cycle B").

## Cost
unknown.

## Generalizable rule
Compute compile-time transient memory per chunk size separately for each attention path; a chunk size validated on one
path says nothing about another.

## Evidence
- [private notes: glm-5.x] ("chunk-1024 mandatory for sparse >=64K")
- `notes/playbook-src/glm.md` §14
- Related: [008](008-lax-cond-arena-both-branches-compile-oom.md), [016](016-128k-program-compile-stall-hours.md)
