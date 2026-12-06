---
id: INC-coll-2026-07-12-xla-scalar-gathers-dominate-sparse-prefill
title: Sparse prefill step took 10.36 s; XLA:TPU scalar gathers ran at 0.5 GB/s against 440 GB/s for row gathers
date: 2026-07-12 / 2026-07-13
project: glm-5.x
tags: [symptom:slow, layer:compiler, layer:model-math, hw:v4-64, stack:xla, stack:jax, stack:tpu-inference]
status: fixed
---

# XLA:TPU scalar gathers dominated sparse prefill

## Context
GLM-5.2 DSA sparse prefill selection (top-2048), vLLM + tpu-inference fork on v4-64, jax 0.10.1, 2026-07-12/13.

## Symptom
Gathers were 61.9 % of a 10.36 s mid-prefill step (xprof, 2026-07-12 22:15, already with segment attend); one 128K needle
took 7,513 s end to end before the campaign [measured].

## Root cause
`slice_sizes=(1,1)` scalar gathers on the lane dimension lower to sequential per-element `gather_custom_fusion` at
~0.5 GB/s, while contiguous 640-wide row gathers run at ~440 GB/s [measured]. Slice width is the whole pathology.

## How it was attacked
- What worked: per-op bandwidth in the profile; grepping optimized HLO for gathers whose slice_sizes end in 1 on the minor dim.
- Dead ends: none recorded.

## Fix
Three env-gated, bitwise-exact rewrites (fork commit per the log, not in the local clones; logged in glm-tpu
`6b97c466`): merge as one stable two-key `lax.sort`; sort the key directly; a page-id one-hot reduce; projected
1.9-2.3x per chunk. Segment attend (S1, earlier on 2026-07-12) had separately taken 32K prefill 17 -> 104.1 tok/s (6.1x).
Combined (owned + all-v2 + segment): 128K end-to-end 7,513 -> 595 s per needle (12.6x); sparse prefill (~220 tok/s)
then beat dense (140) [measured]. Later DSA sort chain: paired
sort + sorted merge + key tile 512, 23.2 -> 2.0 ms (11.4x), bitwise equal [measured].

## Cost
unknown; before the fix one 128K needle cost ~2 h of pod time [measured].

## Generalizable rule
On TPU, replace scalar or narrow gathers with sorts, one-hot reductions or contiguous row fetches; never full-row sort
(use `lax.top_k` on small rows and merge). Profile gather bandwidth per op.

## Evidence
- [private notes: glm-5.x]; `docs/RESEARCH_LOG.md @ a7293fd9^` 2026-07-12 05:20 (S1), 2026-07-12 22:15 (xprof verdict), 2026-07-13 01:00 and 10:30
- `ergo-private/notes/playbook-src/glm.md` §19; `ergo-private/notes/h1-glm-family.md` §A items 8-9
- Related: [006](006-sparse-attention-lost-to-dense-at-256k-decode.md), `incidents/compiler-xla-compile/`
