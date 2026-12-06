---
id: PP-gather-free-selection
title: Replace scalar gathers and full-row sorts with sort / one-hot / wide-row gathers and small top_k (sparse attention selection)
projects: [glm-5.x]
tags: [layer:compiler, layer:model-math, hw:v4-64, stack:xla, stack:jax]
last-verified: 2026-07-13 on v4-64 (GLM-5.2 DSA, vLLM + tpu-inference fork)
---

# Gather-free selection

## When to use
Top-k / sparse attention selection, routing, page tables: anything indexing many single elements. On XLA:TPU a gather
whose `slice_sizes` end in 1 on the minor (lane) dim is emitted as a sequential per-element `gather_custom_fusion`.

## Recipe
- Grep optimized HLO for gathers with `slice_sizes` ending in 1 on the minor dim.
- Replace with one stable two-key `lax.sort`, a one-hot reduce, or wide-row (contiguous) gathers.
- Never sort a full row: `lax.top_k` on small rows, then merge candidates (DSA chain: paired-position sort + sorted merge
  + key tile 512).
- Segment attend for sparse prefill.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Scalar gather vs row gather bandwidth | ~0.5 GB/s vs 440 GB/s (640-wide rows) | reported | v4-64, 2026-07-13 | RESEARCH_LOG 2026-07-13 ([private notes: glm-5.x]) |
| Sparse prefill with gather-free selection + segment attend | 17 -> 104.1 tok/s (6.1x) | reported | v4-64, 2026-07-12 | RESEARCH_LOG 2026-07-12 05:20 |
| 128K end-to-end per needle | 7,513 -> 595 s (12.6x) | reported | v4-64, 2026-07-13 | RESEARCH_LOG 2026-07-13 10:30 |
| Sparse vs dense prefill | ~220 vs 140 tok/s | reported | same | same |
| DSA sort chain | 23.2 -> 2.0 ms (11.4x), bitwise equal | reported | v4-64, 2026-09 | `REFERENCE_LOWHANGING_FRUIT_20260919.md` ([private notes: glm-5.x], research archive of 2026-09-22) |

## Pitfalls
- Sparse attention still lost to dense at 256K decode, because the collective floor dominates
  ([dead end](../dead-ends/faster-attention-kernel-on-collective-bound-step.md)).
- The "onehot scorer gather" was a null as a fix for the engine lottery (the bytes were already wrong upstream);
  speed and correctness hunts are separate.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (gather-free selection); incident 19
- `ergo-private/notes/h1-glm-family.md` §A items 8-9
