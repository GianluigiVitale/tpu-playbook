---
id: PP-pinned-order-deterministic-serving
title: Bitwise-identical outputs across TPU generations and batch sizes by pinning reduction order (Pallas matmuls, fixed row sums, fixed-order all-reduce, patched attention)
projects: [mxu-numerics]
tags: [layer:model-math, layer:kernel, layer:collectives, hw:v4, hw:v5e, hw:v6e, stack:pallas, stack:vllm, stack:tpu-inference]
last-verified: 2026-10-13 on v4 (workers of YOUR_TPU_NAME), v5e, v6e; jax 0.11.0, libtpu 0.0.44, vllm-tpu 0.31.0
---

# Pinned-order deterministic forward and serving

## When to use
When you need bit-reproducible outputs across hardware generations, batch composition or request order: debugging,
audits, regression oracles. It is a debug mode, not a production default: it costs 1.45-1.73x per decode step.

## Recipe
- XGEN-PIN (pure-JAX Llama-3.1-8B): order-pinned Pallas matmuls (sequential 128-lane passes), fixed f32 row sums for
  RMSNorm/softmax, fixed transcendentals ([private notes: mxu-numerics] in a study worktree).
- PINSERVE: import-time monkeypatch of vLLM-TPU, no fork (`MXU_PIN=1 MXU_PIN_LEVEL=off|matmul|nonattn|full`;
  [private notes: mxu-numerics], design [private notes: mxu-numerics]).
- Fixed-order all-reduce: `all_to_all` of column blocks -> f32 sum of the bf16 partials in mesh-axis order -> one rounding ->
  tiled `all_gather` ([private notes: mxu-numerics] L274-298). Replaces the bf16 ring `psum`, whose chunk-dependent order
  made tokens batch-variant (DeepSeek-V4.1 "fixed" mode: 1/8 -> 7/8 sequences identical across request orders).
- Attention: force RPA v3 kv compute chunk 128 via `RPA_V3_{DECODE,PREFILL,MIXED}_BLOCK_SIZES` and a sha-checked 6-site text
  patch (f32 l/m/acc, fixed exp, row sum as an MXU dot, Newton reciprocal) loaded as a new module (`pinserve_rpa.py`).
- Run-validity report: count per component how often it was traced and every fallback; exit 3 (INVALID) if a component
  never traced or fell back (`pinserve.py` L165-221).

## Numbers
| metric | value | label | hardware / date | evidence |
|---|---|---|---|---|
| XGEN-PIN logits | bitwise identical at all 177,916 positions on v4, v5e, v6e | reported | 2026-10 | `ergo-private/notes/playbook-src/mxu.md` P5 |
| PINSERVE full level | 256/256 greedy 512-token outputs identical v5e vs v6e and on repeats | reported | 2026-10-12/13 | [private notes: mxu-numerics]; `ergo-private/notes/k5-mxu.md` §2 item 1 |
| Partial pinning | matmul-only 194/256 differ; non-attention 196/256; stock 188/256 | reported | same | same |
| Throughput vs stock | v6e 0.79-0.93; v5e 0.91-1.50 | reported | same | same |
| Decode step cost | 1.73x / 1.54x / 1.45x of XLA default (v4 / v5e / v6e) | measured there | 2026-10-13 | [private notes: mxu-numerics] `XablDecStepRatio{Four,Five,Six}` (`notes/k5-mxu.md` §2 item 5 had the generations reversed) |
| Pinned matmul device time | v6e 2.30x XLA at compute-bound shapes, 5.7x at M<=64; v5e 4.24x; v4 2.83x | reported | 2026-10 | [private notes: mxu-numerics] (a study worktree) |

## Pitfalls
- The remaining v4-vs-v5e model-level difference lives below the HLO, in f32 row sums of RMSNorm/softmax (NORMDIFF).
- FMA contraction gave 1-ulp differences eager vs fused even on CPU: an uncontrolled freedom in "pinned" programs.
- You cannot flag your way to another generation's order ([dead end](../dead-ends/libtpu-flags-to-change-mxu-order.md)).
- Not as the production default: [dead end](../dead-ends/full-order-pinning-in-production.md). Row sums cannot be matched by
  fitting XLA's order, only by replacing it with `fixed_sum` ([dead end](../dead-ends/fit-reduction-order-to-xla-row-sums.md)).

## Evidence
- `ergo-private/notes/playbook-src/mxu.md` P5-P7; `ergo-private/notes/k5-mxu.md` §2 items 1-5, §3 item 14
- `ergo-private/notes/h2-moe-qwen.md` §2 (bf16 TP reduce order row)
