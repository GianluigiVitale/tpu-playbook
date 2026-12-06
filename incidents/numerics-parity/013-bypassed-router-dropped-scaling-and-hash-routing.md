---
id: INC-num-2026-06-13-bypassed-router-dropped-scaling-and-hash-routing
title: MoE outputs wrong in every layer with no error - the TPU path skipped the router, dropping routed_scaling_factor=1.5 and hash routing
date: 2026-06-13 / 2026-06-13
project: deepseek-v4
tags: [symptom:wrong-output, symptom:silent-failure, layer:model-math, hw:v4, stack:vllm, stack:tpu-inference]
status: fixed
---

# A bypassed upstream module takes its attributes with it

## Context
DeepSeek-V4-Flash FusedMoE on the TPU monolithic path of the tpu-inference fork (vLLM LKG `a30addc7`), v4, 2026-06-13.

## Symptom
No error. Outputs wrong in every layer (scale), and routing wrong in the first 3 layers (hash-routed layers).

## Root cause
- vLLM hands `routed_scaling_factor=1.5` to the router, and the TPU path skips the router.
- `hash_indices_table` (tid2eid) lives on the router, not on the RoutedExperts layer; `getattr` returned None, so the
  code silently fell back to top-k.

## How it was attacked
- What worked: a line-cited audit of the MoE apply path against HF, then a mini config with `num_hash_layers=1`.
- Dead ends: none recorded.

## Fix
- Multiply the routed output by `layer.routed_scaling_factor` in `vllm_moe_apply` (fork commit; recorded in deepseek-v4-port).
- `_register_ds_v4_hash_indices` registers a clone of tid2eid before `shard_model_to_tpu` (a clone, because
  `named_parameters` dedup would drop it) (fork commit; validated with `DSV4_HASH_LAYERS=1`, whole-model cos 0.999888 vs
  transformers fp32, recorded in deepseek-v4-port) [reported].

## Cost
About 1 session [reported].

## Generalizable rule
When a TPU path bypasses an upstream module (router, quant apply), list every attribute that module consumed and check
each one reaches the bypass; never let `getattr(..., None)` fall back silently on a model-defining parameter.

## Evidence
- [private notes: deepseek-v4-port] (docs + parity harness `parity/dsv4_engine_full_parity.py`); [private notes: deepseek-v4-port] 2026-06-13 "(2) MoE gaps", "(4) MoE GAP B"
- tpu-inference fork commit (GAP A), [fork commit] (GAP B) (clone: [private notes: tpu-inference fork])
- `ergo-private/notes/playbook-src/deepseek.md` §5; `ergo-private/notes/LESSONS.md` §8 item 10
- Related: [load 004](../loading-checkpoints-memory/004-raw-weight-extraction-ignored-loader-shard-reorder.md), [proc 008](../process-agents-evaluation/008-oracle-shares-code-with-engine.md)
