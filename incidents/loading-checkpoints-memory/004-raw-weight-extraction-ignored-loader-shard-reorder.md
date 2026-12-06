---
id: INC-load-2026-06-13-raw-weight-extraction-ignored-loader-shard-reorder
title: In-engine model parity fails (attention cos 0.11) because weights taken out of the engine were still in the loader's shard-reordered layout
date: 2026-06-13 / 2026-06-13
project: deepseek-v4
tags: [symptom:parity-mismatch, symptom:wrong-output, layer:loader, layer:sharding, hw:v4-64, stack:tpu-inference, stack:vllm]
status: fixed
---

# In-engine model parity fails because weights taken out of the engine were still in the loader's shard-reordered layout

## Context
DeepSeek-V4-Flash port (deepseek-v4-port), vLLM + tpu-inference fork, jax 0.10.1, in-engine full mini-model parity against HF.
The custom DSV4 attention gathered raw JAX weights from the engine (`_gather_jax_weights`) instead of going through the
layer's `apply()`.

## Symptom
Whole-model parity failed. Loaded `wq_a` / `wkv` had cosine 0.25 against the logical weights; `attn0` cosine 0.11 [reported].
It looked like an attention-math bug.

## Root cause
`_gather_jax_weights` split the fused `fused_wqa_wkv` tensor with a naive `[:q_lora] / [q_lora:]`. The production loader
shard-reorders the merged output axis (`reorder_size = n_shards`), so the naive split mixed rows of both weights.
Confirmed by per-submodule cosine bisection (emb, attn_in, attn, ffn) against HF.

## How it was attacked
- What worked: per-submodule cosine bisection in `parity/dsv4_engine_full_parity.py`; reading the loader's merge code.
- Dead ends: none recorded.

## Fix
Apply the loader's inverse `slice_sharded_tensor_for_concatenation` with `n_shards` = the ATTN_HEAD mesh product before
transposing. After the fix: `attn0` cos 0.99996, whole-model cos 0.999891 [reported]. deepseek-v4-port.

## Cost
About half a session [reported].

## Generalizable rule
Any weight you take out of the engine "raw" (bypassing the layer's own apply) must undo every loader-side transform:
fusion, shard reorder, transpose, scale folding. Bisect parity per submodule before suspecting the math.

## Evidence
- [private notes: deepseek-v4-port] ("fused-split fix -> full mini-model parity PASS", 2026-06-13)
- [private notes: deepseek-v4-port] 2026-06-13 "(3) fused-split BLOCKER"
- `ergo-private/notes/playbook-src/deepseek.md` §4
- Related: [005](005-requant-knob-and-empty-ignored-layers-corrupted-weights.md), `proven-paths/parity-ladder-op-to-real-weights.md`,
  `case-studies/deepseek-v4.md`
