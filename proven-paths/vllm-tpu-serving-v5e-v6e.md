---
id: PP-vllm-tpu-serving-v5e-v6e
title: Serving HF models on v5e/v6e with stock vllm-tpu (no model rewrite), including 70B / Mixtral via TP=8 or 4-host Ray TP=16, driven by a resumable matrix controller
projects: [study-a, mxu-numerics]
tags: [layer:serving, layer:launcher, hw:v5e, hw:v6e, stack:vllm, stack:tpu-inference, stack:jax]
last-verified: 2026-10 (vllm-tpu 0.31.0 lock); recipe built 2026-05/06 on vllm-tpu 0.20.0
---

# vLLM-TPU serving on v5e / v6e

## When to use
Models already supported by vLLM-TPU, on v5e/v6e (stock RPA v3 has no v4 case, see
[dead end](../dead-ends/stock-tpu-inference-attention-on-v4.md)). An OpenAI-compatible API with no model code changes.

## Recipe
- py3.12 venv; `vllm-tpu==0.20.0`, `tpu-inference==0.20.0`, `jax 0.9.2`, `libtpu 0.0.39` (2026-06); later lock
  jax 0.11.0 / libtpu 0.0.44 / vllm-tpu 0.31.0 ([private notes: mxu-numerics]).
- `MODEL_IMPL_TYPE=vllm` for compressed-tensors FP8/INT8 (flax_nnx rejects them).
- `VLLM_XLA_CACHE_PATH=$HOME/.cache/vllm/xla_cache`.
- KV cache defaults to `fp8_e5m2`: a "BF16" config silently used fp8 KV. Log effective dtypes.
- 4-host v5e-16: Ray head on w0, `TPU_MULTIHOST_BACKEND=ray`, RayDistributedExecutor PACK placement group, TP=16
  ([private notes: study-a]).
- Matrix controller with a CSV status ledger ([private notes: study-a]): serve -> generate ->
  teardown -> next, idempotent; schema gate (`validate_schema`) before ingestion (flat JSON was silently dropped).
- `vllm._C` / `cpu_aot_loader` SIGILL warnings are benign.

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Cold compile | Llama-70B 13-18 min (v6e-8 TP=8); 70B TP=16 on v5e-16 ~18 min; Mixtral ~2.5 min | reported | 2026-06 | [private notes: study-a] §3.5, §2b |
| Load | JAX loader 132 GB in ~90 s (gcsfuse + parallel `safe_open().get_tensor()`); torch eager 5-8 s/shard | reported | 2026-06 | same |
| Matrix | v6e 60 cells / 27,084 JSONs; v5e 90 cells / 40,626 JSONs; each served config exactly 2,257 files | reported | 2026-06..10 | same; `ergo-private/notes/playbook-src/ops-infra.md` "Proven paths" |
| Large models | 30 cells, 13,542 JSONs | reported | 2026-06 | same |

## Pitfalls
- Teardown hangs and keeps holding the TPU; back-to-back processes fail with "Engine core initialization failed"; an
  unscoped reaper killed a live engine (reap only ppid-1 orphans).
- Defaults change between versions (prefix caching, KV dtype, per-request seed).
- Output is not run-to-run stable under continuous batching (29.6 % exact); quantized serving has two reproducible outcomes.

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` "Proven paths"; incidents 17-23, 31
- `ergo-private/notes/playbook-src/mxu.md` incidents 1-6; [private notes: shared-pod infra] §3
