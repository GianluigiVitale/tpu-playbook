---
id: INC-serve-2026-06-02-engine-defaults-silently-changed
title: The served configuration was not what was assumed (1 device of 8, flipped prefix-cache/KV-dtype/seed defaults, a different model backend)
date: 2026-06-02 / 2026-10-08
project: mxu-numerics, qwen-flash-v6e
tags: [symptom:wrong-output, symptom:drift, symptom:silent-failure, layer:serving, hw:v5e, hw:v6e, stack:vllm, stack:tpu-inference]
status: mitigated
---

# Unpinned engine defaults changed what was served

## Context
- mxu-numerics: vllm 0.20.0 tpu_inference on v6e-4 (2026-06-02); upgrade to vllm-tpu 0.31.0 (2026-10-08).
- qwen-flash-v6e: Qwen3.8-Flash-Next-FP8 on v6e-8 via vLLM + tpu-inference TorchAX path, public runner fixture (2026-08-29).

## Symptom
- qwen-flash-v6e: a "multi-device mesh" hypothesis was chased for a parity gap, but the runner had `total_devices=1`
  (`Mesh(data=1, model=1)`) although 8 TPUs were visible.
- mxu, upgrade 0.20.0 -> 0.31.0: `enable_prefix_caching=True` became the default; the KV dtype default moved from `fp8_e5m2`
  (0.20.0 on v6e) to `auto` = bfloat16; a per-request `SamplingParams(seed=...)` that 0.20.0 rejected ("JAX does not support
  per-request seed") was accepted.
- mxu, backend: the default JAX backend (`flax_nnx`) raised `NotImplementedError: compressed-tensors ... Supported
  [None,'fp8']` on FP8/INT8 checkpoints; and on the same chip, weights and config, `flax_nnx` (R8) vs `vllm`/torchax (R1)
  differed on 1671/2257 greedy outputs (median first divergence 50-94 tokens).

## Root cause
Engine behaviour was left to defaults: `tensor_parallel_size` unset defaults to one device; defaults for prefix caching, KV
dtype and seed policy changed between versions; `MODEL_IMPL_TYPE` selects a different model implementation whose numerics
differ. Confirmed by reading the effective engine config in logs and by the R8 vs R1 A/B.

## How it was attacked
- What worked: logging the mesh at startup (qwen-flash-v6e); diffing the effective engine config across the version bump (mxu).
- Dead ends: the multi-device-mesh hypothesis for the qwen-flash-v6e parity gap (disproved: only 1 device was used).

## Fix
- Always set TP explicitly and log/assert the mesh.
- Pin every engine knob and record it in `meta.json`: prefix caching (pinned on, `78b5dd2`), `kv_cache_dtype`, `block_size`,
  `num_gpu_blocks_override`, `max_num_seqs`; `run_serv01.sh` warns if the engine KV dtype is not the expected one; seeds only
  at engine level (`LLM(seed=...)`), twin runs as separate subprocesses.
- `export MODEL_IMPL_TYPE=vllm` for all precisions so the precision contrast stays on one backend (`docs/RESEARCH_LOG.md`
  2026-06-02 PM; in the scripts since 2026-06-02). The R1 vs R8 (`flax_nnx`) control that measured 1671/2257 is `b8ee8b6`.

## Cost
Unknown in hours; qwen-flash-v6e time on a wrong mesh hypothesis [reported].

## Generalizable rule
After any serving-stack bump, diff the effective engine config from the logs; pin everything that affects numerics or
placement (TP/mesh, backend, prefix caching, KV dtype, block size, seeds) and record it per run. "Devices visible" is not
"devices used"; a different backend is a different model.

## Evidence
- [private notes: mxu-numerics] (prefix caching pinned on), `@ b8ee8b6` (R1 vs R8 backend control); [private notes: mxu-numerics] 2026-10-08 "Surprises" and 2026-06-02 (PM);
  [private notes: mxu-numerics]
- [private notes: qwen-flash-v6e] ("disproved the earlier multi-device-mesh hypothesis")
- `ergo-private/notes/playbook-src/mxu.md` §5, §6; `ergo-private/notes/playbook-src/qwen.md` §A8;
  `ergo-private/notes/k5-mxu.md` §3 item 15
- Related: [011](011-kv-block-size-unit-mismatch-admission.md), [coll 010](../collectives-sharding-perf/010-decode-token-bucket-padding-taxes-collectives.md),
  [017](017-batched-serving-not-batch-invariant.md)
