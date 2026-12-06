---
id: INC-load-2026-06-14-requant-knob-and-empty-ignored-layers-corrupted-weights
title: Native FP8 checkpoint loads and serves, but outputs are wrong: a "requantize to bf16" knob and an empty ignored_layers list corrupted weights
date: 2026-06-14 / 2026-06-14
project: deepseek-v4
tags: [symptom:wrong-output, symptom:parity-mismatch, symptom:silent-failure, layer:loader, layer:model-math, hw:v4-64, stack:tpu-inference, stack:vllm]
status: fixed
---

# Native FP8 checkpoint loads and serves, but outputs are wrong

## Context
DeepSeek-V4-Flash on v4-64 (no FP8 MXU), native FP8/FP4 checkpoint, dequant-to-bf16 on device after sharding
(see [012](012-bf16-dequant-before-sharding-exceeds-host-ram-and-hbm.md)), vLLM + tpu-inference fork, 2026-06-14.

## Symptom
Wrong outputs with no error after switching to the native checkpoint with `MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16`.
Layer-2 CSA attention cosine 0.87 vs HF [reported]. The config looked like a plain dequant.

## Root cause
Three separate loader/quant-method faults, confirmed by per-layer cosine against HF on real native layers:
1. `MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` requantizes experts to bf16 PLUS a block scale, and the v4 GMM applied that
   scale wrongly. It is a requant, not a dequant.
2. The FP8 linear keeps a separate scale that DSV4's custom attention ignored, because it gathers raw weights.
3. DSV4 stores `.compressor.` and `weights_proj` linears as bf16 even in the fp8 checkpoint; the checkpoint's empty
   `ignored_layers` made the loader treat them as FP8 and corrupt them.

## How it was attacked
- What worked: per-layer cosine vs HF for every attention mode (`parity/dsv4_native_engine_parity.py`); checking which
  tensors are really quantized in the checkpoint headers.
- Dead ends: trusting the config-only requant knob.

## Fix
Fold the dequant into a plain bf16 weight (scale=None) and use the unquantized matmul / GMM; `get_quant_method` returns
UNQUANTIZED for the always-bf16 prefixes (fork commit, "Route always-bf16 compressor/weights_proj to the unquantized
method"). Layer-2 CSA attention 0.87 -> 0.99998 [reported].

## Cost
Part of one session [reported].

## Generalizable rule
A config-only "requantize" knob is not a dequant. Read the checkpoint headers to see which tensors are really quantized
(do not trust `ignored_layers`), and verify per-layer cosine against the reference on real layers for every attention mode.

## Evidence
- [private notes: tpu-inference fork] (2026-06-14)
- [private notes: deepseek-v4-port] 2026-06-14 "(night)" §1; [private notes: deepseek-v4-port]
- `ergo-private/notes/playbook-src/deepseek.md` §9
- Related: [004](004-raw-weight-extraction-ignored-loader-shard-reorder.md), [010](010-quantized-checkpoint-format-rejected-by-vllm-tpu.md),
  `proven-paths/native-checkpoint-streamed-on-device-dequant.md`
