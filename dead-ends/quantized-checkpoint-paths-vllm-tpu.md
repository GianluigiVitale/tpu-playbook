---
id: DE-quantized-checkpoint-paths-vllm-tpu
title: Runtime FP8 quantization, INT8 FusedMoE, static-FP8 / legacy-format checkpoints, flax_nnx with compressed-tensors, and a "jetpack" backend on vLLM-TPU 0.20
date: 2026-05-30
projects: [study-a, mxu-numerics]
tags: [layer:serving, layer:loader, hw:v5e, hw:v6e, stack:vllm, stack:tpu-inference]
verdict: dead on vllm-tpu 0.20.0 (re-check per release)
---

# Quantized checkpoint paths on vLLM-TPU 0.20

## The idea
Serve FP8/INT8 variants of the same models by flag or by any published quantized checkpoint.

## What was tried and results
| attempt | error / outcome | label |
|---|---|---|
| `--quantization fp8` at runtime on a BF16 checkpoint | unsupported; needs a pre-quantized checkpoint | reported |
| Mixtral INT8 | `RuntimeError: Unsupported FusedMoe scheme: num_bits=8 type='int'` (hard boundary) | reported |
| Mistral FP8 in legacy `quant_method=fp8` format | `AssertionError: param_data.shape == loaded_weight.shape` | reported |
| Mixtral static per-tensor FP8 | `IndexError` in `moe_weights.py` (2D scale) | reported |
| `flax_nnx` backend with compressed-tensors / INT8 | rejected; the backend also changes outputs | reported |
| `MODEL_IMPL_TYPE=jetpack` | `NotImplementedError` (valid: `flax_nnx`, `vllm`, `auto`); 75 ledger rows planned for a backend that does not exist | reported |

## Why it failed
The checkpoint format matters more than the model; planning confused JetStream / NVIDIA JetPack with a vLLM-TPU backend.

## Cost
45 cells paused + 30 skipped; fix -> retry cycles (up to 10 tries each). [reported]

## Revisit only if
A new vllm-tpu release documents the scheme. What works (0.20.0): compressed-tensors, dynamic / per-channel FP8 checkpoints
with `MODEL_IMPL_TYPE=vllm` ([proven](../proven-paths/vllm-tpu-serving-v5e-v6e.md)). Verify every matrix axis value against
framework source before building a sweep.

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incidents 20, 21 (private commit); "Dead ends"
- [private notes: study-a] §4-§6; `ergo-private/notes/playbook-src/mxu.md` incident 6
