---
id: INC-load-2026-05-30-quantized-checkpoint-format-rejected-by-vllm-tpu
title: FP8/INT8 checkpoints crash vLLM-TPU at weight load (shape assert, swapaxes IndexError, unsupported FusedMoE scheme) depending on the checkpoint's quant format
date: 2026-05-30 / 2026-05-30 (worked around by swapping checkpoints; INT8 MoE is a hard boundary)
project: other
tags: [symptom:crash, layer:loader, hw:v6e, hw:v5e, stack:vllm, stack:tpu-inference]
status: mitigated
---

# FP8/INT8 checkpoints crash vLLM-TPU at weight load depending on the checkpoint's quant format

## Context
study-a serving matrix (Llama, Qwen, Mistral, Mixtral at BF16/FP8/INT8) on v6e and v5e, `vllm-tpu==0.20.0` +
`tpu-inference==0.20.0`, jax 0.9.2, libtpu 0.0.39, 2026-05-30. Project: study-a (cluster ops-infra).

## Symptom
```
AssertionError: param_data.shape == loaded_weight.shape                      # mistral-FP8
IndexError: index 2 out of bounds for axis 0 with size 2                     # Mixtral-FP8, moe_weights.py jnp.swapaxes(w13_weight_scale, 1, 2)
RuntimeError: Unsupported FusedMoe scheme: num_bits=8 type='int' ...         # Mixtral-INT8
```
First guesses (TP=1, JAX backend) were tested and ruled out for mistral-FP8.

## Root cause
The checkpoint format, not the model:
- `RedHatAI` Mistral FP8 used the legacy `quant_method=fp8` format; tpu-inference's torch path accepts compressed-tensors.
- `RedHatAI/Mixtral-8x7B-Instruct-v0.1-FP8` is static per-tensor FP8, so the fused `w13_weight_scale` stacks to 2-D and
  the MoE weight processing's `swapaxes(..., 1, 2)` fails.
- tpu-inference 0.20.0 has no INT8 FusedMoE method.
Also: the `flax_nnx` backend rejects compressed-tensors and INT8 (use `MODEL_IMPL_TYPE=vllm`, torchax), and runtime
`--quantization fp8` on a BF16 checkpoint is unsupported (pre-quantized checkpoints only).

## How it was attacked
- What worked: a "fix -> retry up to 10x" rule changing one variable per try; reading the checkpoint `quantization_config`.
- Dead ends: TP=1 and the JAX backend for mistral-FP8.

## Fix
Swap to compressed-tensors dynamic / per-channel checkpoints: `nm-testing/Mistral-7B-Instruct-v0.3-FP8-Dynamic`,
`nm-testing/Mixtral-8x7B-Instruct-v0.1-FP8-Dynamic`. Mixtral-INT8 recorded as an unsupported cell.

## Cost
unknown (several retries in one run day).

## Generalizable rule
On vLLM-TPU pick compressed-tensors, dynamic / per-channel FP8 checkpoints, and check that the MoE quant scheme you need
is implemented in your tpu-inference version before planning matrix cells. Read `quantization_config` before downloading.

## Evidence
- [private notes: study-a] §4-§6 (lines ~134-147)
- [private notes: study-a] (boundaries)
- `ergo-private/notes/playbook-src/ops-infra.md` §20; `ergo-private/notes/playbook-src/mxu.md` §6
- Related: [005](005-requant-knob-and-empty-ignored-layers-corrupted-weights.md), [011](011-int8-requantizer-truncates-instead-of-rounding.md)
