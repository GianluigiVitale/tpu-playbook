---
id: DE-moe-requantize-bf16-on-v4
title: "`MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` to get bf16 MoE experts on v4"
date: 2026-06
projects: [deepseek-v4]
tags: [layer:loader, layer:model-math, hw:v4-64, stack:tpu-inference]
verdict: dead (numerically wrong on v4)
---

# `MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16`

## The idea
v4 has no fp4/fp8 MXU; ask tpu-inference's MoE loader to "requantize" FP4 experts to bf16 with an env var.

## What was tried
The env var on the DeepSeek-V4-Flash vLLM path (fork).

## Why it failed
It requantizes with a scale and is numerically wrong on v4; the setting looked right in config and logs. The working
path dequantizes per shard to bf16 on TPU (`REQUANTIZE_WEIGHT_DTYPE=bfloat16` in the owner's
`_process_to_requant_dtype_v4`), bit-exact vs DeepSeek's `convert.py`.

## Cost
Part of the DSV4 load debugging, 2026-06 (not separately measured).

## Revisit only if
Upstream changes the requantize semantics; verify with a bit-exact dequant check against the model's own converter
before trusting any loader dtype flag. For 700B-class MXFP4 models bf16 experts do not fit at all: keep them packed
([proven](../proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 9; "Dead ends"
- `ergo-private/notes/u2-other-repos.md` §2.3
