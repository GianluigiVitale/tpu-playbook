---
id: INC-coll-2026-08-29-vllm-ran-on-one-device-of-eight
title: 8 TPUs visible but vLLM ran on one device (Mesh(data=1, model=1)); a "multi-device mesh" parity hypothesis was chased
date: 2026-08-29 / 2026-08-29
project: qwen-flash-v6e
tags: [symptom:parity-mismatch, symptom:silent-failure, layer:sharding, layer:serving, hw:v6e, stack:vllm, stack:tpu-inference]
status: fixed
---

# 8 TPUs visible, but vLLM ran on 1 device

## Context
qwen-flash-v6e: Qwen3.8-Flash-Next-FP8 on v6e-8 via vLLM + tpu-inference (TorchAX path), public-runner parity fixture, 2026-08-29.

## Symptom
A parity gap was being explained by a "multi-device mesh" hypothesis. The runner actually had `total_devices=1` /
`Mesh(data=1, model=1)`, `self.devices=[TPU0]` although eight TPU devices were visible [reported].

## Root cause
(unverified) `tensor_parallel_size` was unset, so vLLM-TPU defaulted to one device. The primary source states only that
the fixture initializes one device and that the accepted `(1,1)` Torchax bridge already matches that mesh; the remaining
parity difference was the public wrapper / whole-graph compilation, not an eight-device partition.

## How it was attacked
- What worked: reading the runner's mesh at startup; it disproved the hypothesis.
- Dead ends: the multi-device-mesh hypothesis itself.

## Fix
Always set TP explicitly and log the mesh; later launch lines in [private notes: qwen-flash-v6e] use `VLLM_ENABLE_V1_MULTIPROCESSING=0`
(`VLLM_DISABLE_COMPILE_CACHE=1` + explicit TP: unverified).

## Cost
unknown.

## Generalizable rule
Print and assert the actual mesh and device list at startup. "Devices visible" is not "devices used".

## Evidence
- [private notes: qwen-flash-v6e] ("disproved the earlier multi-device-mesh hypothesis"; the remaining difference was the public wrapper / whole-graph compilation)
- `ergo-private/notes/playbook-src/qwen.md` A8, Proven path 11
- Related: `case-studies/qwen-flash-v6e.md`
