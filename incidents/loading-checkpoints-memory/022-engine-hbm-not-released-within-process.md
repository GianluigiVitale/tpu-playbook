---
id: INC-load-2026-08-31-engine-hbm-not-released-within-process
title: Second engine in the same process trips the HBM admission cap by 0.03 GiB (total_hbm_used_gb=3.15GiB exceeds cap 3.12GiB)
date: 2026-08-31 / 2026-08-31
project: qwen-flash-v6e
tags: [symptom:oom-hbm, symptom:crash, layer:runtime, layer:serving, hw:v6e, stack:jax, stack:vllm, stack:tpu-inference]
status: fixed
---

# Second engine in the same process trips the HBM admission cap by 0.03 GiB

## Context
qwen-flash-v6e, Qwen3.8-Flash-Next-FP8 on spot v6e-8, vLLM + tpu-inference. "Selected-ID v1" acquisition ran an instrumented
engine and a baseline engine one after the other in ONE Python process, 2026-08-31.

## Symptom
```
ValueError: total_hbm_used_gb=3.15GiB exceeds total_hbm_limit_cap_gb=3.12GiB by 0.03GiB
```
on the second engine's startup [reported].

## Root cause
Two engine lifetimes in one process: the first engine's HBM was still allocated when the second was admitted. JAX/TPU
memory is not reliably released inside a process (live references, caches, compiled executables).

## How it was attacked
- What worked: isolating the two engine lifetimes in separate processes (diagnosis steps beyond that: unknown).
- Dead ends: none recorded.

## Fix
One engine per fresh worker process (qwen-flash-v6e "Isolate selected ID engine lifetimes"; failure recorded in [private commit]).

## Cost
unknown (one failed acquisition).

## Generalizable rule
Run each engine configuration (baseline vs instrumented, or one config per run) in its own process. Do not count on HBM
being returned when an engine object is dropped.

## Evidence
- [private notes: qwen-flash-v6e] ("Record selected ID engine lifecycle failure"), [private commit] (2026-08-31)
- `ergo-private/notes/playbook-src/qwen.md` A13
- Related: [023](023-torch-xla-bridge-retains-first-call-inputs.md), `case-studies/qwen-flash-v6e.md`
