---
id: DE-batched-decode-on-comm-bound-pod
title: Raising max_num_seqs for throughput on a comm-bound 32-chip MoE (DeepSeek-V4 vLLM path)
date: 2026-06-16
projects: [deepseek-v4]
tags: [layer:serving, layer:collectives, hw:v4-64, stack:vllm, stack:tpu-inference]
verdict: dead-on-this-hw for that engine configuration
---

# Batched decode on a comm-bound pod

## The idea
Batch 16 sequences per step: 13x fewer steps for a GSM8K run, so higher aggregate throughput.

## What was tried
`max_num_seqs=16` vs single-sequence generation on 32 v4 chips (vLLM + tpu-inference fork, Ray).

## Why it failed
13.9 tok/s at max_num_seqs=16 vs ~31.5 tok/s single-sequence: 2.3x slower. Per-step latency is high at 32-chip scale
and prefill was serialized through `max_num_batched_tokens=32`; raising it OOM'd (`max_num_batched_tokens=128` gave
`RuntimeProgramAllocationFailure` at gmu 0.95 on fragmented HBM).

## Cost
One benchmark round (private commit). [reported]

## Revisit only if
The engine has an on-device loop and chunked prefill that does not serialize, or HBM headroom allows larger prefill
budgets. Counter-examples where batching paid: GLM batched serving after its OOB fix (32.9 tok/s aggregate vs 0.92 single,
[private notes: glm-5.x]), DeepSeek-V4.1 b64 112 tok/s aggregate vs 6.5 at b1. Measure, do not assume.

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incidents 23, 24; "Dead ends"
- [private notes: deepseek-v4-port] ("batched decode is NOT a throughput win")
