---
id: INC-xla-2026-06-17-involuntary-spmd-remat-logits-multihost-halt
title: Multi-host core halt from an involuntary SPMD full rematerialization of the logits
date: 2026-06-17 / 2026-06-17
project: deepseek-v4
tags: [symptom:crash, symptom:hang, layer:compiler, layer:sharding, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: fixed
---

# Multi-host core halt from an involuntary SPMD full rematerialization of the logits

## Context
DeepSeek-V4-Flash, 32 chips on v4-64, vLLM + tpu-inference fork, hybrid token-DP x head-TP mesh (PR-C increment 5),
5-shot run with prompt_logprobs. 2026-06-17.

## Symptom
TPU core halt in the prompt_logprobs path: `unexpected peer / different launch id` (launch-group desync).

## Root cause
`jit_compute_logits_func` forced vocab-sharded logits `P(MLP_DATA, MLP_TENSOR) = {devices=[1,32]}`, but the lm_head is
replicated so the matmul naturally yields token-sharded logits, and `sample()`/`gather_logprobs()` reshard back to
token-sharded. Under the hybrid mesh the target is `{devices=[8,1,4] last_tile_dim_replicate}`, which the SPMD
partitioner can reach only by replicating the whole `[8192, vocab]` logits (involuntary full rematerialization).
Reproduced as `bf16[8192,4040]` (4040 = vocab/32).

## How it was attacked
- What worked: reading the partitioner's "Involuntary full rematerialization" warning and the sharding chain
  producer -> constraint -> consumer.
- Dead ends: none recorded for this sub-issue (the attention head-shard forward itself was correct).

## Fix
Output token-sharded logits `P(ATTN_DATA, None)` directly when model>1, matching the producer and the consumers; gated
on the mesh `model` axis so pure-DP stays byte-identical (fork commit).

## Cost
unknown (part of the multi-day worker-3 halt campaign, see 001).

## Generalizable rule
Treat "Involuntary full rematerialization" in compile logs as a hard failure; pin `out_shardings` of logits and sampler
programs to what the producer makes and the consumer wants. On a multi-host halt with "different launch id", look for
sharding constraints that force a full replicate.

## Evidence
- [private notes: tpu-inference fork]
- `notes/playbook-src/qwen.md` D6; `notes/k4-qwen.md` §3 item 3; `notes/LESSONS.md` 8.27
- Related: [001](001-serving-live-compile-launch-id-halt.md); KV-cache scatter sharded on width by SPMD and all-gathered
  (decode temps 0.94-1.35 GB), [private notes: deepseek-v4-port] -> `../collectives-sharding-perf/`
