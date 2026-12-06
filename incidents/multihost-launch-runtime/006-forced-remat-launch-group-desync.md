---
id: INC-mh-2026-06-17-forced-remat-launch-group-desync
title: Multi-host core halt ("unexpected peer / different launch id") from an involuntary SPMD full rematerialization of the logits
date: 2026-06-17 / 2026-06-17
project: deepseek-v4
tags: [symptom:crash, layer:sharding, layer:collectives, layer:compiler, hw:v4-64, stack:jax, stack:xla, stack:tpu-inference]
status: fixed
---

# Multi-host core halt from an involuntary SPMD full rematerialization of the logits

## Context
DSV4-Flash on 32 chips (v4-64), tpu-inference fork, hybrid token-DP x head-TP mesh, during the same worker-3 saga as
[xla 001](../compiler-xla-compile/001-serving-live-compile-launch-id-halt.md). jax 0.10.1.

## Symptom
Launch-group desync and core halt across hosts ("unexpected peer / different launch id").

## Root cause
`compute_logits` forced vocab-sharded output while the replicated lm_head naturally produced token-sharded logits, and
the consumers wanted token-sharded again. The SPMD partitioner replicated the whole `[8192, vocab]` logits ("Involuntary
full rematerialization"), which desynced the launch groups. The commit message records a reproduction
(`bf16[8192,4040]`, 4040 = vocab 129280 / 32); further confirmation: unknown.

## How it was attacked
- What worked: output sharding equal to what the producer makes and the consumer wants (token-sharded logits).
- Dead ends: unknown (the commit is one increment, "PR-C inc 5", of the 005 investigation).

## Fix
Fork commit (2026-06-17) "output token-sharded logits under the hybrid mesh (fix multi-host halt)".

## Cost
unknown (part of the ~3-day 005 investigation).

## Generalizable rule
When a multi-host halt says "different launch id", read the SPMD partitioner warnings: treat "Involuntary full
rematerialization" in compile logs as a hard failure and pin `out_shardings` of logits and sampler programs.

## Evidence
- [private notes: tpu-inference fork]
- `ergo-private/notes/k4-qwen.md` §3 item 3; `notes/LESSONS.md` "Program contract" item 27
- `ergo-private/notes/playbook-src/qwen.md` D6
- Related: [xla 001](../compiler-xla-compile/001-serving-live-compile-launch-id-halt.md)
