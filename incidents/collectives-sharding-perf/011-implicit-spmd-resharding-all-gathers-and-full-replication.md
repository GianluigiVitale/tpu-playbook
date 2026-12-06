---
id: INC-coll-2026-06-17-implicit-spmd-resharding-all-gathers-and-full-replication
title: GSPMD silently inserted all-gathers / full replication (315 MB weight per step, whole KV cache, [8192,vocab] logits)
date: 2026-06-17 / 2026-10-26
project: deepseek-v4, deepseek-v4.1
tags: [symptom:slow, symptom:oom-hbm, symptom:crash, layer:sharding, layer:compiler, hw:v4-64, stack:xla, stack:jax, stack:tpu-inference]
status: fixed
---

# GSPMD silently inserted all-gathers and full replication

## Context
DeepSeek-V4-Flash (2026-06, 32 chips, hybrid token-DP x head-TP mesh) and DeepSeek-V4.1 (2026-10, 24 chips) on v4-64,
vLLM/tpu-inference fork, sharding expressed with `PartitionSpec`s / `with_sharding_constraint` and left to the SPMD partitioner.

## Symptom
Four faces of one cause:
1. V4.1 decode: XLA all-gathered a 315 MB Engram weight every step (2 x 2.9 ms) [measured].
2. V4.1 decode temporaries 0.94-1.35 GB at a 4097-block pool: rows from head-TP-sharded projections made SPMD shard the
   KV-cache scatter on the width axis and all-gather the whole cache [reported].
3. V4: forcing vocab-sharded logits under the hybrid mesh made the partitioner replicate `[8192, vocab]`; the result was a
   multi-host launch-group desync / core halt ("unexpected peer / different launch id") [reported].
4. V4: `with_sharding_constraint` at the use site freed no HBM; a replicated in-spec all-gathered the sharded weight back
   into the peak [reported].

## Root cause
A sharding mismatch between producer, consumer or annotation that the partitioner resolves by all-gather or full
rematerialization, with no error. Fix-by-annotation at the use site does not change the stored layout.

## How it was attacked
- What worked: trace / HLO census looking for large all-gathers per step; reading the SPMD partitioner warnings;
  per-step temp-memory accounting.
- Dead ends: `with_sharding_constraint` at use as a memory fix (item 4).

## Fix
1. Replicate the Engram weight explicitly at load (+0.44 GiB/chip; fork commit) [measured].
2. Replicate the projection rows and pin the cache sharding ([private notes: deepseek-v4-port]).
3. Output token-sharded logits directly (fork commit, 2026-06-17).
4. Shard/replicate at load time, not by constraint at use.

## Cost
V4.1: ~5.8 ms/step [measured]. V4 logits halt: unknown.

## Generalizable rule
Do not let the partitioner choose: fix the stored sharding of every weight and cache at load, and make the HLO census
fail on any weight all-gather >= 4 MiB per step and any full-replicate of a large activation. A multi-host
"different launch id" halt can come from a sharding constraint that forces a full replicate.

## Evidence
- [private notes: deepseek-v4-port] §2b; [private notes: deepseek-v4-port]
- fork [private notes: tpu-inference fork] ("output token-sharded logits under the hybrid mesh (fix multi-host halt)"), [fork commit]
- [private notes: deepseek-v4-port] L395 (2026-06-17 "PR-C inc 2", tpu-inference fork commit: "a gather-time constraint frees no HBM"; persistent params must be sharded at load) for item 4
- `ergo-private/notes/playbook-src/deepseek.md` §42; `playbook-src/qwen.md` D6; `ergo-private/notes/k3-deepseek.md` §3 item 5; `ergo-private/notes/LESSONS.md` §5a item 9, §6 item 4
- Related: [012](012-contraction-dim-sharding-adds-bf16-partial-allreduces.md), [002](002-dcn-psum-latency-floor-caps-decode.md), `case-studies/deepseek-v4.md`, `case-studies/deepseek-v4.1.md`
