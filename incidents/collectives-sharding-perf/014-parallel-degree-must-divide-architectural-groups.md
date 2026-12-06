---
id: INC-coll-2026-06-20-parallel-degree-must-divide-architectural-groups
title: Needed TP=16/32 for 32K-context headroom, but head-TP could not exceed 8; parallel degree must divide model group sizes
date: 2026-06-20 / 2026-06-20
project: deepseek-v4, deepseek-v4.1
tags: [symptom:oom-hbm, layer:sharding, hw:v4-64, stack:tpu-inference, stack:vllm]
status: mitigated
---

# Parallel degree capped by architectural group sizes

## Context
DeepSeek-V4-Flash on v4-64 (32 chips), vLLM/tpu-inference fork with head-TP (`model` axis) x attention-DP. 32K context
needed more per-chip HBM headroom. Later (2026-10-26) the DeepSeek-V4.1 32-chip ICI plan hit the same class.

## Symptom
`model=16` or `32` impossible [reported]. V4.1 32-chip dry run: Engram's 24 columns do not divide 32 chips; EP=32 gives
12 experts/chip and 25/32 chips need two base files [reported, CPU dry run].

## Root cause
The o-projection keeps whole groups per rank, so `model` must divide `o_groups=8`: model in {1,2,4,8}. Any sharded
dimension must divide the mesh axis it is placed on.

## How it was attacked
- What worked: listing the architectural group sizes (heads, o_groups, experts, table columns) against candidate axes;
  a CPU dry run of the 32-chip plan (`plan32_dryrun.py`).
- Dead ends: none recorded.

## Fix
V4: `model=8 / attn_dp=4` as the 32K configuration (100 % passkey at 8K-32K) [reported]. V4.1 plan: Engram 3 columns per
host on the host axis (planned, not run).

## Cost
unknown.

## Generalizable rule
Before choosing TP/EP degrees and mesh axes, tabulate every architectural group size (heads, kv heads, o_groups, experts,
table widths) and check divisibility; run a CPU dry run of the placement before pod time.

## Evidence
- [private notes: deepseek-v4-port] L60 ("model <= 8 only (o_groups=8)"), LATEST-10 (2026-06-20)
- [private notes: deepseek-v4-port] §6; [private notes: deepseek-v4-port]
- `ergo-private/notes/playbook-src/deepseek.md` §25
- Related: [011](011-implicit-spmd-resharding-all-gathers-and-full-replication.md)
