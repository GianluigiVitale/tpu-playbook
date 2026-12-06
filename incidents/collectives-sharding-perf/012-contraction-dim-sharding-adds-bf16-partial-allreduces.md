---
id: INC-coll-2026-10-26-contraction-dim-sharding-adds-bf16-partial-allreduces
title: ~1.4x the official bf16 error in 28 layers; head-TP sharding split a contraction dim and GSPMD added bf16 partial all-reduces
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:parity-mismatch, layer:sharding, layer:collectives, hw:v4-64, stack:xla, stack:jax, stack:tpu-inference]
status: fixed
---

# Head-TP placement split a contraction dim: hidden bf16 partial all-reduces

## Context
DeepSeek-V4.1 on 24 v4 chips, tpu-inference fork, V4.1 audit at fork commit (2026-10-26). The engine had a
"fixed" reduction mode (`DSV41_TP_REDUCE=fixed`: f32 partials, gather, sum in shard order) for TP reductions.

## Symptom
About 1.4x the official bf16 error in 28 layers, with ~40 % of elements differing [reported]. A bit-identity probe had
passed, but it ran on a config with no ratio-1 layer, so it never exercised these weights.

## Root cause
`_HEADTP` gave `P(None,'model')` to `[out,in]` compressor/indexer weights, i.e. it sharded the contraction (`in`)
dimension. GSPMD then emits 4 bf16 partial dots plus an all-reduce that the "fixed" reduction path does not cover:
an extra collective with uncontrolled order and precision.

## How it was attacked
- What worked: a two-verifier audit (38 items) reading the sharding specs and the emitted collectives.
- Dead ends: the bit-identity probe on a config lacking that layer type (false pass).

## Fix
Replicate those weights (<= 5 MB/layer) or shard as `('model', None)`: done in fork commit (2026-10-26, on a fork branch, "replicate the compressor/indexer _plain projections (audit item 1)"). Note: the fork's perf branch
still carries the old `_HEADTP` list. Census rule adopted in Ergo `LESSONS.md` §1 item 5: any bf16 all-reduce fails.

## Cost
unknown (found in audit before release claims) [reported].

## Generalizable rule
Sharding a contraction dim silently adds a reduction whose order and precision you do not control. Census the optimized
HLO for every all-reduce (operand / reducer / result dtype) and validate on a config containing every layer type.

## Evidence
- [private notes: deepseek-v4-port] item 1
- [private notes: tpu-inference fork] (DSV4.1 serving module, `_HEADTP`)
- `ergo-private/notes/playbook-src/deepseek.md` §38; `ergo-private/notes/h2-moe-qwen.md` §3 item 3; `ergo-private/notes/LESSONS.md` §1 item 5
- Related: [011](011-implicit-spmd-resharding-all-gathers-and-full-replication.md), `incidents/numerics-parity/`
