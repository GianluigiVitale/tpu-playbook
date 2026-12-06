---
id: INC-coll-2026-06-16-batched-decode-slower-than-single-sequence
title: Batched decode (16 sequences) ran 2.3x slower in wall time than single-sequence on 32 chips
date: 2026-06-16 / 2026-06-16
project: deepseek-v4
tags: [symptom:slow, layer:serving, layer:collectives, hw:v4-64, stack:vllm, stack:tpu-inference]
status: wont-fix
---

# Batched decode slower than single-sequence on 32 chips

## Context
DeepSeek-V4-Flash on v4-64 (32 chips), vLLM/tpu-inference fork, jax 0.10.1, libtpu 0.0.41; GSM8K generation, 2026-06-16.

## Symptom
`max_num_seqs=16` ran at 13.9 tok/s against ~31.5 tok/s single-sequence: 2.3x slower despite 13x fewer steps [reported].

## Root cause
High per-step latency at 32-chip scale (comm/MoE-bound step), plus prefill serialized through
`max_num_batched_tokens=32`; raising it OOMs HBM (see `RuntimeProgramAllocationFailure` at 128, fragmentation).

## How it was attacked
- What worked: an end-to-end A/B of batch sizes on the real workload.
- Dead ends: batching as a throughput lever on this config.

## Fix
None: single-sequence kept for generation; recorded as a measured null.
Contrast (do not generalize either way): GLM-5.2 on the vLLM path (`6c2b1580`), after a kernel OOB fix, gave 32.9 tok/s aggregate vs 0.92 single
stream (35x); DSV4.1 per-request ITL stayed ~237-239 ms from b1 to b16 (aggregate scaled) [reported].

## Cost
unknown.

## Generalizable rule
Do not assume batching helps a comm-bound multi-host MoE whose prefill is serialized through a small token budget;
measure tok/s at batch 1/8/16 on the real engine before choosing a serving shape.

## Evidence
- [private notes: deepseek-v4-port] ("batched decode is NOT a throughput win")
- `ergo-private/notes/playbook-src/deepseek.md` §23, §24, dead ends; `playbook-src/glm.md` Proven paths ("Batched serving after the OOB fix")
- [private notes: deepseek-v4-port] §5 (API sweep)
- Related: [005](005-host-overhead-dominates-decode-step.md), `case-studies/deepseek-v4.md`
