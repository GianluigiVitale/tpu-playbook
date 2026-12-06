---
id: INC-ker-2026-08-29-fused-ep-moe-ep1-drift
title: Log-prob drift 0.066 localized to the fused EP MoE Pallas kernel at expert-axis size 1 (0.0155 off a dense reference)
date: 2026-08-29 / 2026-08-29
project: qwen-flash-v6e
tags: [symptom:drift, symptom:parity-mismatch, layer:kernel, hw:v6e, stack:pallas, stack:tpu-inference, stack:vllm]
status: mitigated
---

# Fused EP MoE Pallas kernel off the reference at EP=1

## Context
qwen-flash-v6e: Qwen3.8-Flash-Next-FP8 on v6e-8 via vLLM + tpu-inference TorchAX path; registered runner on a tiny fixture
(4 layers, 512 hidden); tpu-inference fused MoE backend with expert axis size 1; 2026-08-29.

## Symptom
Depth-4 runner log-prob error 0.0662 vs the official CPU reference, while router logits and top-2 expert IDs were exact.
Swapping only the fused MoE output moved log-probs by 0.0675 [measured].

## Root cause
The fused routed-expert Pallas kernel's output differed by 0.0155 from the official CPU result on the same input and
routes; a dense bf16 TPU MoE matched within 1.2e-4; GDN contributed only 1.8e-4 (0.0038 log-prob) [measured]. Why the
kernel differs at EP=1 (internal accumulation, dtype or a bug): unknown.

## How it was attacked
- What worked: a layer-2 same-input bridge: feed identical captured inputs into reference and candidate and swap one
  component at a time (GDN, fused MoE, dense MoE), each against the official CPU reference.
- Dead ends: unknown.

## Fix
Patch `0003-fused-moe-ep1-reference-fallback.patch`: use tpu-inference's own MoE reference when EP == 1; error fell
0.0662 -> 0.0050 [measured]. EP > 1 stays on the Pallas kernel (not re-validated here).

## Cost
About 0.5 day [reported].

## Generalizable rule
When logits drift, run a same-input swap of each block against the reference to localize to one kernel in one run.
Do not assume a fused Pallas kernel is numerically equivalent to the dense path at degenerate mesh sizes (axis size 1).

## Evidence
- [private notes: qwen-flash-v6e] (localize; `HANDOFF.md` layer-2 bridge bullet), [private commit] (fallback);
  [private notes: qwen-flash-v6e]
- `ergo-private/notes/playbook-src/qwen.md` §A3; `notes/k4-qwen.md` (dense reference MoE)
- Related: [case study qwen-flash-v6e](../../case-studies/qwen-flash-v6e.md)
