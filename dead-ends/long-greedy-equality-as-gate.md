---
id: DE-long-greedy-equality-as-gate
title: Long greedy-output equality (across hardware, backends, batch sizes or runs) as the pass/fail correctness test
date: 2026-06 .. 2026-10
projects: [study-a, mxu-numerics, qwen3.8-27b, deepseek-v4.1]
tags: [layer:evaluation, layer:serving, hw:v5e, hw:v6e, hw:v4, stack:vllm]
verdict: dead as a gate
---

# Long greedy equality as a correctness gate

## The idea
A correct port should produce the same 512-token greedy completion as the reference (or as itself on another run).

## What was measured
| comparison | result | label | evidence |
|---|---|---|---|
| vLLM-TPU v6e greedy, continuous batching, run-to-run | 29.6 % exact (520 prompts; first divergence median ~70 tokens); batch 1: 64/64 | reported | [private notes: study-a] |
| Same checkpoint + hardware, JAX vs torch backend (Llama-70B BF16) | 44.9 % exact (1,014/2,257) | reported | [private notes: study-a] |
| GPU -> TPU, v5e <-> v6e (bf16) | ~71-72 % of 512-token completions differ | reported | [private notes: study-a] |
| Serving floors on v6e (of 2,257 prompts) | batch 64 vs 8: 1,624 differ; backend: 1,671; FP8 vs BF16: 2,120 | reported | `ergo-private/notes/playbook-src/mxu.md` P9 |
| Quantized serving, same config | two reproducible outcomes, 1,853 (FP8) / 2,046 (INT8) rows differ | reported | `ergo-private/notes/k5-mxu.md` §3 item 16 |

## Why it failed
Correct engines differ on ~55-72 % of long greedy completions because one near-tie flip cascades; bf16 serving is not
batch-invariant.

## Cost
Mis-framed comparisons across several studies. [reported]

## Revisit only if
Bit-pinned deterministic mode is on ([proven](../proven-paths/pinned-order-deterministic-serving.md)). Otherwise gate on
teacher-forced logprobs and short greedy prefixes with near-tie excuses, scoring every token against an fp32 oracle
([proven](../proven-paths/hf-fp32-oracle-score-every-token.md)). Log the effective dtype of every cache (a "BF16" config
silently used an fp8_e5m2 KV cache).

## Evidence
- [private notes: shared-pod infra] §3; `ergo-private/notes/playbook-src/ops-infra.md` incident 31
- `ergo-private/notes/playbook-src/mxu.md` incidents 14, 15
