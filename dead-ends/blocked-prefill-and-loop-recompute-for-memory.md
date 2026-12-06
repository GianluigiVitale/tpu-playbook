---
id: DE-blocked-prefill-and-loop-recompute-for-memory
title: Memory-bounded (blocked) prefill attention and fori_loop recompute to fix long-prompt OOMs on a 32-chip MoE
date: 2026-06-17
projects: [deepseek-v4]
tags: [layer:kernel, layer:model-math, hw:v4-64, stack:jax, stack:tpu-inference]
verdict: dead for that OOM (the wrong term was attacked)
---

# Blocked prefill and loop recompute for memory

## The idea
5-shot prompts OOM'd on 32 chips; the [H,T,T] score matrix looked like the culprit, so tile prefill attention with an
online softmax (and recompute blocks in a `fori_loop`).

## What was tried
PR-B(1) blocked prefill attention (bit-faithful, fp32 1e-7); `fori_loop` blocked recompute; also whole-prompt non-chunked
forwards.

## Why it failed
- The blocker was HBM headroom from ~909 GiB of replicated weights, plus non-attention linear-in-T terms (logits
  [T, vocab], MoE GMM, mHC), not attention activations. 5-shot still failed.
- `fori_loop` blocked recompute was 3.6x slower (232 vs 64 ms/step): loop overhead dominates small terms.
- Whole-prompt forwards OOM-defragged 23 times; small chunks (with cross-chunk history) were both correct and faster.

## Cost
One PR increment, 2026-06-17. [reported]

## Revisit only if
A profile shows attention activations dominate peak HBM. What fixed it: head-sharding the dense attention weights at load
(`DSV4_SHARD_ATTN=1`: 28.41 -> 20.1 GiB/chip, private commits) and sharding the prompt-logprobs gather over all
32 chips (~4.93 -> ~1.25 GiB). Measure what fills HBM (weights vs activations vs KV) before building a memory optimization.

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 22; "Dead ends"
- `ergo-private/notes/k3-deepseek.md` §3 items 6-7; [private notes: deepseek-v4-port] A.1
