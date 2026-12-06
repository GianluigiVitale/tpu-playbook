---
id: DE-cpu-bitwise-decode-rewrites
title: Decode rewrites that are bitwise on CPU or faster at the primitive but change TPU tokens (fused feature reductions, local LSE merge, global-max attention)
date: 2026-09-19/20
projects: [glm-5.x]
tags: [layer:model-math, layer:collectives, hw:v4-64, stack:jax, stack:xla]
verdict: dead under an exact-token contract
---

# CPU-bitwise / faster rewrites that change TPU tokens

## The idea
Algebraically equivalent rewrites of the decode step: fuse feature-axis reductions into one collective, merge
attention partials with a local log-sum-exp, compute attention with a global max. CPU tests showed bitwise equality or
faster primitives.

## What was tried
| rewrite | result on TPU | label |
|---|---|---|
| Fused feature reductions (Q-a / KV-a / WK / head in one collective) | 0 tokens matched; slower (~122 vs 64 ms) | reported |
| D5 decode local LSE merge | 17/29 tokens (different bf16 rounding path) | reported |
| Kaggle-style global-max attention | primitive 1.2-2.4x faster; tokens differed at index 5 in the verifier (exponent-weight rounding) | reported |

## Why it failed
Bitwise equality on CPU does not transfer to TPU (different fusion and accumulation order); under GLM's exact-token
contract any rounding-path change is a failure. The same happened with prefill row pooling (CPU32 bitwise, TPU max abs
0.016-0.031).

## Cost
Several D-ladder iterations, 2026-09. [reported]

## Revisit only if
The correctness contract is statistical (oracle + near-tie rule) rather than exact tokens vs the previous engine, and the
speed gain is measured in the full step. Always check token identity on TPU, never on CPU.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Dead ends" (D5, fused feature reductions, Kaggle global-max); incident 34
- [private notes: glm-5.x] RESULTS_AND_DECISIONS (frozen perf archive, 2026-09-20)
- `ergo-private/notes/k1-glm-main.md` §B item 2
