---
id: DE-from-scratch-engine-before-bring-up
title: Building a JAX model / engine from scratch before checking for (and bringing up on) the existing serving path
date: 2026-06-13 (DeepSeek-V4 audit)
projects: [deepseek-v4]
tags: [layer:model-math, layer:agent-workflow, hw:v4-8, stack:jax]
verdict: dead as a first step; a rewrite after bring-up can be right
---

# From-scratch engine before bring-up

## The idea
Write a clean JAX implementation of the model on a v4-8 and grow it into a serving engine.

## What was tried
Only planned, not built: the original DeepSeek-V4 plan (2026-06-13) was to build the model in JAX from scratch on a
v4-8. A line-cited existing-work audit of upstream and team branches overturned it before any code was written
([private notes: deepseek-v4-port], `docs/05-existing-work-audit.md`).

## Why it failed
The upstream vLLM/torchax path for the architecture (DSV4, also Kimi-K2.6) already existed in tpu-inference. The audit
rated the existing work at ~22 % toward a correct v4 run and ~50 % scaffolding: the DSV4 MLA `forward()` was a no-op stub,
the v4 kernels raised `NotImplementedError`, and the only positive accuracy number bypassed that forward. Finishing and
v4-enabling the existing path was cheaper than duplicating it; the first full 32-chip run followed on 2026-06-14
(working notes, deepseek incident 8).

## Cost
Only the audit; the pivot "avoided weeks of duplicate work". [reported]

## Revisit only if
The existing path has been brought up, an oracle exists, and a measured structural bottleneck condemns it: that is how
the GLM native rewrite was justified (vLLM TP-32 path 3.3-3.5 tok/s -> native 14.3 tok/s;
[proven](../proven-paths/ws32-2d-all-chips-every-layer.md)). Start with first light on the existing stack
([proven](../proven-paths/first-light-on-existing-serving-stack.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` "Dead ends" (docs/05); working-notes incident 3
- `ergo-private/notes/METHODOLOGY.md` §1 (DeepSeek-V4 row)
