---
id: DE-share-binary-between-hosts-as-halt-fix
title: "`JAX_SHARE_BINARY_BETWEEN_HOSTS=1` as the fix for multi-host core halts / launch-id races"
date: 2026-07-07 (GLM); 2026-06 (DeepSeek-V4)
projects: [glm-5.x, deepseek-v4]
tags: [layer:compiler, layer:runtime, hw:v4-64, stack:jax, stack:libtpu]
verdict: dead (as a fix); harmless as a setting
---

# `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` as a halt fix

## The idea
Multi-host halts looked like host binary skew (hosts compiling slightly different executables); sharing one compiled
binary across hosts should remove it.

## What was tried
- GLM: made it the launcher default as "the fix" for the batched-serving core-halt class ([private notes: glm-5.x]).
- DeepSeek-V4: set it against the "different launch id" race.

## Why it failed
- GLM: the clean run was luck; the claim was retracted the same day. The real cause was an out-of-bounds kernel read
  (MLA v2 `pack_new_kv` at kv_len == 512).
- DeepSeek: did not stop the race; the cause was live compiles during serving staggered ~21 s across hosts.

## Cost
GLM: a same-day retraction; DeepSeek: part of a multi-day, thrice-misdiagnosed race. [reported]

## Revisit only if
Never as a root-cause fix. Use a live-compile detector and precompile everything
([proven](../proven-paths/precompile-everything-no-live-compiles.md)); for halts, bisect the kernel
([proven](../proven-paths/kernel-microtests-and-removal-bisection.md)). One clean run is not a validation of a
probabilistic failure (n=20 passed where n=100/200 halted).

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incident 3; "Dead ends" row 1; RESEARCH_LOG 2026-07-07
- `ergo-private/notes/playbook-src/deepseek.md` "Dead ends"; [private notes: deepseek-v4-port]
