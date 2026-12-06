---
id: DE-dummy-input-precompile
title: Precompiling serving programs on dummy inputs to close a multi-host compile race
date: 2026-06/07
projects: [deepseek-v4]
tags: [layer:compiler, layer:serving, hw:v4-64, stack:jax, stack:xla, stack:tpu-inference]
verdict: dead
---

# Precompile on dummy inputs

## The idea
Warm every bucket at startup with dummy (zeros) inputs so no compile happens during serving.

## What was tried
Dummy-input precompile per bucket on the DeepSeek-V4-Flash multi-host vLLM path; also precompiling around a per-call
`jax.jit(lambda y: y, out_shardings=tgt)` reshard and `copy_to_host_async`.

## Why it failed
XLA picks layouts from the real producer: the dummy-input executable did not match the serving executable, so serving
still compiled live (and the hosts raced). At large buckets the dummy precompile SIGSEGV'd. The per-call reshard built a
fresh data-shaped program every call; `copy_to_host_async` layouts were not reproducible either.

## Cost
Part of the race campaign (live compiles took 9 -> 0 only after the real fix). [reported]

## Revisit only if
Never with dummy inputs. Precompile with the REAL forward output per bucket and fold reshards into an already
precompiled program ([proven](../proven-paths/precompile-everything-no-live-compiles.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incidents 14, 15; "Dead ends"
- [private notes: deepseek-v4-port] L392-396; `ergo-private/notes/k3-deepseek.md` §3 item 2
