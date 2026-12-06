---
id: DE-aliasing-donation-to-fix-fragmentation
title: Eliminating bf16 in-place copies with sharding pins, inner-jit donation or KV aliasing to fit 128K at dcp=1
date: 2026-07-09
projects: [glm-5.x]
tags: [layer:compiler, layer:sharding, hw:v4-64, stack:jax, stack:xla]
verdict: dead (inert by construction)
---

# Aliasing / donation to fix a fragmentation OOM

## The idea
128K dense bf16 KV at dcp=1 failed with `Attempting to allocate 2.15G. There are 5.54G free. The largest contiguous region
is 2.09G due to fragmentation.` A 161M copy existed; remove it by aliasing so the allocation fits.

## What was tried
L1: `out_shardings` pin; L2: inner-jit donation chain; `GLM_MLA_ALIAS_KV`.

## Why it failed
Inert on metal and proven inert by construction (a CPU agent with a faithful HLO repro): only the outermost jit's donation
counts; a sharding pin is not a layout pin; TPU buffer assignment declined the may-alias at the outer executable. At 96K,
success depended on luck (free contiguous space 114M-157M).

## Cost
~1 day. [reported]

## Revisit only if
The copy is in the outermost executable and its donation can be changed there. Otherwise, when the OOM message says
"largest contiguous region", shrink buffers (fp8 KV, DCP, block size): with DCP fixed the dense 128K gate went 77/77
([proven](../proven-paths/long-context-gates-and-kv-sizing.md)). Donation does matter for peak HBM (+16.4 % without it on
v5e) and only shows on device.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incident 12; "Dead ends" row 2
- [private notes: glm-5.x]; RESEARCH_LOG 2026-07-09 12:50, 14:00, 14:25
