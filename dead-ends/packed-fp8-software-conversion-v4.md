---
id: DE-packed-fp8-software-conversion-v4
title: Packed FP8 -> bf16 software conversion (D9) to speed up routed-expert decode on v4
date: 2026-09-19/20
projects: [glm-5.x]
tags: [layer:kernel, hw:v4, stack:pallas, stack:mosaic]
verdict: dead-on-this-hw
---

# Packed FP8 software conversion (D9)

## The idea
v4 has no FP8 arithmetic; routed FP8 expert tiles are converted to bf16 in software inside the kernel. Converting packed
words (several FP8 values per op) should be cheaper.

## What was tried
D9 packed conversion in the grouped routed-expert Pallas kernel.

## Why it failed
~2.5x slower. The existing per-element software conversion was already near its floor: ~43 of 46 us per 3 MB.

## Cost
One D-ladder lever. [reported]

## Revisit only if
On hardware with native FP8 (or fp4) MXU support. For fp4 on v4, the author's `gmm_fp4` `fp4_bf16` bit trick does work
(~1.01-1.15x of int8, [proven](../proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md)): measure decode-only cost per MB once
and treat it as the floor before tuning the GEMM.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Dead ends" (D9); `ergo-private/notes/k1-glm-main.md` §B item 5
- `RESULTS_AND_DECISIONS.md` ([private notes: glm-5.x], research archive of 2026-09-22)
