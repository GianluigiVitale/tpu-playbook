---
id: DE-pallas-int8-widening-and-dequant-then-dot
title: Hand-written Pallas int8-widening matmul, tpu-inference quantized_matmul_kernel, and XLA dequant-then-dot for quantized weights on v4
date: 2026-10-04 (Qwen); 2026-10-25 (DeepSeek-V4.1 P0)
projects: [qwen3.8-27b, deepseek-v4.1]
tags: [layer:kernel, layer:compiler, hw:v4, stack:pallas, stack:mosaic, stack:xla, stack:tpu-inference]
verdict: dead-on-this-hw
---

# Pallas int8 widening and dequant-then-dot

## The idea
Quantized weights (int8, fp4) halve or quarter weight bytes; widen them to bf16 in a Pallas kernel, use the upstream
quantized matmul kernel, or dequantize with XLA and then dot.

## What was tried and results
| approach | result | label | evidence |
|---|---|---|---|
| Hand-written Pallas int8 widening (Qwen, v4) | ~160 GB/s | reported | [private notes: Qwen3.8-27B] |
| tpu-inference `quantized_matmul_kernel` (v4) | ~30 GB/s (no v4/v5 tuned block table; falls back to 128x128x128) | reported | same; `ergo-private/notes/k5-mxu.md` §3 item 13 |
| XLA materialized dequant (`xla_deq`) | 13.1-13.3 ms vs bf16 12.03 ms (slower than bf16) | reported | `ergo-private/notes/k4-qwen.md` §1c |
| XLA dequant-then-dot, m=16 (V4.1 P0) | int8 3,371 us, fp4 17,197 us vs Pallas in-kernel 472 / 1,034 us | reported | [private notes: deepseek-v4-port] |
| Pallas int8 x int8 (W8A8) on v4 Mosaic | does not compile: `E2001 CompileTimeMosaicUnsupportedRhsType: vector<128x128xi8>` | reported | same |

## Why it failed
Any dequant-then-dot materializes bf16 weights and loses the byte saving; int8 byte loads are slow in v4 Mosaic; the
upstream quantized kernel has no v4 tiles.

## Cost
Microbench rounds in two projects. [reported]

## Revisit only if
New Mosaic int8 support on v4 or tuned v4 tables upstream. Working alternatives: XLA's fused `convolution(bf16, s8)` for
dense W8A16 ([proven](../proven-paths/w8a16-xla-fused-int8-dot-v4.md)); in-kernel decode from int32 containers for MoE
experts ([proven](../proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md)).

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Dead ends" (Pallas int8-widening); `ergo-private/notes/u2-other-repos.md` §2.2
