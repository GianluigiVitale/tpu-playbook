---
id: INC-ker-2026-10-03-int8-byte-load-widen-slow
title: Pallas int8 weight kernels on v4 are 5x slower than they should be: Mosaic int8 byte loads/widening are the bottleneck
date: 2026-10-03 / 2026-10-25
project: qwen3.8-27b, deepseek-v4.1
tags: [symptom:slow, layer:kernel, hw:v4, stack:pallas, stack:mosaic, stack:xla, stack:tpu-inference]
status: fixed
---

# Mosaic int8 byte-load widening is slow on v4

## Context
1. Qwen3.8-27B W8A16 on v4, 2026-10-03/04: a hand-written Pallas kernel widening int8 tiles in VMEM
   (`tests/perf/w8a16_pallas.py`) vs tpu-inference `quantized_matmul_kernel` vs XLA.
2. DeepSeek-V4.1 P0, 2026-10-25, one v4 chip, jax 0.11.2 / libtpu 0.0.48: expert-format microbenchmark, E=32 experts per
   call (to exceed the 128 MiB CMEM), up W[5120x2304].

## Symptom
1. Pallas int8 widening reached ~160 GB/s; tpu-inference `quantized_matmul_kernel` (bf16 x int8, 128 tiles, batch padded
   to 128) 30 GB/s [measured].
2. int8 Pallas with byte loads: 2377 us at m=16 vs 750 us for bf16 XLA [measured]. Removing the scale multiply only gave
   2284 us (4 %), so the scale was not the cost.

## Root cause
Loading and widening int8 bytes in Mosaic on v4 is slow: byte-granular weight loads, not HBM bandwidth or scaling,
bound the kernel (established by the ablation and by the int32-container result below). The hardware-level explanation
is not established (u4 notes the v4 VPU has no bf16 ALU).

## How it was attacked
- What worked: ablation variants (FLOOR without scale; int32 container; fp4 bits; SWAR) each timed best of 3 x 30 after
  warmup, all checked bit-exact against an identity input first.
- Dead ends: tpu-inference `quantized_matmul_kernel` on v4; XLA dequant-then-dot (materializes bf16: int8 3371 us, fp4
  17197 us at m=16).

## Fix
- (2) Store weights as int32 words holding 4 int8 and unpack with shl/sar: 472 us at m=16 (~850 GB/s of weights), 5x
  faster, 0.62-0.70x the bf16 time at m <= 64 [reported]; later (P1, 2026-10-26) packing the UE8M0 scales 4 per int32
  took dense int8 from 386 to 245 us [reported, `p1-tpu-kern.md`].
- (1) Use XLA instead: XLA fuses the s8 operand into the dot (`convolution(bf16, s8) -> f32`), 1.99-2.11x at M=8..64,
  serving c1 52.9 -> 82.9 tok/s (opt-in because of a 1/9 quality-gate failure) [reported].

## Cost
Unknown.

## Generalizable rule
On v4, do not load int8 (or packed sub-byte) weights byte-wise in Pallas: use int32 containers and integer unpacking, or
let XLA fuse an s8 operand into the dot. Benchmark against XLA's fused s8 dot before writing a quantized Pallas matmul.

## Evidence
- [private notes: deepseek-v4-port] "Goal B" and "What the numbers mean" (private commit);
  [private notes: deepseek-v4-port] line ~8 (scale packing, private commit)
- [private notes: Qwen3.8-27B] lines ~487-488
- `ergo-private/notes/playbook-src/deepseek.md` §30; `notes/playbook-src/qwen.md` proven path 6 and dead ends;
  `notes/h2-moe-qwen.md` §2 table; `notes/LESSONS.md` §2 item 8
- Related: [005 E2001](005-mosaic-e2001-fp8-int8-matmul-rhs-rejected-on-v4.md),
  [case study deepseek-v4.1](../../case-studies/deepseek-v4.1.md)
