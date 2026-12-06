---
id: INC-num-2026-10-26-fp32-parity-floor-from-bf16-roundings-in-mxfp4-gmm
title: fp32 per-layer parity could not get below ~1e-3 rel on MoE because the MXFP4 grouped matmul rounded to bf16 four times
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:parity-mismatch, layer:kernel, layer:evaluation, hw:v4, hw:v4-64, stack:pallas, stack:jax, stack:xla]
status: fixed
---

# An fp32 parity mode must not inherit the kernel's bf16 roundings

## Context
DSV4.1 P3 lane p3-gaps, a fork branch of the tpu-inference fork, TPU w0, real experts of L0/1/2/20,
teacher-forced on fp32 (no quant) official dumps, 2026-10-26. Deployed kernel: `gmm_fp4` (MXFP4 weights decoded in VMEM,
bf16 MXU).

## Symptom
fp32 per-layer gates held for attention (<= 1.2e-6) but MoE and layer-h sat at ~1e-3 rel (TPU gmm_fp4
1.54-3.00e-3) [reported]. Under that "bf16 floor" a real kernel bug could hide.

## Root cause
The floor was the four bf16 roundings inside gmm_fp4 (lhs, w1/w3 outputs, SwiGLU product h, w2 output), not the bf16
lhs alone (5-19 % of the floor at L0-L2, 79 % at L20). Confirmed by CPU oracle variants that add only those casts: the
`all4` variant matches the TPU to 6.7e-7..1.0e-4.

## How it was attacked
- What worked: CPU oracle variants adding one bf16 cast at a time (`in`, `in_h`, `all4`) and matching the TPU against
  each; jnp fp32 dequantized experts at HIGHEST on TPU gave 1.3e-7..5.5e-7.
- Dead ends: a plain bf16 round trip to build the hi/lo split was folded by XLA (lo = 0; log `split_tpu_v1_lo_folded`),
  see compiler 007.

## Fix
`DSV41_GMM_FP4_PRECISION=split` (fork commits): e2m1 x e8m0 weights are exact in bf16, so each lhs is
split into bf16 hi + lo via `reduce_precision`, both grouped matmuls run with f32 outputs. MoE rel 1.39e-6..2.77e-6;
bf16 default path bit-identical to before (8/8, single-chip and EP4); 2x expert cost, parity mode only.

## Cost
About one lane-night (p3-gaps, ~2026-10-26 03:20Z start) [estimate].

## Generalizable rule
Give every low-precision kernel an exact-ish parity mode (hi/lo operand split, f32 outputs) so per-layer fp32 gates can
be tight (< 1e-5); prove the default path stays bit-identical when the mode is off.

## Evidence
- [private notes: deepseek-v4-port] §1; attention 7e-7..1.2e-6 and layer h 1.2e-3..2.6e-3 from [private notes: deepseek-v4-port]
- `ergo-private/notes/k3-deepseek.md` §1.5; `ergo-private/notes/LESSONS.md` §8 item 8
- Related: [../kernels-pallas-mosaic/014-xla-elides-bf16-rounding-of-pallas-output.md](../kernels-pallas-mosaic/014-xla-elides-bf16-rounding-of-pallas-output.md), [../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md](../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md),
  [005](005-end-to-end-tolerances-on-random-weights.md), [../../proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md](../../proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md)
