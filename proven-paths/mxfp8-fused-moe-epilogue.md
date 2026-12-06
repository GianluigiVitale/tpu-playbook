---
id: PP-mxfp8-fused-moe-epilogue
title: Fuse the MoE activation (relu^2) and the MXFP8 activation quant-dequant into the up-projection Pallas kernel epilogue
projects: [amazon-ergo]
tags: [layer:kernel, layer:model-math, hw:v4-64, stack:pallas, stack:jax]
last-verified: 2026-12-03 on v4-64, JAX 0.11.2
---

# MXFP8 fused MoE epilogue

## When to use
A MoE whose expert MLP quantizes the intermediate activation (MXFP8 qdq) between the up and down GEMMs, run as
separate XLA ops around a Pallas grouped GEMM. Each extra op is a small HBM round trip per MoE layer per step; at b1 these
small fusions add up.

## Recipe
- In the up kernel epilogue: relu^2, per-32 block amax, shared exponent, round-to-nearest-even to e4m3 done with
  integer ops, dequantize, write bf16. Keep the unfused path behind a flag (`runtime.mxfp8_fused_epilogue`).
- Prove bitwise equality first (variant_parity: fused vs unfused decode on real weights, same tokens and logits).
- Re-pin any count of lowered rounding ops: the fused path has 2 fewer `reduce_precision` per MoE layer (1 without
  MXFP8 activations). Key the pin table on the knob; do not list it as an "off production" knob once it is the default.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| decode b1 | 22.30 -> 20.99 ms/step (-5.9 %) | measured | v4-64, 2026-12-03 | epi-20261203-181142-r1 |
| decode b16 | 56.61 -> 52.75 ms/step (-6.8 %) | measured | same | same |
| parity | bitwise equal tokens and logits | measured | same | same |

## Pitfalls
- Flipping the default broke 10 CPU tests and the rounding census (they assumed the unfused path); fix by pinning the
  unfused side explicitly in those tests and keying pins on the effective value (fused only with the Pallas MoE).

## Evidence
- `ergo-private` (private history 6b6f746) (default ON), c99d1d9 (rounding pins keyed on the effective fusion); ergo-private/notes/r1-tpu-results.md
