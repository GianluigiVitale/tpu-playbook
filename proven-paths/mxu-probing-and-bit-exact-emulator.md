---
id: PP-mxu-probing-and-bit-exact-emulator
title: Black-box probing of the TPU MXU arithmetic in JAX and a bit-exact CPU emulator of TPU matmul (v4 / v5e / v6e)
projects: [mxu-numerics]
tags: [layer:model-math, hw:v4, hw:v5e, hw:v6e, stack:jax, stack:pallas, stack:xla]
last-verified: 2026-10-12 on v4, v5e, v6e (jax 0.11.0, libtpu 0.0.44 lock; same bits as libtpu 0.0.39)
---

# MXU probing and a bit-exact matmul emulator

## When to use
You need to know exactly what the hardware computes: explaining cross-generation drift, designing an oracle that can
match TPU bits, or ruling out "the MXU" as a cause. Also a reference for what CPU parity can and cannot match.

## Facts established (all generations unless noted)
- `dot_general` lowers to `convolution(bf16,bf16)->f32` on the MXU.
- Full fp32 products; alignment towards zero inside a group of 4, RNE output rounding (two distinct roundings); ~26-bit
  within-group accumulator; bf16 subnormal inputs flushed to zero; fp16 downcast to bf16; one shared accumulator for
  bf16/fp16/e5m2.
- Within a 128-lane pass the arithmetic is identical on v4, v5e, v6e. Cross-pass order (K > 128) differs: v4 = v5e
  (sequential 128-lane fold), v6e = 256-lane chunks.
- v4's compiled XLA dot equals the 128-lane sequential Pallas kernel exactly on 76/76 blocks.
- v4 megacore on vs per-core: identical at M=256, differs at M=1 and M=8 for K=4096/14336. Single-host v4 microbenchmarks
  must run megacore ON or their bits are not production bits (`--xla_tpu_debug_megacore_fusion_run_on_single_core=true`
  is the flag form of the control).

## Tools
Tracer probes, the bit-exact emulator and an LLO structure checker (stdlib, ~10 s on CPU; select LLO passes by name,
`final_bundles` is pass 71 or 72) ([private notes: mxu-numerics]).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Emulator primary pass | 34,603,008 / 34,603,008 outputs on v4/v5e/v6e (M in {8,256}, N=256) | reported | 2026-10-12 | [private notes: mxu-numerics] |
| Stress refinement R1 | 1,572,864 / 1,572,864 | reported | 2026-10-12 | [private notes: mxu-numerics] |
| Real Llama operands (post hoc group rule) | 18,087,936 / 18,087,936 per generation; wrong-generation placebo 50.5 % | reported | 2026-10 | [private notes: mxu-numerics] |
| Full-width real weights, Pallas P_seq128 | bit-identical across 3 generations on 69/69 dots (84.9M outputs) | reported | 2026-10 | `ergo-private/notes/k5-mxu.md` §2 item 6 |

## Pitfalls
- Fitting the within-group rules took 40+ variants; several mechanism hypotheses died
  ([dead end](../dead-ends/mxu-drift-mechanism-hypotheses.md)).
- A matmul with contraction dimension 1 cannot fill the MXU (it may lower to the VPU): the MXU only helps with a large
  shared contraction dimension.

## Evidence
- `ergo-private/notes/playbook-src/mxu.md` P1, P2, P8; [private notes: mxu-numerics]
- `ergo-private/notes/k5-mxu.md` §2 items 6-7
