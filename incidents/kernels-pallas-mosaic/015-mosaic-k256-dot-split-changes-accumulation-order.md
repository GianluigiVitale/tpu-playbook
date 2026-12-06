---
id: INC-ker-2026-10-11-mosaic-k256-split-order
title: A Pallas in-kernel K=256 dot on v4/v5e is not bit-identical to XLA's dot (Mosaic computes acc + (d_lo + d_hi))
date: 2026-10-11 / 2026-10-11 (characterized)
project: mxu-numerics
tags: [symptom:parity-mismatch, layer:kernel, layer:compiler, hw:v4, hw:v5e, hw:v6e, stack:pallas, stack:mosaic, stack:xla]
status: wont-fix
---

# Mosaic splits a K=256 dot into two 128-deep matmuls

## Context
mxu-numerics order-pinned Pallas matmul kernels ([private notes: mxu-numerics]), shape (M,K,N) =
(256,1024,256), bm = bn = 256, kernel P_chunk256 accumulating one 256-deep dot per step; jax 0.11.0 / libtpu 0.0.44;
v4, v5e, v6e; HLO/Mosaic/LLO dumps analysed 2026-10-11.

## Symptom
28,780 of 65,536 outputs differed from XLA's native dot on v4 and v5e; 0 differed on v6e [measured].

## Root cause
On v4/v5e Mosaic splits the K=256 in-kernel dot into two 128-deep matmuls, pops both and adds them before the f32
accumulate: `acc + (d_lo + d_hi)`. XLA's dot on v4 is a left-linear ascending-K chain of 128-lane passes:
`((acc + d_lo) + d_hi)`. v6e issues one 256-lane matmul instruction, matching its native dot. Confirmed at LLO
instruction level (checks P1-P7 in [private notes: mxu-numerics]).

## How it was attacked
- What worked: dumping HLO, Mosaic and LLO for the Pallas kernels and the default dot on each generation, plus a
  stdlib-only structural checker over the dumps.
- Dead ends: the hypothesis "the tiling alone explains why P_chunk256 reproduces each generation's own native order"
  (true on v6e only).

## Fix
None needed in the compiler. Workaround: accumulate one 128-K chunk per f32 add (bk=128 steps, or explicit per-128
dots). That 128-lane sequential kernel equals v4's compiled XLA dot on 76/76 blocks and is bit-identical across
v4/v5e/v6e on 69/69 full-width real-weight dots [reported].

## Cost
Unknown (part of the LLO analysis work).

## Generalizable rule
Bitwise parity between a Pallas kernel and `jnp.dot` on v4 holds only if the kernel accumulates K in 128-deep f32 steps
in ascending order; otherwise use a ulp tolerance. A bitwise oracle for any 128-step kernel: XLA dot per 128-lane K chunk
(rows padded to >= 8), summed in ascending K with f32 adds.

## Evidence
- [private notes: mxu-numerics] "Pallas order-pin kernels", Q2.2, Q2.9;
  [private notes: mxu-numerics]
- `ergo-private/notes/h3-mxu-misc.md` §A.2; `notes/k5-mxu.md` §2 item 6; `notes/LESSONS.md` §1 item 16
- Related: [004 wrong 256-wide tiles](004-v4-pallas-wrong-results-256-wide-tiles.md),
  [014](014-xla-elides-bf16-rounding-of-pallas-output.md)
