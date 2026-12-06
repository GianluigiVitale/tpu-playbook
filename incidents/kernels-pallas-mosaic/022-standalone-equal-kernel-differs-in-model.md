---
id: INC-ker-2026-10-11-standalone-equal-kernel-differs-in-model
title: A Pallas matmul bitwise equal to XLA's standalone dot changed the model's logits at 100% of positions
date: 2026-10-11 (ORDER-ISO gate G2, v6e) / 2026-10-12 (excess-precision part isolated, XGEN-PIN X5)
project: mxu-numerics
tags: [symptom:parity-mismatch, symptom:silent-failure, layer:kernel, layer:compiler, hw:v6e, hw:v4, hw:v5e, stack:pallas, stack:xla, stack:jax]
status: mitigated
---

# A kernel equal to XLA standalone is not equal in the model

## Context
mxu-numerics ORDER-ISO: pure-JAX Llama-3.1-8B, one v6e chip, 177,916 teacher-forced positions; the XLA projections were
swapped for the order-pinned Pallas kernel `P_chunk256` (arm `pin256`); jax 0.11.0 / libtpu 0.0.44. Pre-registered gate
G2 expected `pin256` logits == XLA logits because the kernel reproduced v6e's own dot order.

## Symptom
- Standalone, `P_chunk256` was bitwise equal to XLA's dot on 24 of 25 shapes [measured there].
- In the model, logits differed at **177,916 / 177,916 positions** (`G2_pin256_equals_xla.frac = 1.0`, 813 argmax
  flips) [measured there].

## Root cause
Two parts, neither in the kernel's arithmetic:
1. Excess precision: XLA removed the bf16 round trip around the custom call
   ([014](014-xla-elides-bf16-rounding-of-pallas-output.md)). With `xla_allow_excess_precision=False` on both arms the
   **hashed** executables became identical (35,734 / 35,734 positions, `XpinXfiveNxpHashedIdent`).
2. Fusion context: the **plain** executables still matched at only 15.4 % of positions
   (`XpinXfiveNxpPlainIdentPct = 0.154`). Replacing an XLA dot with a custom call changes how the surrounding
   elementwise ops and row sums fuse, and that moves bits downstream.

Contrast on v4 (XGEN-PIN layer probe M1-M4): XLA's **in-model** dot equals the standalone dot at every M from 8 to 512
and every projection; no convert-fusion, producer-fusion (RMSNorm into q/k/v, gate/up) or `lax.scan` loop-context
effect. On v6e convert fusion appeared in 1 cell [measured there]. So on v4 a disputed XLA matmul can be replayed
standalone from captured operands; a swapped-in kernel still changes its neighbours.

## How it was attacked
- What worked: per-op checksums in plain vs hashed executables (first differing op names the place); compiling both arms
  with excess precision off to split "rounding" from "fusion".
- Dead ends: reading G2's failure as an order effect of the kernel.

## Fix
Not a kernel fix. Round every kernel output explicitly (`lax.reduce_precision`), and compare kernels in-model by per-op
checksums in the compiled program, not by standalone equality.

## Cost
One pre-registered gate failed; the ORDER-ISO H1 reading was withdrawn [reported].

## Generalizable rule
Never infer in-model equality from standalone kernel equality. Swapping a kernel changes the program around it; prove
equality on the compiled model (per-op checksums or logits), with output roundings forced on both arms.

## Evidence
- [private notes: mxu-numerics]:
  [private notes: mxu-numerics] (`gates.G2_pin256_equals_xla`);
  [private notes: mxu-numerics] (`XpinXfiveNxpHashedIdent`, `XpinXfiveNxpPlainIdentPct`);
  [private notes: mxu-numerics] (`layerprobe.per_gen.v4.mechanisms`, per k8 §2.3);
  [private notes: mxu-numerics] `stage_layerprobe` L1605
- [private notes: mxu-numerics reproduction evaluation] §2.3, §4 P-2
- Related: [014](014-xla-elides-bf16-rounding-of-pallas-output.md),
  [../compiler-xla-compile/007](../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md),
  [../compiler-xla-compile/020](../compiler-xla-compile/020-debug-observer-changes-executable.md),
  [015](015-mosaic-k256-dot-split-changes-accumulation-order.md), [case study mxu-numerics](../../case-studies/mxu-numerics.md)
