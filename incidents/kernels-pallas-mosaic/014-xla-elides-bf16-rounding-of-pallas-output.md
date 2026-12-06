---
id: INC-ker-2026-10-11-bf16-rounding-elided-at-pallas-boundary
title: An astype(bf16) on a Pallas kernel's f32 output was silently dropped by XLA (excess precision), so consumers saw f32 values
date: 2026-10-11 / 2026-10-12 (mxu); re-seen 2026-10-26 (deepseek-v4.1)
project: mxu-numerics, deepseek-v4.1
tags: [symptom:parity-mismatch, symptom:silent-failure, layer:compiler, layer:kernel, hw:v4, hw:v5e, hw:v6e, stack:xla, stack:pallas, stack:jax]
status: fixed
---

# XLA elides the bf16 round trip around a Pallas custom call

## Context
1. mxu-numerics, ORDER-ISO experiment ([private notes: mxu-numerics]): pure-JAX Llama-3.1-8B, one v6e chip,
   arms with order-pinned Pallas matmuls (pin128, pin256) vs XLA arms; jax 0.11.0 / libtpu 0.0.44; 2026-10-11. Then
   XGEN-PIN on v4/v5e/v6e, 2026-10-12.
2. DeepSeek-V4.1 `gmm_fp4` backend "split" precision mode (hi/lo bf16 split for fp32-class parity), 24 v4 chips,
   jax 0.11.2, 2026-10-26.

## Symptom
1. The pre-registered H1 ("pinned order flips the next token more than the null") passed its threshold but gate G2
   failed. The Pallas arms had 0 exact bf16 ties in 177,916 positions (margins off the bf16 grid) and flipped 50 % of
   ties vs 23 % in the null.
2. The `lo` half of the split was 0 on TPU, so the "fp32-class" mode was not.
3. Grid check (ORDER-ISO, v6e): the Pallas arms' top-2 margins were on the bf16 grid at only 0.02 % of positions; every
   XLA arm at 100 % [measured there] ([private notes: mxu-numerics] L483-484).

## Root cause
XLA's excess-precision optimization removes an f32->bf16->f32 convert pair, including the `.astype(bf16)` applied to a
Pallas custom call's f32 output, so downstream ops consume unrounded f32. Confirmed in (1) by the tie-rate analysis and
by HLO comparison with and without `xla_allow_excess_precision=False` (same-generation programs differ by reduce-precision
ops in RoPE, residual->norm statistic and SiLU), and in (2) by the zero `lo` term.

## How it was attacked
- What worked: an exact-tie-rate check on logits (a one-line detector for elided bf16 rounding); compiling with
  `compiler_options={"xla_allow_excess_precision": False}`; HLO diffs of the two compilations.
- Dead ends: reading the H1 excess as an order effect (withdrawn).

## Fix
Make the rounding explicit with `lax.reduce_precision(y.astype(f32), exponent_bits=8, mantissa_bits=7).astype(bf16)`,
which cannot be elided as a convert pair (mxu XGEN-PIN Amendment 1, `9d42b15`; DSV4.1 [fork commit]), or compile with
`xla_allow_excess_precision=False`. After the fix XGEN-PIN agreement was unchanged (16,550 = 16,550) and the H1 claim was
withdrawn as an order effect [reported].

Gate added with the fix (XGEN-PIN Amendment 1, 2026-10-12, before any non-pilot data): **XG = both top-2 logits on the
bf16 grid** at every scored position, plus a `C2raw` rung (plain cast) kept beside `C2` (`reduce_precision`). Result
[measured there, all three generations]: `C2raw` was on the grid (`XpinXsixGridPct = 1.0`) yet differed from `C2` at
152,928 / 177,916 positions (`XpinXsixDiff`), first divergent at the layer-0 attention-output shard combine (`o@0`) in
60/60 hashed rows (`XpinXsixShardRows`). The pre-registered X6 decision came back "other": the plain cast does change
numerics, but not only by leaving values off-grid (see [compiler 007](../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md)
caveat; the same 152,928 count is gate N1's, [compiler 020](../compiler-xla-compile/020-debug-observer-changes-executable.md)).

## Cost
One pre-registered experiment's headline reading withdrawn (mxu); unknown for DSV4.1.

## Generalizable rule
Every rounding the reference requires (bf16 boundaries, kernel outputs, activation quantization) must be forced with
`reduce_precision` or verified bit-level on TPU; a plain `astype` chain may be optimized away. "Zero exact ties" or
"bf16 outputs off the bf16 grid" is the cheap detector: gate on both. When comparing kernels,
match each arm's output dtype and rounding and check exact-tie rates before interpreting token-flip rates.

## Evidence
- [private notes: mxu-numerics] (XGEN-PIN Amendment 1); [private notes: mxu-numerics] `_rnd`, `mm` docstring, `NXP_OPTIONS`
- [private notes: mxu-numerics] line ~745 (Item 3, ties) and ~365-386 (excess precision)
- [private notes: tpu-inference fork] ("XLA folded the bf16 round trip, lo was 0 on TPU")
- `ergo-private/notes/playbook-src/mxu.md` §30; `notes/h3-mxu-misc.md` §A.1
- [private notes: mxu-numerics] "Amendment 1"
  (L479, gate XG, rung `C2raw`, decision X6); [private notes: mxu-numerics] (`XpinXsix*`);
  [private notes: mxu-numerics]; [private notes: mxu-numerics reproduction evaluation] §4 P-1
- Related: [022 standalone-equal kernel differs in-model](022-standalone-equal-kernel-differs-in-model.md),
  [015 Mosaic K=256 split](015-mosaic-k256-dot-split-changes-accumulation-order.md),
  [case study mxu-numerics](../../case-studies/mxu-numerics.md)
