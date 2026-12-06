---
id: DE-fit-reduction-order-to-xla-row-sums
title: Fitting a summation order to XLA's f32 row sums (RMSNorm sum of squares, softmax denominator) to reproduce TPU bits on CPU
date: 2026-10-12 (NORMDIFF)
projects: [mxu-numerics]
tags: [layer:model-math, layer:compiler, hw:v4, hw:v5e, hw:v6e, stack:xla, stack:jax]
verdict: dead
---

# Fitting a reduction order to XLA's f32 row sums

## The idea
Cross-generation and CPU-vs-TPU mismatches start in f32 row sums (RMSNorm, softmax), not in the GEMMs
([num-014](../incidents/numerics-parity/014-cross-generation-drift-below-identical-hlo.md)). If a simple order (sequential,
pairwise tree, lane-strided, chunked) reproduced XLA's reduction, a CPU oracle could match TPU bits exactly there.

## What was tried
NORMDIFF (2026-10-12, jax 0.11.0 / libtpu 0.0.44): RMSNorm and softmax bisected into sub-programs, HLO and LLO dumps of
each on v4 and v5e, and candidate summation orders scored against the device sums
([private notes: mxu-numerics]).

## Why it failed
- **No candidate order reproduces the device sums** (`NdSumOrderCandidates = 0`) [measured there].
- The tree is opaque and differs per generation with identical HLO: v4 vs v5e differ on 186/512 sum-of-squares rows
  (<= 2 f32 ulp) and 7,382/16,384 softmax denominators (<= 3 ulp); the RMSNorm statistic by <= 3 ulp; bf16 RMSNorm
  outputs by <= 1 bf16 ulp on 15 of 2,097,152 [measured there]. The optimized HLO of the rsqrt/exp/divide/f32-reduce
  computations was identical for 65/65 programs, while the LLO mnemonic histograms differed for 11/11 compared programs.
- What does work: replace the row sum with a fixed-order sum (`fixed_sum`) on every path that must match bits. With it
  the RMSNorm / softmax rows differ on 0 rows (`NdRmsFsumRowsDiff = 0`, `NdSmsFsumRowsDiff = 0`), and v4 = v5e at
  177,916 / 177,916 model positions (cell L4s). Or compile with `xla_allow_excess_precision=False`, which made the
  layer-0 RMSNorm identical on v4/v5e (`NdRmsNxpIdent = 1`), for parity executables only.

## Cost
One pre-registered sub-study (part of a multi-week research campaign) [reported].

## Revisit only if
XLA documents or exposes its TPU row-reduction tree. Until then, CPU oracles get ulp tolerances on row sums, or both
sides use `fixed_sum`.

## Evidence
- [private notes: mxu-numerics]
  (`NdSumOrderCandidates`, `NdSumsq*`, `NdSumE*`, `NdRms*`, `NdHloKeyEqual`, `NdLloDiffer`); [private notes: mxu-numerics] `fixed_sum` L684
- [private notes: mxu-numerics reproduction evaluation] §2.1, §4 P-10(b)
- Related: [mxu-drift-mechanism-hypotheses](mxu-drift-mechanism-hypotheses.md),
  [full-order-pinning-in-production](full-order-pinning-in-production.md),
  [TOOL-pinned-numerics](../toolbox/kernels.md)
