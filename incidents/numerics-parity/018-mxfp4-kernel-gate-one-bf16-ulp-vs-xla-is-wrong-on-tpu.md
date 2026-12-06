---
id: INC-num-2026-12-02-mxfp4-kernel-gate-one-ulp-vs-xla-wrong
title: MXFP4 kernel gate "<= 1 bf16 ulp vs XLA" failed 24 of 100 configs although the kernel was as accurate as XLA
date: 2026-12-02 / 2026-12-03
project: amazon-ergo
tags: [symptom:parity-mismatch, layer:kernel, layer:evaluation, hw:v4-64, stack:pallas, stack:jax, stack:xla]
status: fixed
---

# A bf16-ulp distance to XLA is not a correctness criterion on TPU

## Context
ergo-tpu-v4-64 `gate_mxfp4` on w0 of v4-64, 100 configs, 29 min, jax 0.11.2, libtpu 0.0.48.1. Pallas MXFP4 grouped matmul
against an XLA reference on random inputs.

## Symptom
Identity check (exact decode, full row coverage) passed everywhere. The random-input check failed 24 configs on
"<= 1 bf16 ulp vs XLA": observed 1.5 to 16 ulp, and 5e33 ulp on one near-zero output [measured]. Those configs had the
SAME error against an f64 reference as the passing ones.

## Root cause
TPU accumulation order differs between the Pallas kernel and XLA's dot, so two correct results differ by several
bf16 ulp; ulp distance explodes where the output is near zero (cancellation). The gate measured agreement between two
roundings, not error.

## How it was attacked
- What worked: comparing each side to an f64 reference; both had equal error.
- Dead ends: treating the failures as kernel bugs (identity gate already proved decode exact).

## Fix
Criterion replaced by an f64 forward-error bound: |y - y_f64| <= c * eps * (|x| @ |w|) (error normalised by the
magnitude sum, not by the output), commit d828e8b. Re-run (MX1 gate r2, 5 hosts sharded): PASS
100/100 under the new bound (bound_ratio <= 0.5; max 16 ulp vs XLA, within bound) [measured].

## Cost
29 min gate run on one TPU host, plus an analysis detour [measured].

## Generalizable rule
Gate kernels on forward error against a higher-precision reference, normalised by |x|@|w|, never on ulp distance to
another TPU implementation; keep an exact identity gate for the decode step.

## Evidence
- `ergo-private @ d828e8b` ("gate_mxfp4: random-input criterion vs f64 forward-error bound")
- `ergo-private/notes/r1-tpu-results.md` row "L1 MXFP4 gate"
- Related: [012](012-fp32-parity-floor-from-bf16-roundings-in-mxfp4-gmm.md), [proc 003](../process-agents-evaluation/003-bitexact-parity-below-floor.md),
  [../../proven-paths/pre-declared-gate-from-reference-noise.md](../../proven-paths/pre-declared-gate-from-reference-noise.md)
