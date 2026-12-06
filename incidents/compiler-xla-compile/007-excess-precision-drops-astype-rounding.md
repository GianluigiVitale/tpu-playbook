---
id: INC-xla-2026-10-12-excess-precision-drops-astype-rounding
title: XLA silently drops f32->bf16->f32 astype round trips, so required bf16 roundings never happen
date: 2026-10-11 (mxu ORDER-ISO, inferred) / 2026-10-12 (HLO-established); 2026-11-09 (torch_xla harness)
project: mxu-numerics, amazon-ergo, other
tags: [symptom:parity-mismatch, symptom:drift, symptom:silent-failure, layer:compiler, layer:model-math, hw:v4, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:torch-xla, stack:pallas]
status: mitigated
---

# XLA silently drops f32->bf16->f32 astype round trips, so required bf16 roundings never happen

## Context
- mxu-numerics (a study worktree): pure-JAX Llama-3.1-8B forward harnesses (ORDER-ISO, XGEN-PIN,
  NORMDIFF) on v4/v5e/v6e, jax 0.11.0 / libtpu 0.0.44, 2026-10-11/12.
- a torch_xla harness: torch_xla 2.8 / libtpu 0.0.17 on v4, 2026-11-09.

## Symptom
- ORDER-ISO (v6e): the Pallas arms' logits were on the bf16 grid at only 0.02% of positions (XLA arms: 100%) and had
  0 exact top-2 ties in 177,916 positions, though the harness casts the Pallas f32 output with `.astype(bf16)`; this
  broke every exact tie (flip 50% vs 23% in the null) and faked an "order effect" [measured]. The artifact evaluation
  (k8 P-1) records this as an elided round trip; the research log states it as inferred from tie and grid counts with
  the HLO not checked. Caveat: the later pre-registered XGEN-PIN X6 test came back "other" (plain cast on the grid but
  differing from forced rounding at 152,928 positions, the same count as an instrumentation effect, not investigated).
- ORDER-ISO G2: a Pallas kernel equal to XLA's standalone dot on 24/25 shapes differed in-model at 100% of positions;
  with excess precision off the hashed executables became identical (35,734/35,734), the plain ones only 15.4%; the rest
  is fusion context [measured, k8 P-2].
- torch_xla: f32 -> bf16 -> f32 cast rounding "does nothing on TPU"; bf16 autocast may keep intermediates in f32.

## Root cause
XLA's default `xla_allow_excess_precision=true` lets the compiler remove convert pairs (f32->bf16->f32) and keep values
in f32. Established at HLO level (2026-10-12, NORMDIFF): the same-generation programs L0 vs L0nxp (excess precision
off) differ by reduce-precision/rounding ops in RoPE, the residual-to-ln2 statistic and SiLU. The per-executable option
is accepted on v4, v5e and v6e and made the v4/v5e layer-0 RMSNorm identical (`NdRmsNxpIdent=1`).

## How it was attacked
- What worked: compile per executable with `compiler_options={"xla_allow_excess_precision": False}` (probe
  `nxp_supported()`), canonicalized HLO diffs counting convert round trips, explicit rounding with
  `lax.reduce_precision(y.astype(f32), exponent_bits=8, mantissa_bits=7).astype(bf16)` (cannot be elided as a convert pair).
- Dead ends: interpreting token-flip rates without first checking exact-tie rates and output dtype/rounding per arm.

## Fix
- mxu: [private notes: mxu-numerics] `NXP_OPTIONS = {"xla_allow_excess_precision": False}` passed to `.lower().compile()`,
  and `_rnd()` uses `reduce_precision` for every required rounding (L4a rung). ORDER-ISO H1 reading withdrawn.
- torch_xla harness: quantization by arithmetic qdq, not casts (a cast-based qdq mode is invalid on TPU).

## Cost
A headline experimental reading (H1) withdrawn [reported]; torch_xla harness design change [reported].

## Generalizable rule
Never rely on `astype` chains to round on TPU. Force each rounding the reference requires with `lax.reduce_precision`
(or compile with excess precision off), gate "bf16 outputs are on the bf16 grid" (zero exact ties or off-grid values
signal an elided rounding), and bit-test on TPU that each numerics flag actually changes the compiled
program (a "fp32 head" flag in another project changed nothing; its cause was not recorded).

## Evidence
- [private notes: mxu-numerics] L166 (`NXP_OPTIONS`), L511-513 (`_rnd`); [private notes: mxu-numerics] (XGEN-PIN collector)
- [private notes: mxu-numerics] 2026-10-12 NORMDIFF entry (~L372-382), XGEN-PIN entries (~L609-650), ORDER-ISO
  logit-precision note (~L712); [private notes: mxu-numerics] L108-112, X6 definitions L513-536
- [private notes: co-tenant project]
- [private notes: mxu-numerics] (final package): [private notes: mxu-numerics] Amendment 1,
  [private notes: mxu-numerics]
  (per k8 §4 P-1, P-2, §2.5); [private notes: mxu-numerics]
- [private notes: mxu-numerics reproduction evaluation] §2.5, §4 P-1, P-2; `notes/h3-mxu-misc.md` item A.1; `notes/playbook-src/mxu.md` §30; `notes/playbook-src/ops-infra.md` §29;
  [private notes: shared-pod infra] (A26); `notes/LESSONS.md` 1.3, 8.29
- 2026-12-02 ergo-tpu-v4-64 L1 rounding gate on v4-64 (jax 0.11.2, libtpu 0.0.48.1): XLA:TPU folded plain bf16->f32->bf16 convert pairs, 4096 mismatches against the reference rounding; the gate passed once `up()`/`reduce_precision` was used at every rounding point [measured]. `ergo-private/notes/r1-tpu-results.md` row "L1 rounding gate".
- Related: [020](020-debug-observer-changes-executable.md), `../numerics-parity/`
