---
id: INC-proc-2026-09-23-oracle-shares-code-with-engine
title: A reference that shared functions with the engine agreed with it even when the shared function was wrong
date: 2026-09-23 (reference validation added) / 2026-09-23 (independent restatement enforced)
project: glm-5.x
tags: [symptom:silent-failure, symptom:wrong-output, layer:evaluation, layer:model-math, hw:cpu, stack:jax]
status: fixed
---

# A reference that shared functions with the engine agreed with it even when the shared function was wrong

## Context
GLM-5.3 engine reference-model validation (`tests/reference/`): an unsharded reference and an FP8 oracle compared with
the production engine on CPU.

## Symptom
A `sys.monitoring` trace showed that production executes the same functions as the reference and the oracle (router,
RoPE table, dequant, norms). Changing the router sigmoid to softmax changed every token, yet the ref:prod and
ref:oracle comparisons still passed. What it looked like: three-way agreement, read as strong evidence.

## Root cause
Agreement between implementations that import the same code is not evidence for that code. Confirmed by the
sigmoid-to-softmax mutant passing.

## How it was attacked
- What worked: an FP64 NumPy restatement that imports no repository code, plus a mutation table in which every mutant
  must fail at least one test.
- Dead ends: absolute tolerances (rtol 0.02 / atol 0.0625). They failed even engine-vs-engine and reference-vs-itself
  under a different block partition, so acceptance became floor-relative (bound ratio <= 1.15x the engine-vs-engine
  floor).

## Fix
`test_independent_restatement_imports_no_repository_code` enforces the isolation. Decisions (routing, top-k) are
checked against FP64 scores up to a regret tolerance before being imposed on the FP64 run.

## Cost
Unknown. The defect was found by validation design, not by a shipped bug.

## Generalizable rule
At least one reference must share no code with the engine (no router, RoPE, dequant or norm imports), enforced by an
import-isolation test, and a mutant in each shared function must make the comparison fail.

## Evidence
- `glm-tpu/tests/reference/VALIDATION.md` (added @ `f9e3768e`, 2026-09-23)
- `ergo-private/notes/k1-glm-main.md` §A5; `ergo-private/notes/LESSONS.md` §8 #3
- Related: [007](007-tests-that-cannot-fail.md), [003](003-bitexact-parity-below-floor.md), [../../checklists/parity-gates.md](../../checklists/parity-gates.md)
