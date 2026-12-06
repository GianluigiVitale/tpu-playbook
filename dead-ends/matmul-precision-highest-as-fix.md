---
id: DE-matmul-precision-highest-as-fix
title: "`JAX_DEFAULT_MATMUL_PRECISION=highest` as a production fix for parity / selection mismatches"
date: 2026-08-29 (qwen-flash-v6e); 2026-06 (DeepSeek-V4)
projects: [qwen-flash-v6e, deepseek-v4]
tags: [layer:model-math, layer:kernel, hw:v6e, hw:v4, stack:jax, stack:mosaic]
verdict: dead as a fix; useful as a diagnostic lens
---

# Global `matmul_precision=highest` as a fix

## The idea
Near-cutoff sparse selections and small log-prob gaps disappear with full-precision matmuls, so make it the default.

## What was tried
- qwen-flash-v6e: predeclared calibration on a repeated-token QSA fixture, then a fresh confirmation.
- DeepSeek-V4: global `highest` during parity work.

## Why it failed
- qwen-flash-v6e: passed the calibration case (max log-prob error 0.0053, block order matched) and failed fresh held-out cases
  ([private notes: qwen-flash-v6e] "failed highest precision confirmation"). BF16-pass matmuls perturb indexer scores near the cutoff;
  a selection that flips under precision is a near-tie, not a logic bug.
- DeepSeek: a global `highest` broke Mosaic ("Bad lhs type"); Mosaic also rejects a bf16 operand with an f32 contract on v4.
- Default precision silently ran FP32 dots as bf16 MXU passes elsewhere (GLM incident 44): precision must be explicit per call.

## Cost
qwen-flash-v6e: calibration and confirmation on 2026-08-29 ([private commits]); time not separately recorded (unverified).

## Revisit only if
Never as a global default. Pin precision per call (DEFAULT single-pass for bf16 operands, HIGHEST for f32 inside parity
modes), and use the flag only to show a mismatch is precision-driven.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incident A5; "Dead ends"; [private notes: qwen-flash-v6e]
- `ergo-private/notes/k3-deepseek.md` §3 item 12; `ergo-private/notes/playbook-src/glm.md` incident 44
