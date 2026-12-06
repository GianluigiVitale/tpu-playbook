---
id: INC-num-2026-07-08-matmul-precision-default-is-bf16-highest-not-portable
title: f32 "oracle" dots silently ran as one bf16 pass; global HIGHEST then changed selections, broke Mosaic, and differed across TPU generations
date: 2026-07-08 (glm-tpu) / recurring: 2026-08-29 (qwen-flash-v6e), 2026-10-12 (mxu-numerics), 2026-10-25 (deepseek-v4.1), 2026-11-10 (co-tenant project audit)
project: glm-5.x, qwen-flash-v6e, mxu-numerics, deepseek-v4.1, other (co-tenant project)
tags: [symptom:parity-mismatch, symptom:silent-failure, layer:model-math, layer:evaluation, hw:v4, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:mosaic, stack:torch-xla]
status: mitigated
---

# Matmul precision: DEFAULT is bf16, HIGHEST is neither a fix nor portable

## Context
Reference/oracle computations and parity scorers run on TPU in JAX (and torch_xla), across GLM-5.2 (v4-64),
qwen-flash-v6e (v6e-8), mxu-numerics probes (v4/v5e/v6e), DSV4.1 (v4), co-tenant project (torch_xla 2.8 on v4).

## Symptom
- glm-tpu 2026-07-08: an oracle precision probe showed ~4.5e-3 self-error [reported].
- qwen-flash-v6e 2026-08-29: with default precision QSA block selections crossed near the cutoff; with
  `JAX_DEFAULT_MATMUL_PRECISION=highest` every block matched and max log-prob error was 0.0053, but fresh held-out
  cases still failed ([private commit] "failed highest precision confirmation").
- DSV4.1: global `JAX_DEFAULT_MATMUL_PRECISION=highest` broke Mosaic ("Bad lhs type"); Mosaic also rejects a bf16
  operand with an f32 contract on v4.
- mxu-numerics 2026-10-12: v4 and v5e bit-identical at DEFAULT but differ at HIGH (34.5 % of outputs, 7/12 K>128 cells) and
  HIGHEST (51.7 %, 11/12) [measured there]; v6e differs from v5e at every precision above K=128.
- another tenant (2026-11): several chip scripts set no precision, so a reference number ran at one bf16 pass.

## Root cause
On TPU an f32 dot at `Precision.DEFAULT` uses bf16 operands (one MXU pass); `preferred_element_type=f32` does NOT
change that. HIGH/HIGHEST are multi-pass bf16 schemes (HIGHEST = 6-pass bf16 per the DSV4.1 indexer notes) whose
pass schedule is generation-specific, so they are not a portable exact reference. A process-wide default also reaches
into Pallas/Mosaic kernels that cannot take it.

## How it was attacked
- What worked: audit every matmul in oracle and scoring paths (glm `4b3d1f1c`); probes on bf16-exact vs random-low-bit
  inputs (HIGH/HIGHEST == DEFAULT on 456/456 bf16-exact inputs); fp64 rescoring on CPU to see which path is exactly
  rounded (DSV4.1 indexer).
- Dead ends: global `highest` as a fix (qwen-flash-v6e: passed calibration, failed fresh confirmation; DSV4.1: broke Mosaic).

## Fix
Set precision explicitly per call: `precision=HIGHEST` in oracles, router logits and selection scorers; DEFAULT
single-pass for bf16 operands inside kernels; never a process-wide default. Use global HIGHEST only as a diagnostic lens
("is this mismatch precision-driven?"). Scope any "bit-identical across generations" claim to the precision setting.

## Cost
glm: part of a day [estimate]; qwen-flash-v6e: about 1 day of calibration/confirmation [estimate]; mxu: a paper sentence had to
be corrected [reported].

## Generalizable rule
Every reference, oracle or selection computation on TPU sets matmul precision explicitly at the call site, and each
script records it. A selection that changes under a precision flag is a near-tie, not a logic bug; a tweak chosen after
seeing a failure must pass fresh, pre-declared inputs before it counts.

## Evidence
- [private notes: glm-5.x]; RESEARCH_LOG 2026-07-08 08:05 (`git -C glm-tpu show a7293fd9^:docs/RESEARCH_LOG.md`)
- [private notes: qwen-flash-v6e] "Highest-matmul-precision"
- [private notes: mxu-numerics] 2026-10-12 round-3 (~L655-681); [private notes: mxu-numerics]
- [private notes: co-tenant project]
- `ergo-private/notes/playbook-src/glm.md` §44; `playbook-src/qwen.md` A5; `playbook-src/mxu.md` §31; `ergo-private/notes/k3-deepseek.md` §3 item 12; `ergo-private/notes/k4-qwen.md` §2b item 10, §3 item 11; `ergo-private/notes/h3-mxu-misc.md` A.4
- Related: [../kernels-pallas-mosaic/013-global-matmul-precision-highest-breaks-mosaic.md](../kernels-pallas-mosaic/013-global-matmul-precision-highest-breaks-mosaic.md) (the Mosaic part), [014](014-cross-generation-drift-below-identical-hlo.md), [proc 015](../process-agents-evaluation/015-fix-on-unexecuted-code-path.md),
  [../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md](../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md)
