---
id: INC-num-2026-08-16-port-changed-rounding-boundaries
title: A port that passed unit tests flipped a token because it normalised an already-rounded bf16 sum twice per layer
date: 2026-08-16..2026-09-04 window (glm-tpu Gate D; exact day unknown) / same window
project: glm-5.x
tags: [symptom:parity-mismatch, layer:model-math, layer:collectives, hw:v4-64, stack:jax, stack:xla]
status: fixed
---

# The port changed the numerical state machine (rounding boundaries), not the math

## Context
glm-tpu greenfield WS32 engine (expert=8 x feature=4 mesh, v4-64), exact short-context decoder gate (Gate D) against
the legacy engine, jax 0.10.1, libtpu 0.0.41.

## Symptom
A token flip against the reference; unit tests of each module passed.

## Root cause
WS32 collapsed the `(update, carried_residual)` pair and normalised an already-rounded bf16 sum twice per layer: same
algebra, different rounding points. A related trap: a collective's scheduled result dtype is not its reducer dtype
(XLA fuses the following bf16 convert into an all-reduce while keeping an f32 reducer), so reading the result dtype
alone misstates where rounding happens.

## How it was attacked
- What worked: localise the first failing tensor boundary, then inspect operand / reducer / result dtypes and the
  convert / reduce_precision ops per layer in the compiled HLO.
- Dead ends: unit tests per module (they compare values after each module, not where the rounding happens).

## Fix
Port from the reference's numerical state machine (which tensors are carried in f32, where each bf16 rounding
happens); assert the count of each rounding boundary per layer in compiled HLO before the first real run. For a new
model, write down the reference's rounding points (e.g. Ergo: QK-norm rounds twice, residual stream f32, single bf16
rounding of the weighted expert sum).

## Cost
unknown (part of the ~3-week Gate D campaign) [reported].

## Generalizable rule
Count and check rounding boundaries (convert / reduce_precision per layer, collective operand/reducer/result dtypes) in
the optimized HLO against the reference's state machine; "same math" with different rounding points is a different
model at bf16.

## Evidence
- `git -C glm-tpu show archive/research-20260922:docs/greenfield/GATE_D_LESSONS.md` "Review and run discipline", "Numerical rules"
- `ergo-private/notes/h1-glm-family.md` §B items 14-15; `ergo-private/notes/LESSONS.md` §1 items 4-5; `ergo-private/notes/u6-critic.md` §B5, §B9
- Related: [../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md](../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md),
  [../collectives-sharding-perf/012-contraction-dim-sharding-adds-bf16-partial-allreduces.md](../collectives-sharding-perf/012-contraction-dim-sharding-adds-bf16-partial-allreduces.md),
  [../process-agents-evaluation/003-bitexact-parity-below-floor.md](../process-agents-evaluation/003-bitexact-parity-below-floor.md)
