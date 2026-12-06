---
id: INC-serve-2026-09-19-health-flags-green-on-garbage-tokens
title: All health checks green while the engine emitted token 0 / all-zero tokens (finite-only and metadata health flags)
date: 2026-09-19 / 2026-09-19
project: glm-5.x
tags: [symptom:wrong-output, symptom:silent-failure, layer:serving, layer:model-math, hw:v4, hw:v4-64, stack:jax, stack:xla]
status: mitigated
---

# Health flags green on garbage tokens

## Context
GLM-5.2 greenfield JAX/Pallas engine on the v4-64 pod (32 chips, 8 hosts), jax 0.10.1, libtpu 0.0.41, real-weight
validation of performance candidates, 2026-09-19. The engine carries per-step health flags (all-owner health vote, finite
residual/cache checks) in its packed decode output.

## Symptom
- Real-weight validation of a raw-default challenger: all checks green (every prompt/decode health phase, finite-cache
  checks), but only token 0 (the prefill output) matched the reference; all 28 subsequent decode outputs were zero.
- A "fused input reductions" candidate: first 16 tokens all zero, while its metadata-based decode health flag stayed true;
  its isolated projection probe passed bitwise on CPU and TPU.

## Root cause
The health flags tested metadata and finiteness only. In the first case [measured, layerwise TPU diagnostic]: the layer-3
(first sparse) MoE update reached 5.45e35 (finite in bf16), which overflowed when squared in the f32 RMSNorm, giving a zero
normalized vector, tied zero logits and token 0. Underlying bug: the routed MoE kernel did not write the output window of a
forced dummy (empty-owner) row, leaving nonzero and occasionally nonfinite garbage (TPU primitive probe: 16,384 nonzero
FP32 values per host). The fused-reduction failure lived only in the composed decoder; the source notes it "may also have
been affected" by the same bug, but it was not revalidated (unknown).

## How it was attacked
- What worked: comparing the token trail against a reference run (DB610) instead of trusting health; then layer-wise
  diagnostics (`--diagnose-layerwise`: embed, each layer kind and head as separate executables vs the whole graph).
- Dead ends: isolated CPU and TPU probes of the fused projection (bitwise equal, so not where the failure was).

## Fix
Both candidates rejected; fusion stays off; no frozen code promoted. Empty-owner fix: explicit zero store of the last-K
output window (`--write-empty-route-slot`, made the safe default; `glm-tpu @ 34c86318`, `@ e6870d4a`): layer-3 update
0.0078 instead of 5.45e35, first decode token matches DB610, but token parity only 17/29 afterwards [measured, same doc].
Observability rule adopted: per-layer max|x|, RMS and
nonzero count of residual/update in debug mode; alarm at > 1e4 or zero rows; health flags must include token sanity.

## Cost
Unknown in hours; hardware time spent on candidates that were numerically invalid [reported].

## Generalizable rule
Health flags must test finite intermediates with magnitude bounds and token sanity (not all-zero, not one repeated id),
never metadata or finiteness alone. Every speed candidate is validated by its token trail against a reference before its
timing counts.

## Evidence
- `glm-tpu` `git show archive/research-20260922:docs/perf/frozen-20260920/history/REAL_WEIGHT_VALIDATION_20260919.md`
  lines ~92-101 (token 0 only; finite checks did not detect), "Layerwise TPU result", "TPU confirms the empty-owner bug",
  "Corrected real model" sections
- `glm-tpu` `git show archive/research-20260922:docs/perf/frozen-20260920/history/D4_D8_PROGRESS_20260919.md` lines ~74-85
  (all-zero tokens, metadata health flag true)
- `ergo-private/notes/h1-glm-family.md` item 13; `ergo-private/notes/LESSONS.md` §1 item 10, §8 item 76
- Related: [014](014-health-probe-not-on-serving-engine.md)
