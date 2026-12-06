---
id: INC-proc-2026-08-16-bitexact-parity-below-floor
title: Bit-exact parity was demanded below the rounding floor, and weeks went into sub-ULP differences between two correct implementations
date: 2026-08-16 / 2026-09-05 (GLM contract amended); qwen-flash-v6e 2026-08-29 to 2026-09-04, never resolved
project: glm-5.x, qwen-flash-v6e
tags: [symptom:parity-mismatch, layer:evaluation, layer:model-math, hw:v4-64, hw:v6e, stack:jax, stack:xla, stack:tpu-inference]
status: fixed
---

# Bit-exact parity was demanded below the rounding floor

## Context
- GLM greenfield Gate D: an exact short-context decoder (WS32 mesh, 32 v4 chips) against the legacy engine as oracle,
  JAX/jaxlib 0.10.1, libtpu 0.0.41, 2026-08-16 to 2026-09-04.
- qwen-flash-v6e: hierarchical exact parity (exact QSA selected ids, a frozen 0.015625 then 0.01 logprob budget) on a
  4-layer fixture, v6e-8, before any full-model run (see [002](002-evidence-bureaucracy-stalled-port.md)).

## Symptom
- GLM: WS32 8K runs gave exact 20/20 tokens but were refused, because DSA event 1 (layer 1) swapped 7 of 2048 selected
  positions. One BF16 ULP at hidden index 2795 changed the layer-1 selections. More than ten protected tags produced
  no decoder result.
- qwen-flash-v6e: about 4 days went into log-prob differences of 0.005 to 0.06 on the fixture.
- What it looked like: an implementation bug still to localize.

## Root cause
A framing error. Bit-identical selected sets between two correct implementations depend on rounding history
(fusion, reduction order, excess precision, tie-breaks). Confirmed in GLM by measurement: an independent PyTorch FP32
scorer and the greenfield FP32 scorer, both within bounds, already disagreed on 2 of 2048 cutoff members. The legacy
engine's own error against an FP32 reference had never been measured.

## How it was attacked
- Dead ends (GLM): many association, RMS-schedule, one-graph and HLO-diff arms, each a TPU-protected iteration.
- What worked: measure the oracle's own error against an independent FP64 reference (`eps_event`), then gate the
  engine at a multiple of it (kappa = 2, written before the data), with a systematic-bias test. The evidence ladder
  and an automatic live-SSA HLO diff came out of this.
- A related fact: correct engines differ on 45 to 72 % of 512-token greedy completions (study-a), so long greedy
  equality against another engine is not a gate either (`LESSONS.md` #16).

## Fix
GLM contract amendment §21.2: raw tokens exact, within-engine DSA exact, cross-oracle DSA adjudicated against an
independent FP64 CPU reference. Gate D closed on 2026-09-05 (`glm-tpu` @ `8d137413`). qwen-flash-v6e was paused; its
successor gated against an HF fp32 reference with near-tie allowances (top-1 >= 99 %, every mismatch at an HF top-2
gap < 0.1).

## Cost
GLM: about 3 weeks of TPU-protected iterations [reported]. qwen-flash-v6e: about 4 days [reported].

## Generalizable rule
Measure the rounding floor (oracle against an independent FP64/FP32 reference, engine against engine) before you set a
parity bar, and gate at a multiple of that floor with near-tie excuses. Time-box sub-ULP localization to about one
day. Localize further only when a non-tie top-1 flip or a quality gate failure demands it.

## Evidence
- `glm-tpu` @ `8d137413`, `b6f5a334`; `git -C glm-tpu show archive/research-20260922:docs/glm-tpu-revolution.md` §21.1-§21.6; `docs/greenfield/GATE_D_LESSONS.md` ("Iteration budget and closure rule", "Numerical rules")
- [private notes: qwen-flash-v6e]; [private notes: Qwen3.8-27B] §4.1 (T-CORR)
- `ergo-private/notes/playbook-src/glm.md` §27; `playbook-src/qwen.md` A1; `ergo-private/notes/k1-glm-main.md` §A4; `ergo-private/notes/LESSONS.md` §8 #2, #16, #21
- Related: [002](002-evidence-bureaucracy-stalled-port.md), [004](004-correctness-authority-changed-midproject.md), [../../checklists/parity-gates.md](../../checklists/parity-gates.md)
