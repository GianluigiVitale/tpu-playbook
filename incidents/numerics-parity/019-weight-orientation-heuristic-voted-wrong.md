---
id: INC-num-2026-12-02-weight-orientation-heuristic-voted-wrong
title: L2 layer-parity "RMS vote" heuristic chose the wrong shared-expert weight orientation
date: 2026-12-02 / 2026-12-02
project: amazon-ergo
tags: [symptom:wrong-output, symptom:parity-mismatch, layer:model-math, layer:evaluation, hw:v4-64, stack:jax]
status: fixed
---

# Heuristic orientation vote was wrong; residual error decided it

## Context
ergo-tpu-v4-64 L2 layer parity, 8 hosts, `--layers 4`, run r20261202-231137, real weights. The checkpoint's shared-expert
matrices could be [in,out] or [out,in]; the script voted on orientation by RMS of the outputs.

## Symptom
The RMS vote picked out_in. The gate failed by its bars, with the heuristic as one of the fail reasons [measured].

## Root cause
RMS of the output is a weak proxy (both orientations give plausible magnitudes). The decisive test is the residual
error against the reference: layer-1 residual rel error 0.0039 for [in,out] against 0.68 for out_in [measured].

## How it was attacked
- What worked: computing both orientations end to end and comparing residual rel error to the fp32 reference.
- Dead ends: the RMS vote itself.

## Fix
Orientation = [in,out], decided by residual error. The vote is now report-only and must not be a fail reason.

## Cost
One L2 run misread; no hardware lost [measured].

## Generalizable rule
A heuristic may annotate a report but never gate or decide; decide structural questions (orientation, layout) by
running both candidates against the reference and comparing errors.

## Evidence
- `ergo-private/notes/r1-tpu-results.md` row "L2 layer parity"
- Related: [../process-agents-evaluation/006-fail-open-gates.md](../process-agents-evaluation/006-fail-open-gates.md),
  [../process-agents-evaluation/033-guard-false-positives-believed.md](../process-agents-evaluation/033-guard-false-positives-believed.md)
