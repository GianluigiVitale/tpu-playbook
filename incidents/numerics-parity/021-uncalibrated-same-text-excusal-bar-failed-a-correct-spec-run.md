---
id: INC-num-2026-12-03-uncalibrated-same-text-excusal-bar
title: A 2x speculative-decoding speed run FAILED a new same-text rule whose 0.1-nat tie bar was never calibrated (cover 0.07 vs 0.5)
date: 2026-12-03 / 2026-12-03
project: amazon-ergo
tags: [symptom:false-alarm, symptom:parity-mismatch, layer:evaluation, layer:sampler, hw:v4-64, stack:jax]
status: fixed
---

# Uncalibrated same-text bar failed a correct spec run

## Context
DSpark G-S6 speed gate on v4-64. An adversarial review had added a same-text rule (before any data): over the overlap
of the ordinary greedy stream A and the spec stream B, the first divergence is excused only if B's token is within
0.1 nat of A's top-1; FAIL if the median covered fraction < 0.5.

## Symptom
Run s6b: 92.1 tok/s (2.02x), control 1.000, but verdict FAIL: median cover 0.07-0.08 for every K. Gaps at the first
divergence were 0.0 (exact ties, several) to 1.19 nat.

## Root cause
Not a spec bug: spec verify (K+1 positions in one program) and ordinary decode (one position) are different programs
whose bf16 reductions differ; greedy streams diverge at near ties and then are different texts. The 0.1-nat bar was
chosen by a reviewer, not measured; the project's measured decode-vs-reprefill flip gaps are 0.27-1.12 nat (p99 3.8).
The pre-registered correctness gate (G-S1) already judges spec tokens against the oracle and PASSED.

## How it was attacked
- Read per-setup gaps: all < 3.8 nat (the G-S1 BAD line), several exactly 0.
- Kept the run's verdict FAIL (bars are not moved after seeing the data they judge); changed the bar for LATER runs
  to the calibrated BAD line, in a commit made before the next run, with its history in the docstring.

## Fix
excuse_nat 0.1 -> 3.8 (= spec_s1_bad_gap) for runs after 2026-12-03 (private history c99d1d9).

## Cost
One 35 min pod run whose speed numbers stand but whose verdict is FAIL. [measured]

## Generalizable rule
Every numeric bar in a gate, including ones added by a reviewer, must come from measured noise of the same comparison
(pre-declared from reference noise); a "tie" threshold tighter than the run-to-run flip gap fails correct runs.

## Evidence
- `ergo-tpu-v4-64` scripts/tpu/spec_speed.py (excuse_nat history), ergo-private/notes/r1-tpu-results.md (s6b row)
- Related: [pre-declared-gate-from-reference-noise](../../proven-paths/pre-declared-gate-from-reference-noise.md)
