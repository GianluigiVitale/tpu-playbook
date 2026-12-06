---
id: PP-draft-model-spec-decode-collective-bound-moe-v4
title: Small separate draft model (DSpark) speculative decoding doubles b1 decode on a collective-bound 1.1T MoE step on v4-64
projects: [amazon-ergo]
tags: [layer:serving, layer:sampler, hw:v4-64, stack:jax]
last-verified: 2026-12-04 on v4-64 (32 chips, mesh expert=8 x feature=4), JAX 0.11.2, Ergo 1.1T MXFP4
---

# Draft-model speculative decoding on a collective-bound MoE step

## When to use
b1 (single-stream) decode where the target step is latency bound (here ~129 chip psums per token, 21.5 ms/step) and a
trained draft exists (Ergo-dspark: a few layers fed by target hidden taps). It does NOT contradict
[mtp-on-collective-bound-step](../dead-ends/mtp-on-collective-bound-step.md) in principle: what decides is
(verify round cost / ordinary step) vs accepted length L. Here a K-token verify round costs 1.55-1.8x one step and L is
3.4, so the net is ~2x. Measure both numbers before building (break-even table below). Gains shrink with context
(32K: 1.63x) and with batch (the target step stops being latency bound).

## Recipe
- Taps = outputs of the draft's tap layers, read with the vLLM "+1" index rule (layer i output = hidden_states[i+1]);
  an off-by-one gives plausible but low acceptance.
- One on-device while_loop per spec round: draft K tokens, one target verify program over K+1 positions, greedy
  accept, KV rollback by length (no copies), one readback per round.
- Pick K per context: K5-K7 at 2K, K4 at 32K (longer context lowers L and raises verify cost).
- Gates: correctness on the oracle (agree-or-near-tie >= 0.83, no mismatch >= 3.8 nat BAD line, both from measured
  decode-vs-reprefill noise), then speed vs ordinary decode with an A-vs-A control and distinct timed text.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| ordinary decode b1, 2K | 21.48 ms/step = 45.6 tok/s | measured | v4-64, 2026-12-03 | s6b-20261203-192659 |
| DSpark 2K K4 / K5 / K7 | L 3.05 / 3.43 / 3.69; round 33.4 / 35.2 / 38.9 ms; 88.7 / 92.1 / 88.1 tok/s | measured | same | same |
| speedup 2K (best K5) | 2.02x | measured | same | same |
| DSpark 32K K4 | L 2.52, 73.0 tok/s, 1.63x | measured | same | same |
| A-vs-A control | 1.0003 | measured | same | same |
| production defaults at the time (rs1 + kctx, spec pin; pin lifted 2026-12-04, see next row), 2k K5 / 32k K5 | 98.9 / 76.4 tok/s (A 50.9 / 49.9) with bundle; 92.8 / 72.0 on the pinned old path | measured | 2026-12-04, prefix_rule v2 | specv2-20261204-064337, specv2old-20261204-065757 |
| production defaults after the pin was lifted (bundle + rope_roll), 2k K5 / 32k K5 | 101.8 / 78.4 tok/s (1.99x / 1.57x; L 3.38 / 2.88) | measured | 2026-12-04 | specrrb-20261204 |
| G-S5 sampling exactness at K5 | PASS (spec_sampling, spec_greedy, spec_ksweep) | measured | 2026-12-04 | s4c-20261204-035305 |
| G-S1 correctness | 10,722 tokens: agree 10,483, near-tie 32, fragile 203, BAD 4 (count rule PASS) | measured | 2026-12-03 | s3-20261203-162400 |

## Pitfalls
- A same-text speed check with an uncalibrated tie bar fails a correct run: [num-021](../incidents/numerics-parity/021-uncalibrated-same-text-excusal-bar-failed-a-correct-spec-run.md).
- Logprobs / state rollback bugs seen with MTP on vLLM: [serve-003](../incidents/serving-api-engine/003-mtp-spec-decode-garbage-no-state-rollback.md).
- A kernel variant adopted for plain decode is not thereby adopted for the verify path: spec launches pin new kernels
  off until a spec-path variant parity (every verify row of every round bitwise) passes
  ([pre-registration page](pre-registration-and-numbers-ledger.md), "Per-path adoption pin").
- Multi-lane (b>1) speed groups need their own prompt set: 2 lanes rotating over the b=1 group's 3 prompts drove
  texts 1383-1659 tokens deep (b=1: <= 1106), past the model's real end of answer, and "continue past the stop" retries
  exhausted deterministically (2k/b2 INVALID twice). Size the set so rotation never exceeds the b=1 certified depth and
  log per-retry details ([proc-037](../incidents/process-agents-evaluation/037-multilane-speed-harness-rotation-too-deep-exhausted-retries.md)).

## Evidence
- `ergo-tpu-v4-64` ergo_tpu/runtime/programs.py (spec_decode), scripts/tpu/spec_speed.py, ergo-private/notes/r1-tpu-results.md (DSpark rows), docs/GATES.md v2.2
