---
id: INC-num-2026-12-04-tpu-judge-failed-identically-across-variants
title: Batched-vs-solo bucket parity judged by the TPU's own re-prefill program failed by a hair (pooled bad 4 > 3 of 1408 tokens) with identical counts on three code paths
date: 2026-12-04 / 2026-12-04 (b 2/5/8 certified against the CPU oracle, bko-20261204-204850)
project: amazon-ergo
tags: [symptom:parity-mismatch, symptom:false-alarm, layer:evaluation, layer:serving, hw:v4-64, stack:jax, stack:xla]
status: fixed
---

# TPU-judged bucket parity failed identically on every variant

## Context
Ergo 1.1T on v4-64, production defaults (rs1 expert placement + glue bundle + rope_roll). Run bkt2 certified the mid
decode buckets b in {2, 5, 8} for serving presets. `bucket_parity` (GATES v2.3) decodes lanes batched and judges every
generated token with a **re-prefill judge**: the TPU score program re-reads prompt + generated text and classifies each
token (agree / near tie / fragile / bad); FAIL if pooled bad > bad_allowed.

## Symptom
bkt2-20261204-162005 (main @ 9b64ae8): decode_bench PASS, every sequence ok, but bucket_parity FAIL: pooled
**bad 4 > bad_allowed 3** (agree 1344, near_tie 14, fragile 46 = 1408 tokens; 22 lanes; control 8/8 flagged)
[measured]. The same defaults had passed bucket_parity on the held-out prompts at b16 (hop-20261204-110505).
First reading: one of the night's new levers (bundle, rope_roll) regressed the mid buckets.

## Root cause
Not a code path. The pre-registered diagnosis reran the same config and prompts with the four bundle flags false
(bkt2o-20261204-173507-r2) and with rope_roll false (bkt2r-20261204-180051): both FAIL with **identical pooled counts**
(1344 / 14 / 46 / 4, every run). Variants that change the decode programs did not move a single judged token class, so
the variants do not matter: the verdict is set by the judge (a TPU program) and the data (this prompt set), not by the
engine change. Which side is "wrong" on
those 4 tokens is not established (a TPU-vs-TPU judge cannot say).

## How it was attacked
- Worked: branch rules written **before** the diagnostic runs (`notes/mxfp8-rs1-handover.md`): production FAIL +
  bkt2o PASS -> bundle regression, pin the bundle off in b 2/5/8 presets; bkt2r PASS -> same for rope_roll; both FAIL
  -> no single-flag regression, certify b 2/5/8 against the CPU oracle. Result: branch 3, decided with no new judgement.
- Not done (deliberately): chasing flags further, or moving bad_allowed after seeing 4 (DR#1: a FAIL stands).

## Fix
Certify against an independent judge: `bucket_oracle` ladder step (GATES v2.12) judges every batched lane of the bucket
lane checks with the sharded CPU fp32 oracle, on the **held-out** prompts (a verdict on the development set is report
only), with its own pre-registered GO rule (`ergo-private` (private history b56446a)). Until it passed, presets serving b 2/5/8
(serve-buckets, serve-spec-2lane) were NOT GO; default serve (1, 16) stayed production (b16 oracle-certified, b1 bitwise).
Result: bko PASS, 886/886 compared, pooled BAD 0 <= 2, control fails 14/14; b 2/5/8 certified, serve-buckets and
serve-spec-2lane GO (correctness) [measured].

## Cost
Two diagnostic pod runs (bkt2o, bkt2r) beyond the original bkt2 [measured]; mid-bucket presets blocked for the day.

## Generalizable rule
When parity is judged by the TPU itself, identical failure counts across variants that change the programs mean the
variants are not the cause: stop bisecting flags and certify against a CPU oracle on held-out prompts. Write the branch
rules (which diagnostic result implies which action) before the diagnostic runs, so the result decides by itself.

## Evidence
- `ergo-private/notes/mxfp8-rs1-handover.md` "bkt2 bucket_parity FAIL at production defaults" (pre-registered
  branches, RESULT diagnosis)
- `ergo-private/notes/bucket-oracle-handover.md` (why, pre-registered bko GO rule)
- `ergo-private/notes/r1-tpu-results.md` rows "Mid buckets b 2/5/8 at production defaults", "bko"
- `ergo-private` (private history 3c999f5) (diagnosis pre-registered), 75e12b7 (result), b56446a (bucket_oracle merged)
- Related: [num-022](022-placement-dependent-compile-numerics-probe-hides-divergence.md),
  [num-021](021-uncalibrated-same-text-excusal-bar-failed-a-correct-spec-run.md),
  [serve-017](../serving-api-engine/017-batched-serving-not-batch-invariant.md),
  [sharded CPU oracle](../../proven-paths/sharded-cpu-oracle-merge-from-run-tree.md),
  [pre-registration](../../proven-paths/pre-registration-and-numbers-ledger.md)
