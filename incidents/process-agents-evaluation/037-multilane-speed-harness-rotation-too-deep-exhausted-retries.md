---
id: INC-proc-2026-12-04-multilane-speed-harness-exhausted-retries
title: The 2-lane speculative-decoding speed group went INVALID twice with identical retries; a fix from an inferred cause changed no digit, the real cause was prompt rotation driving texts past the end of the answer
date: 2026-12-04 / 2026-12-05 (ml2p GO)
project: amazon-ergo
tags: [symptom:silent-failure, symptom:cost-spike, layer:evaluation, layer:sampler, layer:agent-workflow, hw:v4-64, stack:jax]
status: fixed
---

# Multi-lane speed harness exhausted retries: rotation drove texts too deep

## Context
Ergo DSpark speculative decoding on v4-64, gate `spec_speed` (GATES G-S6, greedy, deterministic). The b=1 group
(1 lane, 5 setups over 3 2k prompts) was certified (2k/b1 K5 1.97x). The new b=2 group (2 lanes) reused the same
3 prompts: lane j of timed setup s takes prompt (s + j) % 3, 553 generated tokens per lane-setup, and a rep that hits a
stop is retried ("continue past the stop": re-prefill the last len(prompt) tokens and go on), at most
max_setup_retries = 4 in a row.

## Symptom
ml2-20261204-152720 and ml2r-20261204-193845: group 2k/b2 **INVALID**:
```
4 re-prefills in a row without a valid rep (last: a lane stopped at prefill)
```
retries: lane stopped, stopped at prefill x2, lane stopped, stopped at prefill. Between the two runs a harness fix
(b>1 continued windows prefilled with their tracked strict-thinking state, `ergo-private` (private history b0644df), merged
ee8c7f4) was applied because the first diagnosis inferred that thinking-OFF prefill let an unservable stop id win.
The rerun exhausted **identically**: the divergence entries of the two runs are equal to every digit.

## Root cause
Rotation depth, not the mask. With 2 lanes over 3 prompts, prompts 0 and 1 are used in 3 timed setups and run
1383-1659 generated tokens deep; the b=1 group never takes a prompt past 2 setups (<= 1106 tokens) [measured from the
result files]. At that depth the model genuinely finishes: it closes its reasoning (ctrl2) and emits end of turn
(stop 248 / eos 1). "Continue past the stop" then stops again at every re-prefill, so retries can never recover.
Diagnosed by read-only analysis of both result files (confidence ~80 %, written down before any ml2p data) and
reproduced by a CPU fake model that gives up with the exact ml2 reason on 3 prompts and finishes 8 reps on 4; confirmed on
the pod by ml2p (2026-12-05): with 4 prompts x 2 setups the 2k/b2 group passed with 8 reps per arm and 0 retries.

## How it was attacked
- Dead end: the strict-thinking-state fix. Harmless (b1 byte-identical, pinned by test) but beside the point; its
  hypothesis was inferred, not read from per-retry data, and a whole pod rerun was spent to learn that.
- Worked: compare the two deterministic runs' divergence entries digit by digit (identical = the change did not touch
  the failing path); compute each prompt's rotation depth; compare with the deepest depth the certified b=1 group ever
  reached.

## Fix
Pre-registered ml2p (`ergo-private` (private history 741705a), 82d86f4, review fixes 250e7ef, merged 0b1469f): b>1 groups get
their own prompt set (`speed_prompts_lanes`, 2k/b2 = 4 prompts, b1 unchanged), so every prompt is used in exactly 2
setups (max depth 1106 tokens); the resolver refuses a lane prompt set whose clean rotation drives any prompt deeper
than 2 setups. Every retry now appends `retry_detail` (group, arm, lane, prompt, depth, stop token, finish reason,
thinking state at prefill, ctrl2 offset, window tail; first 60 per group). Bars, reps and retry protocol unchanged.

## Cost
Two pod runs whose 2k/b2 group gave no verdict (the GO rule's single INVALID re-run was spent on ml2r);
serve-spec-2lane became GO on 2026-12-05 after ml2p plus one fresh startup-only launch (2-lane 141 tok/s aggregate =
1.64x decode[2]) [measured].

## Generalizable rule
With greedy deterministic runs, test a fix hypothesis by diffing the failure records digit by digit between runs;
identical records mean the fix missed. Log per-retry details (lane, depth, stop token, reasoning state) before spending
a rerun, and give b>1 groups enough prompts that rotation never takes a text deeper than the b=1 certified depth.

## Evidence
- `ergo-private/notes/multilane-spec-handover.md` "ml2r rerun", "PRE-REGISTERED (before data): ml2p"
- `ergo-private/notes/r1-tpu-results.md` row "2-lane spec INVALID re-run (harness fix merged)"
- `ergo-private` (private history b0644df) / ee8c7f4 (strict-thinking fix), 82d86f4, 250e7ef, 0b1469f (ml2p);
  tests `tests/spec/test_spec_speed.py` test_b2_rotation_depth_three_vs_four_prompts,
  test_b2_three_prompts_reach_the_end_of_answer_and_give_up_four_finish
- Related: [draft-model spec decode](../../proven-paths/draft-model-spec-decode-collective-bound-moe-v4.md),
  [num-021](../numerics-parity/021-uncalibrated-same-text-excusal-bar-failed-a-correct-spec-run.md),
  [proc-009](009-root-cause-declared-from-one-clean-run.md), [proc-016](016-harness-protocol-bugs-looked-like-model-errors.md)
