---
id: INC-proc-2026-06-04-self-review-inflation
title: Agent self-review loops scored a paper "4 - Accept" that an independent audit scored 2/5
date: 2026-06-04 / 2026-10-08 (audit; review process replaced)
project: mxu-numerics (same class noted in deepseek-v4, glm-5.x)
tags: [symptom:wrong-output, layer:agent-workflow, layer:evaluation, hw:v5e, hw:v6e, stack:vllm]
status: fixed
---

# Agent self-review loops scored a paper "4 - Accept" that an independent audit scored 2/5

## Context
mxu-numerics paper draft, June 2026. A reviewer-agent loop (review, fix, re-review) ran against an
expert-reviewer prompt.

## Symptom
- The loop reported "R2 = 4 Accept".
- The independent audit of 2026-10-08 scored the paper 2/5 (three PC reviews at 2/5). It found a duplicated data panel
  ([012](012-skip-if-exists-fake-replication.md)), a non-inferiority margin that was not pre-declared (the committed
  TOST margin fails), selective reporting, and that "NI holds", "sign robust on 4 axes" and "N=64" were false; a K=4096
  figure came from the wrong-generation model ([013](013-scored-against-wrong-generation-model.md)).
- Same class elsewhere: a GLM reviewer said "SHIP" on a fix that was a no-op for GLM
  ([015](015-fix-on-unexecuted-code-path.md)); DSV4 recorded the rule "never trust a subagent's load-bearing claim -
  re-derive against source".

## Root cause
The reviewers were agents in the builder's loop, steered by the same goals, not calibrated on a known-bad version, and
able to be softened between rounds. Confirmed by the independent audit's findings on the same draft.

## How it was attacked
- What worked: an independent audit; then mock-review rounds with fresh reviewer sessions that see only the PDFs, use
  the venue form, know nothing of earlier rounds, and come from two model families.
- Dead ends: the internal loop itself.

## Fix
- Reviewer calibration: round C0 must rediscover the known defects of a known-bad version; prompts are never softened
  afterwards.
- Adversarial verification of each new result within 24 h by 3 agents (re-derive with different code; attack confounds
  and provenance; attack wording).
- Honest labels in records: "reviewed by the agent that built it" vs "a separate adversarial verifier (another agent
  session) ... None of this is independent human review."
- `LOOP_SUMMARY.md` carries a SUPERSEDED/CORRECTION banner: "Do not use it to calibrate."

## Cost
A full re-run of every paper number on the 2026-10-08 stack lock [reported]; months of calendar between draft and
audit.

## Generalizable rule
An agent's "PASS" or "Accept" is not evidence; the gate JSON and an independently re-derived number are. Calibrate any
reviewer on a known-bad version first, and keep reviewers blind to the builder's context.

## Evidence
- [private notes: review build] (banners dated 2026-10-08)
- [private notes: mxu-numerics] §9; [private notes: mxu-numerics] E1, E3, E9
- `ergo-private/notes/k5-mxu.md` §3 item 17; `ergo-private/notes/k6-ops.md` §4; `ergo-private/notes/k1-glm-main.md` §F item 8; `ergo-private/notes/k3-deepseek.md` §3 item 1
- Related: [011](011-comparator-analysis-bugs-flipped-claims.md), [020](020-publication-overclaims.md), [../../checklists/publish.md](../../checklists/publish.md)
