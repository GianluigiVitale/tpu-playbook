---
id: DE-per-probe-evidence-bureaucracy
title: Heavy per-probe evidence apparatus (declarations, sealed receipts, curators, reviewers around every TPU run)
date: 2026-08-28..09-04 (qwen-flash-v6e); 2026-08..09 (GLM greenfield)
projects: [qwen-flash-v6e, glm-5.x]
tags: [layer:agent-workflow, layer:evaluation]
verdict: dead at that weight; keep lightweight provenance
---

# Per-probe evidence bureaucracy

## The idea
Agents overclaim, so make every probe declare a JSON protocol, take a lock, pass an adversarial review, write an
immutable "terminal" and be curated; seal every run's receipts.

## What was tried
- qwen-flash-v6e: ~100 JSON declarations, 470 scripts, 367 CPU tests in 7 days (122 commits on 08-29, 111 on 08-30); external
  reviewers before and after every run.
- GLM greenfield: DEC-/verifier passes, sealed receipts, 477 `scripts/greenfield/*` files, 229 review/audit/verifier commits.

## Why it failed
It protected evidence integrity, but wall time went to wrappers, sealers and schema failures ("recovery attempt 1-3" to
seal one run) instead of model progress. qwen-flash-v6e's last 3 days produced only test and evidence plumbing. GATE_D_LESSONS
itself added "do not discover CLI/schema/archive defects through sequential TPU launches" and "timebox".

## Cost
qwen-flash-v6e: ~3 of 7 days; GLM: unquantified share of ~6 weeks. [estimate]

## Revisit only if
Never at that weight. What held up and is cheap: commit + dirty + env + `# EXIT` in every log, pre-registered gates with
fail-closed judges, a numbers ledger, one read-only review per phase
([proven](../proven-paths/pre-registration-and-numbers-ledger.md),
[proven](../proven-paths/parallel-lanes-and-adversarial-review.md)). Rule: probe infrastructure must never outnumber model
code.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incident A1; `ergo-private/notes/k4-qwen.md` §2a
- `ergo-private/notes/playbook-src/glm.md` "Dead ends" (last row); `GATE_D_LESSONS.md` ([private notes: glm-5.x], research archive of 2026-09-22)
