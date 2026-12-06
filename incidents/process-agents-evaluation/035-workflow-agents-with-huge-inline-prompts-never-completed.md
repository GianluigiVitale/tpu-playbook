---
id: INC-proc-2026-12-02-workflow-huge-inline-prompts-never-completed
title: Workflow final/revise agents given very large inline prompts never completed (twice); an integrate agent crashed later
date: 2026-12-02 / 2026-12-03
project: amazon-ergo
tags: [symptom:silent-failure, symptom:cost-spike, layer:agent-workflow, hw:cpu, stack:tmux]
status: mitigated
---

# Very large inline prompts made workflow agents never finish

## Context
ergo-tpu-v4-64 planning and build workflows (master plan v2, notes, DSpark spec-decode design), 2026-12-02/03. Final and
revise agents received the whole inputs (notes, critiques, drafts) pasted inside the prompt.

## Symptom
Final/revise agents with very large inline prompts never completed, in two separate workflows [reported, owner
observation]. An integrate agent in a later workflow also crashed. No result, no error text kept; usage was spent.

## Root cause
Not isolated (UNVERIFIED). Consistent with prompt size and context pressure, no minimal repro. Re-running with the
inputs as files worked.

## How it was attacked
- What worked: writing inputs to files and passing paths; the agent reads only what it needs (head/grep).
- Dead ends: re-running the same large inline prompt.

## Fix
Rule: workflow agents get a short prompt plus file paths; outputs go to files; the final result is checked by file,
not by the agent's return text. Master plan v2 was then completed (db98a32: 65 findings, 58 applied).

## Cost
Two stalled workflow stages and one crashed agent; token and wall-clock amounts not recorded.

## Generalizable rule
Never inline big inputs into an agent prompt: write them to files and pass paths, and verify completion through the
output file. Treat a silent agent as failed after a timeout.

## Evidence
- Owner report 2026-12-03; `ergo-private @ db98a32`, `@ 2ce7358` (notes produced after switching to files)
- Related: [005](005-idle-agent-contexts-burned-usage-limit.md), [024](024-long-job-blindness-silent-hang.md),
  [../../ops/long-jobs-with-agents.md](../../ops/long-jobs-with-agents.md)
