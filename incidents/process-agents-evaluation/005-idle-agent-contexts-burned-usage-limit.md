---
id: INC-proc-2026-10-17-idle-agent-usage-burn
title: Agent workflows burned the weekly usage limit while idle-waiting on jobs
date: 2026-10-17 / 2026-10-17 (rule written the same day)
project: glm-5.x
tags: [symptom:cost-spike, symptom:quota, layer:agent-workflow, hw:v5e, hw:v6e, stack:tmux]
status: mitigated
---

# Agent workflows burned the weekly usage limit while idle-waiting on jobs

## Context
GLM agent workflows (October 2026 harness study, which ran jobs on spot v5e-16 / v6e-8 and on CPU hosts). Orchestrator
and worker agents held large contexts while TPU or CPU jobs ran. Which jobs were being waited on that night: unknown.

## Symptom
- Night of 2026-10-17: 41M tokens of full-context cache re-writes and about 760M cached reads exhausted the weekly
  usage limit [reported].
- A related earlier event: on 2026-10-15/16 red-team session s3 stopped after 33 minutes with HTTP 429
  `usage_limit_reached` (five-hour window). The
  session stopped mid-work with nothing committed (log entry).
- What it looked like: normal agent progress. Nothing failed until the limit hit.

## Root cause
Agents with 300k to 500k token contexts waited 10 to 25 minutes on jobs. That is longer than the prompt cache lifetime
(about 5 minutes), so every new turn re-cached the whole context. Confirmed from the usage numbers.

## How it was attacked
- What worked: moving all waiting out of agent contexts into scripts.
- Dead ends: recurring polling loops (`/loop`, cron) that re-read the whole conversation each time.

## Fix
User-global rules ("Usage discipline for agents and workflows"):
- launch long jobs detached (tmux/nohup), restartable and self-checkpointing;
- write a handover file of at most 80 lines (done / running where / how to check / next steps) and end the turn with
  a "pending" status;
- a low-effort waiter with a tiny context polls, or a background command exits only when the state changes;
- a fresh worker resumes from the handover;
- one writer per job; after a usage-limit pause, resume instead of restarting.

## Cost
One weekly usage limit: 41M cache-write tokens plus about 760M cached-read tokens [reported]. One red-team session
lost (log entry) [reported].

## Generalizable rule
Never let a big agent context sit idle for more than about 4 minutes. Waiting belongs in a script that exits on a state
change, and resumption belongs to a fresh, small worker reading a handover file.

## Evidence
- [private notes: global agent instructions "Usage discipline for agents and workflows", written from this incident]
- [private notes: glm-5.x decision log]
- `ergo-private/notes/playbook-src/glm.md` §42; `ergo-private/notes/LESSONS.md` §7 #5; `ergo-private/notes/k2-glm-research.md` §3 ("Agent infra losses")
- Related: [../../ops/long-jobs-with-agents.md](../../ops/long-jobs-with-agents.md), [021](021-parallel-agents-contended-shared-hosts.md), [024](024-long-job-blindness-silent-hang.md)
