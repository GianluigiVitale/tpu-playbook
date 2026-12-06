---
id: INC-proc-2026-07-12-long-job-blindness
title: An agent watched a hung long job for 4.5 h without noticing
date: 2026-07-12 / 2026-07-12 (liveness protocol adopted)
project: other (side project; same class in mxu-numerics)
tags: [symptom:hang, symptom:silent-failure, layer:agent-workflow, layer:serving, hw:gpu, stack:bash]
status: fixed
---

# An agent watched a hung long job for 4.5 h without noticing

## Context
a GPU side project with a local inference server, 2026-07-12. Not TPU, but the agent pattern is the
same on any pod: a long job launched and "monitored" by an agent.

## Symptom
4.5 h passed with no progress, and the agent did not notice. The engine had wedged while holding its sockets
("Engine protocol startup was aborted"). `/v1/models` still listed models the engine could not load.

## Root cause
- The launch was piped through `| tail`, which buffers until exit, so the log showed nothing new.
- The monitor watched a signal that the running phase never updated.
- The preflight used `/v1/models`, which proves nothing about serving.
Confirmed by the post-incident review.

## How it was attacked
- What worked: a heartbeat written by the work itself, plus a real-completion preflight.
- Same class elsewhere: a mxu-numerics v5e US landing ran 13 minutes unwatched; a spot watcher and listener died silently
  and left 67 minutes unsupervised (see [../ops-pod-infra/](../ops-pod-infra/)).

## Fix
A heartbeat module stamped on every successful call; preflight with a real completion; unbuffered `python -u` with
a direct redirect to file; a staleness alarm at about 15 minutes; a known recovery recipe per wedge signature
([private notes: side project]).

## Cost
4.5 h of wall-clock [reported].

## Generalizable rule
Every long job writes a heartbeat from the work itself and a watcher script alarms on staleness; never pipe a launch
through head/tail/grep, and preflight with a real request, not a listing endpoint.

## Evidence
- [private notes: side project]
- `ergo-private/notes/playbook-src/ops-infra.md` §35, §41; [private notes: shared-pod infra] §4; `ergo-private/notes/k6-ops.md` §1(c)
- Related: [005](005-idle-agent-contexts-burned-usage-limit.md), [../../ops/long-jobs-with-agents.md](../../ops/long-jobs-with-agents.md)
