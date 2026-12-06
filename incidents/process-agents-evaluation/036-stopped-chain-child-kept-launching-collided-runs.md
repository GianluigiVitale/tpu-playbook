---
id: INC-proc-2026-12-03-stopped-chain-child-kept-launching
title: Stopping a background launch chain did not stop its child; three pod launches collided and a run died (signal 6)
date: 2026-12-03 / 2026-12-03
project: amazon-ergo
tags: [symptom:crash, symptom:silent-failure, layer:agent-workflow, layer:launcher, hw:v4-64, stack:tmux]
status: mitigated
---

# Stopped chain's child kept launching

## Context
Pod runs were queued back to back by a local bash chain (wait for run, launch next). The chain was replaced by a new
one; the old one was stopped via the agent's task stop.

## Symptom
Three launches started within minutes on the same pod; one died with `coordination_service.cc:520 ... signal 6`.
A launch that printed "failed" had in fact STARTED on some ranks.

## Root cause
Task stop killed the parent shell, not its running child (a launch-with-retry and its wait loop), which continued and
retried. The retry treated a partial start (some ranks STARTED, rc != 0) as "not started" and launched again.

## How it was attacked
- What worked: tracing the three launches back to their parent: the old chain's child (launch-with-retry and its
  wait loop) had survived the task stop, and it retried after a partial start (some ranks STARTED, rc != 0).
- Dead ends: stopping a chain with the agent's task stop alone; it kills only the parent shell.

## Fix
- One lock directory (`mkdir chain.lock`, removed on EXIT) that every chain must hold before launching.
- Launch helper reads STARTED lines; any rank STARTED counts as started (no retry, wait on it).
- New chains wait for the lock instead of replacing the old chain.
- Recurred 2026-12-05 ([proc-039](039-taskstop-left-chain-script-running.md)): the lock does not stop a chain already
  past it; after any task stop, list the chain's processes by name and kill leftovers by PID.

## Cost
About 10 min of pod time and one lost run. [measured]

## Generalizable rule
Serialize pod launches with a lock, not by killing the previous orchestrator; treat a partial start as started.

## Evidence
- ergo-private/notes/DONT-REPEAT.md #42
- Related: [proc-039](039-taskstop-left-chain-script-running.md) (recurrence), [proc-038](038-chain-retry-on-any-failure-and-line-number-header-copy.md) (retry loop on deterministic
  errors, shared header file), [mh-021](../multihost-launch-runtime/021-collect-into-repo-dirtied-tree-blocked-launches.md)
