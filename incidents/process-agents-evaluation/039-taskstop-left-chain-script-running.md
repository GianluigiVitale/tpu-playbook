---
id: INC-proc-2026-12-05-taskstop-left-chain-script-running
title: Stopping a background task killed only its wrapper shell; the chain script it started kept running and would have run a second merge next to its replacement
date: 2026-12-05 / 2026-12-05 (orphan killed by PID)
project: amazon-ergo
tags: [symptom:silent-failure, layer:evaluation, layer:launcher, hw:cpu, stack:tmux]
status: mitigated
---

# A stopped background task left its chain script running

## Context
Pod work is driven by bash chain scripts started from the Windows controller as agent background tasks
(`bash chainNN.sh; grep ... chain.log`). To fix a chain mid-run (add auto-resume of oracle shards), the task running
chain42 was stopped with TaskStop and chain42b was started.

## Symptom
Two hours later `ps -ef | grep chain42` showed both `chain42b.sh` and the old `chain42.sh` alive. The old one had
already passed the step that waits on shard 0 and would have merged the shards and written the verdict on its own,
in parallel with chain42b: two writers on one job.

## Root cause
TaskStop ended the wrapper shell of the background command; under Git Bash on Windows the child `bash chain42.sh`
was not in the same kill scope and was reparented, so it survived.

## How it was attacked
- What worked: `ps -ef | grep chainNN | grep -v grep`, `kill <PID>` of the orphan only, re-list to verify.
- Dead ends: none.

## Fix
After every TaskStop of a job-driving task, list processes by the script name and kill leftovers by PID (never by
pattern), then verify. Chains also take `chain.lock`, but a chain already holding or past the lock is not stopped by it.

## Cost
None realised; caught before the duplicate merge [measured].

## Generalizable rule
Stopping a task is not stopping the job: verify that the job's processes are gone (by name, then kill by PID) before
starting its replacement, or you get two writers.

## Evidence
- `ergo-private` session log 2026-12-05 (chain42 / chain42b)
- Related: [038](038-chain-retry-on-any-failure-and-line-number-header-copy.md), [../ops-pod-infra/031-leftover-oracle-shards-in-shm-trip-ram-watchdog.md](../ops-pod-infra/031-leftover-oracle-shards-in-shm-trip-ram-watchdog.md)
