---
id: INC-ops-2026-12-05-leftover-oracle-shards-trip-ram-watchdog
title: CPU-oracle shards exited 75 mid-run because finished runs' shard dirs still sat in /dev/shm (79 GB on one host) and pushed MemAvailable under the 120 GB watchdog floor
date: 2026-12-05 / 2026-12-05 (dirs removed, shards resumed; cleanup made a mandatory step)
project: amazon-ergo
tags: [symptom:oom-host, symptom:silent-failure, layer:evaluation, layer:infra, hw:v4-64, hw:cpu, stack:tmux]
status: mitigated
---

# CPU-oracle shards tripped the RAM watchdog because old shard dirs filled /dev/shm

## Context
Ergo (1.1T MoE) on the shared TPU v4-64 pod. The deferred CPU oracle runs as 4 detached shards (tmux, one per host
w0/w6/w4/w5), each streaming ~700 GB of weights layer by layer, with per-layer intermediate files under
`/dev/shm/ergo/oracle-shards/<run>/` plus a shared `/dev/shm/ergo/oracle-cache`. A RAM watchdog in the oracle exits
75 when MemAvailable < 120 GB, because the hosts are also pod workers and the launch preflight needs >= 120 GB.

## Symptom
Shards 0 (w0) and 2 (w4) ended `EXIT 75` about 75 min into a run; w6 and w5 finished. Looked like the oracle had
grown its own footprint.

## Root cause
/dev/shm is RAM. Shard dirs (and a merge dir) from five earlier finished oracle runs (bko, cp1b2, ho24, hop, rsB)
were never deleted: 79 GB on w0 alone. The new shard's working set on top of them crossed the 120 GB floor. Confirmed
by `du -sh` per run dir on the host (exact paths, local tmpfs) and by the shards finishing after deletion.

## How it was attacked
- What worked: list `/dev/shm/ergo/oracle-shards/*` on every shard host, delete only finished runs whose shards were
  already uploaded to the bucket (`--shard-upload`), rerun the same oracle shard launch command (it resumes from its checkpoint).
- Dead ends: none; the watchdog did its job (it protected launches) and the exit code named the cause.

## Fix
Procedure: cleanup of `/dev/shm/ergo/oracle-shards/<run>` and the merge dir on every shard host is a step of every
oracle run, right after the verdict. The waiter chain now auto-resumes a shard on exit 1/75 up to 3 times and merges
only when all shards report EXIT 0. A resumed shard can restart its pass from layer 0 (w4 did), so a 75 costs up to a
full shard wall time.

## Cost
~2 h of oracle wall time on two shards [measured]; no pod launch was blocked.

## Generalizable rule
Anything a job writes to /dev/shm is resident RAM on a shared host: delete it when the job ends, as a step of the
job, not as an occasional cleanup, and make waiters resume on the watchdog code instead of merging partial results.

## Evidence
- `ergo-private/notes/serve-smoke-handover.md` (L5 v2 oracle run l5o-20261205-044301)
- Related: [030](030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md), [../process-agents-evaluation/039-taskstop-left-chain-script-running.md](../process-agents-evaluation/039-taskstop-left-chain-script-running.md)
