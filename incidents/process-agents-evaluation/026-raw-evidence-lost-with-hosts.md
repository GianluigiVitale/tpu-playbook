---
id: INC-proc-2026-10-15-evidence-lost-with-hosts
title: Raw per-item evidence was lost when study hosts were reclaimed, preempted or their tmpfs emptied
date: 2026-10-15 / open (reported numbers checkable only against receipt hashes)
project: glm-5.x
tags: [symptom:data-loss, layer:evaluation, layer:storage, hw:v5e, hw:v6e, hw:cpu, stack:gcloud]
status: mitigated
---

# Raw per-item evidence was lost when study hosts were reclaimed, preempted or their tmpfs emptied

## Context
GLM "Lowerprint" harness study and its paper, October 2026, on spot v5e/v6e slices and rented CPU hosts. Raw per-item
results lived on the hosts (often on tmpfs) until collected.

## Symptom
- Several study files and per-item raw rows were lost when the hosts were reclaimed; core numbers became checkable only
  against receipt hashes. Mock reviewers flagged it repeatedly.
- 2026-10-16: the CPU host was preempted at 00:48Z, 20 minutes after the last red-team session ended, before sessions
  s2, s3, s4 and s6 were collected (log entry).
- 2026-10-15: the models directory in host memory (`/dev/shm`) was emptied under a running session (log entry).

## Root cause
Evidence stayed on ephemeral hosts until a separate collection step. Confirmed by the decision log and later reviews.

## How it was attacked
- What worked: receipts pinned by SHA-256 in `receipts.lock.json` kept the numbers verifiable; repeat sessions replaced
  lost evidence under a pre-stated stop rule.
- Dead ends: unknown.

## Fix
Evidence leaves the host before it can be lost: non-deleting per-host uploads every 5 minutes, raw per-item data in the
bucket (not pod tmpfs), immutable timestamped run directories, device_kind + hostnames + boot ids in every receipt. An
external auditor made this an approval condition.

## Cost
Reviewers did not credit numbers whose raw rows were gone [reported]; four red-team sessions' evidence lost
[reported].

## Generalizable rule
Upload raw per-item evidence continuously, without deletes, to durable storage while the job runs; a result whose raw
data exists only on a pod host or tmpfs is not yet a result.

## Evidence
- [private notes: glm-5.x decision log]
- [private notes: glm-5.x] (as cited in `ergo-private/notes/k6-ops.md` §4)
- `ergo-private/notes/k1-glm-main.md` §F item 8; `ergo-private/notes/LESSONS.md` §8 #59, #69
- Related: [012](012-skip-if-exists-fake-replication.md), [028](028-preemption-split-paired-runs.md), [../../ops/buckets-and-cost.md](../../ops/buckets-and-cost.md)
