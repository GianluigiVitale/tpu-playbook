---
id: INC-ops-2026-07-04-terminal-qrs-hold-quota-watcher-death
title: Dead queued resources (SUSPENDED, stale SUSPENDING, stuck PROVISIONING) hold the zone quota while the watcher itself died silently
date: 2026-07-04 / 2026-08-28 (reaper + liveness fixed)
project: other
tags: [symptom:quota, symptom:silent-failure, layer:infra, hw:v4-64, hw:v6e, hw:v5e, stack:gcloud]
status: fixed
---

# Dead queued resources (SUSPENDED, stale SUSPENDING, stuck PROVISIONING) hold the zone quota while the watcher itself died silently

## Context
Queued resources (QRs): one concurrent slice per zone per accelerator type; quota per zone in TensorCores, and a
small zone quota can equal exactly one slice. A controller-side watcher drives the QRs.

## Symptom
- 2026-07-04: a stale QR in `SUSPENDING` had used up the zone quota (`RESOURCE_EXHAUSTED`).
- An early version of the spot watcher matched only `SUSPENDING`, so a `SUSPENDED` QR sat forever holding the zone slot.
- One QR stuck in `PROVISIONING` for 3 h 8 m before dying (real provisioning: 3-52 min), holding the only slot.
- 2026-08-27 13:22: watcher and listener both stopped, nothing in either `.err`; 67 min unnoticed; `YOUR_V6E_INSTANCE` went
  `SUSPENDED` and held its zone slot until a restart reaped it (cause: a local proxy, see
  [019](019-proxy-mimics-credential-failure.md)).
- A legacy Pub/Sub listener attributed an old VM to a new QR (retained events carried zone-only labels).

## Root cause
Terminal and stuck QRs keep their quota until deleted; the reaper did not cover every terminal state; the watcher had
no liveness check of its own.

## How it was attacked
- What worked: per-state handling table; fresh state read right before any delete; heartbeat-based truth from pods.
- Dead ends: none recorded.

## Fix
[private notes: spot-automation] ([private commits]; documented in [private commit]): reap both `SUSPENDED` and `FAILED` after a fresh state read; reap
`PROVISIONING` > 90 min; never age out `WAITING` (one landing after 3.3 h); `UNKNOWN` => take no action; persist
intent + operation id before moving on; a read-only status script; 30 s pod heartbeat to Pub/Sub, a listener
raises `pod.silent` after 150 s; a one-shot notifier and legacy listener disabled (Oct 2026).
Never apply any of this to the on-demand v4 QR (RULE ZERO; [proc 022](../process-agents-evaluation/022-planning-agents-proposed-deleting-pod.md)).

## Cost
67 min unsupervised; a zone slot blocked; a v4 re-provision delayed on 2026-07-04 [reported].

## Generalizable rule
Dead or terminal QRs consume quota: the reaper must handle every terminal state and stuck provisioning, act only on a
fresh read, do nothing on UNKNOWN, and the watcher itself needs an external liveness signal.

## Evidence
- [private notes: spot-automation] §4 (SUSPENDED, PROVISIONING, RESOURCE_EXHAUSTED), §5 (Jul 4,
  Aug 27 13:22), §9, §10; [private notes: spot-automation] item 7
- `ergo-private/notes/k6-ops.md` §1(a), §1(c), §1(e); `notes/playbook-src/ops-infra.md` incident 12
- Related: [014](014-large-spot-slices-never-land.md), [018](018-credential-expiry-and-sa-role-gaps.md), `toolbox/`
