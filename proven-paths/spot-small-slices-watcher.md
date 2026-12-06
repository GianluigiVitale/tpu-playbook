---
id: PP-spot-small-slices-watcher
title: Spot capacity via queued resources at small slice sizes (v6e-8, v5litepod-16), an autonomous watcher with promotion, and zone choice by measured pod life
projects: [spot-automation, mxu-numerics, glm-5.x]
tags: [layer:infra, hw:v5e, hw:v6e, stack:gcloud]
last-verified: 2026-08-28 (uptime study); used through 2026-10 by mxu-numerics lanes
---

# Spot via small queued resources and a watcher

## When to use
Getting spot TPU time for jobs that fit on 8-16 chips and can checkpoint. Does not apply to the protected on-demand
v4-64 (never touch its queued resource; see [AGENTS.md hard rules](../AGENTS.md#hard-rules)).

## Recipe
- Ask for the smallest slice that fits (v6e-8, v5litepod-16). Large spot slices never landed
  ([dead end](../dead-ends/large-spot-slices-and-on-demand-v6e.md)).
- Choose zones by measured mean pod life (heartbeat-based uptime), not landing rate; never judge a zone on 2 samples.
- Watcher ([private notes: spot-automation]): one QR per zone; delete only FAILED/SUSPENDED after a fresh state
  read; never act on UNKNOWN; save operation ids; refuse forbidden zones in code; promote a pod after 10 min ACTIVE in the
  two stable zones; rehydrate with `setup.sh`; hand over to a per-route agent session. Pub/Sub log sink
  (`instances.insert/delete/preempted`) replaces polling.
- Notify without an agent polling: a notifier script as one background command that exits once when the ACTIVE set
  changes (`QR_STABLE_S=300`).
- Spot lane automation for experiments: [private notes: mxu-numerics] (hygiene, atomic GCS claim of
  an instance letter, bring-up, gate, queue), `tpu_queue.sh` (flock, one TPU process per host), `lane_done.py`.

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Spot compute collected | 249.1 h over 84 pods; longest 70.2 h | reported | 2026-08-25..28 | [private notes: spot-automation] §14 |
| Mean pod life | zone-EU-b v5e-16 36.6 h; zone-US-central v5e-16 35.1 h; zone-EU-a v6e-8 21.3 h; zone-US-east v6e-8 0.5 h (77 pods) | reported | same | same |
| First small-slice landing after switching size | 5.2 min | reported | 2026-08-25 | [private notes: spot-automation]; §5 |
| Rehydration (`setup.sh --folder=glm-tpu`) | 8 m 18 s on v4 | reported | 2026-08-26 | [private notes: spot-automation] §5, §7 |
| Heartbeat vs controller-observed uptime | 146.9 vs 129.9 h (controller logs are a lower bound) | reported | 2026-08 | [private notes: spot-automation] |
| Env restore from tarball + same-region models | 32 GB of models in ~1 min | reported | 2026-10 | `ergo-private/notes/playbook-src/mxu.md` P4 (the runbook §0.8 itself plans ~70 MB/s) |

## Pitfalls
- Watcher died silently behind an intercepting proxy (`CERTIFICATE_VERIFY_FAILED` for gcloud only) and looked like
  credential expiry; 67 min unsupervised.
- SUSPENDED queued resources hold the zone slot; spot preemption splits paired runs across instances.
- Planning agents once proposed deleting the shared v4 pod and all queued resources: refuse in code.

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` "Proven paths"; incidents 1, 2, 12, 14, 35, 37
- `ergo-private/notes/k6-ops.md` §1 (b), (c); `ergo-private/notes/playbook-src/mxu.md` P4
