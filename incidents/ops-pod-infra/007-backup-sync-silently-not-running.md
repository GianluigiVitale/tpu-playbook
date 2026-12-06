---
id: INC-ops-2026-07-16-backup-sync-silently-not-running
title: The bucket backup never ran or silently stopped for weeks; git was the only copy
date: 2026-07-16 / 2026-08-27 (guarded sync + set -e decoupling)
project: glm-5.x, other
tags: [symptom:silent-failure, symptom:data-loss, layer:storage, layer:infra, hw:v4-64, stack:gcloud]
status: fixed
---

# The bucket backup never ran or silently stopped for weeks; git was the only copy

## Context
v4-64 pod, 5-minute code/result backup cron to GCS installed by `setup.sh`. Occurrences:
- glm-tpu, found 2026-07-16/17 after the pod was recreated: the mirror `gs://.../repos/glm-tpu/` had never existed.
- spot-automation v4 pod: rsync cron stopped 2026-07-30 21:25 and nobody noticed for 3 weeks.
- spot-automation spot pods, 2026-08-27: a venv failure in `setup.sh` step 6 skipped step 7 (backup cron), twice.

## Symptom
No error anywhere; the backup simply did not exist or was stale when it was needed (GLM: after all 8 disks were
wiped by the recreation).

## Root cause
- GLM: in `setup.sh`, `source ~/.local/bin/env` aborted under `set -e` whenever uv skipped writing that file, so the
  cron was never installed.
- v4 pod: cron death cause unknown.
- Spot pods: the env step and the backup step were coupled by `set -e`.

## How it was attacked
- What worked: listing the bucket prefix after the loss (GLM); timeline reconstruction (v4 pod).
- Dead ends: none recorded.

## Fix
- GLM: fixed `setup.sh`, `scripts/provision_worker_glm.sh`, same-region artifact mirroring; a 26-agent audit confirmed
  no lost commits because of git push discipline (`glm-tpu @ 80e21e9c`, 2026-07-16 recovery commit).
- spot-automation: env steps non-fatal and loud, guarded direct-to-gs sync with a local log; "verify the
  bucket rsync cron actually runs" is item 5 of the fresh-pod checklist.

## Cost
No work lost in either case thanks to git; the GLM recreation still lost all uncommitted host state [reported].

## Generalizable rule
A backup without a freshness check is not a backup: verify it exists by listing it after setup and alarm on staleness;
keep env/setup failures from disabling the backup; push to git after every job.

## Evidence
- `glm-tpu @ 80e21e9c` (setup.sh cron-abort root cause, 26-agent audit); glm-tpu `RESEARCH_LOG` 2026-07-16 23:55, 07-17 03:15; `notes/playbook-src/glm.md` incident 16
- [private notes: spot-automation] §5 (Jul 30, Aug 27 evening), §6 item 5; [private notes: spot-automation]
- `ergo-private/notes/k6-ops.md` §1(c); `notes/playbook-src/ops-infra.md` incident 10
- Related: [006](006-rsync-delete-from-empty-source.md), [009](009-pod-recreation-wipes-host-state.md)
