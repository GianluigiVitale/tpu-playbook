---
id: INC-ops-2026-07-04-create-command-traps
title: TPU create commands fail on track and network flags (alpha track vs spot, missing --subnetwork)
date: 2026-07-04 / 2026-08 (verified commands kept in repo)
project: other
tags: [symptom:crash, layer:infra, hw:v4-64, hw:v6e, hw:v5e, stack:gcloud]
status: fixed
---

# TPU create commands fail on track and network flags (alpha track vs spot, missing --subnetwork)

## Context
spot-automation / research-program creating TPU VMs and queued resources under a quota, Jul-Aug 2026.

## Symptom
```
STANDARD provisioning model is incompatible with spot requests
```
(spot create on the `alpha` track). The v4 re-provision on 2026-07-04 first failed for a missing `--subnetwork`.

## Root cause
- The `gcloud alpha` track sends a provisioning model incompatible with `--spot`.
- Some TPU regions (here: the v4-64's region) have no auto-mode VPC; there `--subnetwork=<region>-default` is mandatory; in the spot zones the
  same flag errors.

## How it was attacked
- What worked: one variable per retry; recording the working command per zone/type.
- Dead ends: none recorded.

## Fix
Use `gcloud compute` (not `alpha`) for spot creates; `--subnetwork=<region>-default` where the region has no auto-mode VPC; `--spot`,
never `--preemptible` (24 h cap); check which services and zones your quota covers before creating anything; QRs can be time-windowed with
`--valid-after-time/--valid-until-time`. Metadata: `tpu-vm update --update-metadata KEY=VALUE` only;
`--metadata-from-file` replaces the whole set. On the shared v4 pod none of these commands may be run by a project
agent (playbook hard rule 1).

## Cost
Failed creates and a delayed re-provision [reported]; hours unknown.

## Generalizable rule
Keep one verified create command per zone and accelerator type in the repo and copy it; do not improvise flags.

## Evidence
- [private notes: spot-automation] §3 "Create", "Metadata", §4, §5 (Jul 4)
- [private notes: research-program] "Operating Rules"; [private notes: study-a] rules 1-8
- `ergo-private/notes/k6-ops.md` §1(e), §2(e); `notes/playbook-src/ops-infra.md` incident 16
- Related: [017](017-terminal-qrs-hold-quota-watcher-death.md)
