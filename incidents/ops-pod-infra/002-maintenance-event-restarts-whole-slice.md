---
id: INC-ops-2026-09-24-maintenance-event-restarts-whole-slice
title: simulate-maintenance-event on one worker took all 8 v4-64 workers dark
date: 2026-09-24 / 2026-09-24 (pod deleted and requeued by the owner)
project: other
tags: [symptom:ssh-unreachable, symptom:data-loss, layer:infra, hw:v4-64, stack:gcloud]
status: wont-fix
---

# simulate-maintenance-event on one worker took all 8 v4-64 workers dark

## Context
Same day as [001](001-host-ram-runaway-freezes-worker.md): worker 0 of `YOUR_QR_NAME` was frozen by host-RAM
exhaustion. The goal was to reboot only worker 0.

## Symptom
`gcloud compute tpus tpu-vm simulate-maintenance-event ... --workers=0` issued at 09:17Z; all 8 workers went dark at
09:19:56Z, not only worker 0 [reported].

## Root cause
Maintenance on a TPU slice is slice-wide (Google docs: an event on one VM interrupts the whole slice). There is no
API that reboots a single TPU worker; the only per-worker reboot is `sudo reboot` over SSH, impossible once the host
is frozen. Stop/start is not supported for queued-resource slices.

## How it was attacked
- What worked: nothing remote. After ~1 h dark the owner deleted the QR and queued a new one.
- Dead ends: the maintenance event itself (this incident).

## Fix
Procedure, not code:
- Never issue `simulate-maintenance-event`, `tpu-vm update|delete|attach-disk` or any `queued-resources *` call on the
  shared pod (playbook hard rule 1). If a worker freezes: wait, ask the owner; ask Google Cloud support for a
  guest-agent restart, explicitly not node deletion.
- Enforced in code in spot-automation: `Assert-SafeTarget` refuses `YOUR_ZONE`, `YOUR_TPU_NAME*`,
  `*v4-64*` (later versions refuse any `*v4*` name) (see [proc 022](../process-agents-evaluation/022-planning-agents-proposed-deleting-pod.md)).

## Cost
Whole pod lost: ~1 h dark, then delete + requeue of the on-demand QR (queue position, new IPs, full re-setup of all
hosts) [reported].

## Generalizable rule
On a TPU slice there is no per-worker reboot: any maintenance/restart action hits every worker. Treat these
commands as pod-destroying and keep them out of every script and agent prompt.

## Evidence
- [private notes: spot-automation] §4 "Do NOT fix a frozen worker with simulate-maintenance-event", §5 (Sep 24)
- `ergo-private/notes/k6-ops.md` §1(c), §1(e) RULE ZERO; `notes/playbook-src/ops-infra.md` incident 7
- Related: [001](001-host-ram-runaway-freezes-worker.md), `AGENTS.md` hard rule 1
