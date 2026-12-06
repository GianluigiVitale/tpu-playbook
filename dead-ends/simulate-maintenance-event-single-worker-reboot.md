---
id: DE-simulate-maintenance-event-single-worker-reboot
title: Rebooting one frozen TPU worker with `simulate-maintenance-event --workers=0`
date: 2026-09-24
projects: [deepseek-v4, spot-automation]
tags: [layer:infra, hw:v4-64, stack:gcloud]
verdict: dead (no per-worker reboot exists on a TPU slice)
---

# Rebooting one frozen worker with simulate-maintenance-event

## The idea
Worker 0 of the v4-64 was unreachable (`Connection timed out during banner exchange`) after a RAM runaway while the
other 7 were fine. A maintenance event targeted at `--workers=0` looked like a per-worker reboot.

## What was tried
`gcloud ... tpu-vm simulate-maintenance-event --workers=0` on the queued-resource slice, 2026-09-24.

## Why it failed
It restarted the whole slice: all 8 workers dark at 09:19:56Z. There is no API that reboots one TPU worker, and
stop/start is unsupported for queued-resource slices. The underlying freeze (DSV4 274 GB checkpoint loaded on w0 only:
free RAM 284 GiB -> 6.7 GiB in ~3 min, no swap, thrash) has no remote fix once sshd is mute.

## Cost
~1 h with the pod dark; the owner deleted the QR and re-queued a new one (new IPs, ssh config rewrite, full
re-setup). [reported] Any job running on the other 7 workers was lost with the slice restart (unverified: no job-loss
record in the sources).

## Revisit only if
Google ships a per-worker reset for TPU slices. Until then this command is on the forbidden list for the shared pod
([AGENTS.md hard rule 1](../AGENTS.md#hard-rules)). Prevent instead: per-host RAM budget, a host OOM-guard script (user.slice 90 %
cap, earlyoom), never a whole checkpoint on one host ([dead end](whole-checkpoint-in-one-host-ram.md)).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incident 7; `ergo-private/notes/k6-ops.md` §1 (c), §5 item 4
- [private notes: spot-automation] §4 "banner exchange", §5 (2026-09-24); [private notes: spot-automation] (private commit)
