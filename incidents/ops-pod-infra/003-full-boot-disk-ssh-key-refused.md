---
id: INC-ops-2026-06-27-full-boot-disk-ssh-key-refused
title: "Server refused our key" on every worker: the boot disk was full, not an auth problem
date: 2026-06-27 / 2026-08-23 (pod recreated; prevention in place)
project: other
tags: [symptom:ssh-unreachable, layer:storage, layer:infra, hw:v4-64, stack:gcloud, stack:libtpu]
status: mitigated
---

# "Server refused our key" on every worker: the boot disk was full, not an auth problem

## Context
On-demand v4-64 `YOUR_TPU_NAME` (QR booted 2026-07-16; earlier pod before that), 97 GB root disk per host.
Occurrences: 2026-06-27 (workers 1-7 revived by a metadata toggle, worker 0 stayed wedged), 2026-07-03 (toggle again:
workers 1,5,6,7 up; 0,2,3,4 down), 2026-08-23 (dead pod-wide).

## Symptom
```
Server refused our key
```
followed by a password prompt, on all workers. sshd reachable; password auth never works on these VMs.

## Root cause
Most likely a full boot disk (Google's documented cause): the guest agent writes the session key into
`~/.ssh/authorized_keys` and fails silently when the disk is full. `/tmp/tpu_logs` (libtpu logs) never rotates.
Not confirmed on-host (no access); the decisive test was a brand-new username (`rescue`) also being refused, i.e. the
agent could not write to disk at all. Alternative not excluded: accounts daemon disabled in `instance_configs.cfg`.

## How it was attacked
- What worked: elimination (2026-08-23), then recreate.
- Dead ends (do not re-test): project metadata (`commonInstanceMetadata` null), node `enable-oslogin=false`,
  metadata toggle true->false, fresh key propagation, pruning stale keys, new ed25519 key with clean comment, plink and
  OpenSSH, all workers, new username `rescue`.

## Fix
- No remote fix: pods have no stop/start; the pod was recreated (old QR -> new QR).
- Prevention ([private notes: spot-automation] §6): `df -h /` before loading anything; `TPU_STDERR_LOG_LEVEL=1` in
  `/etc/environment`; cron `find /tmp/tpu_logs -type f -mtime +1 -delete` (hourly trim in the spot startup script);
  disk guard at the top of `setup.sh`; heartbeat reports `diskPct`.
- On 2026-12-02 worker 7 of the current pod had **0 bytes free** on root (see [004](004-root-disk-filled-by-dumps-and-logs.md)).

## Cost
A full day of debugging on 2026-08-23 plus pod recreation and re-queue [reported]. Root disk was at 74 % (26 GB free)
on 2026-06-27 and had been flagged as a risk [reported].

## Generalizable rule
A refused key that also refuses a never-seen username means "the guest agent cannot write", i.e. disk full; stop
debugging auth. Guard root-disk free space on every TPU VM before every job and cap libtpu logs.

## Evidence
- [private notes: spot-automation] §4 "Server refused our key", §5 (Jun 27, Jul 3, Aug 23), §6 items 1-6
- `ergo-private/notes/k6-ops.md` §1(c); `notes/playbook-src/ops-infra.md` incident 11
- Related: [004](004-root-disk-filled-by-dumps-and-logs.md), [009](009-pod-recreation-wipes-host-state.md)
