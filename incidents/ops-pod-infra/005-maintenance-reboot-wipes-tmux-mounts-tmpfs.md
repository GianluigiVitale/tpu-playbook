---
id: INC-ops-2026-08-26-maintenance-reboot-wipes-tmux-mounts-tmpfs
title: Unannounced maintenance reboot of the on-demand pod kills tmux, drops gcsfuse mounts and empties /dev/shm
date: 2026-08-26 / open (cannot be prevented; recovery is procedural)
project: other, mxu-numerics
tags: [symptom:data-loss, symptom:silent-failure, layer:infra, layer:storage, hw:v4-64, hw:v6e, stack:tmux, stack:gcsfuse]
status: mitigated
---

# Unannounced maintenance reboot of the on-demand pod kills tmux, drops gcsfuse mounts and empties /dev/shm

## Context
On-demand v4-64 `YOUR_QR_NAME`, 2026-08-26 19:13Z, Google host maintenance. Long work ran in a tmux session `glm`,
the bucket was mounted by hand at `~/bucket`, a cron synced the work tree into the mount.
Also: on 2026-10-10 the spot v6e-8 instance `YOUR_V6E_INSTANCE` (mxu-numerics) was taken down by a maintenance event at
13:05:18Z, mid-lane.

## Symptom
- tmux session `glm` gone; `~/bucket` unmounted, so it became an ordinary empty directory; the sync cron ran against
  that empty directory and failed (it could also have mirrored emptiness, see [006](006-rsync-delete-from-empty-source.md)).
- `tpu-vm describe` health `UNHEALTHY_MAINTENANCE`, uptime reset; QR still `ACTIVE`, IPs unchanged.
- After the fix, both gcsfuse systemd units still reported `inactive` on 2026-08-27/28 and the mount was absent.

## Root cause
An on-demand pod is never preempted but IS rebooted for maintenance, without warning. Processes, manual mounts and
tmpfs (`/dev/shm`) do not survive a reboot; only disk and the bucket do.

## How it was attacked
- What worked: comparing uptime/health with the job state; `mount | grep -c gcsfuse` after the reboot.
- Dead ends: "write a systemd unit for the mount" was declared done but never verified: both units were `inactive`.

## Fix
- Sync guards (direct-to-`gs://`, refuse empty source; [006](006-rsync-delete-from-empty-source.md)); systemd mount
  units ([private notes: spot-automation]) that must be checked after every boot.
- Recovery design used afterwards: jobs checkpoint to disk/GCS, a once-per-boot launch marker `launched-<boot_id>`
  (GLM autorun launcher), `boot_id` + guest attribute `lifecycle booted` checked before every launch; runs
  whose host boot changed are marked preempted, not failed; idempotent bootstrap of tmpfs state (venv tarball, compile
  cache, code bundle by sha) from GCS.
- Remaining: nothing prevents the reboot itself.

## Cost
Lost tmux job and a failed sync on 2026-08-26 [reported]; no data loss reported. Exposure for tmpfs-resident state
(e.g. a packed checkpoint in `/dev/shm`, ~98 GB/host for GLM) is a full re-pack [estimate].

## Generalizable rule
Treat every TPU VM, on-demand included, as rebootable at any moment: everything in tmux, tmpfs or a manual mount must
be rebuildable from disk/GCS by one idempotent command, and mounts/units must be verified, not assumed.

## Evidence
- [private notes: spot-automation] §5 (Aug 26 19:13Z), §6 items 8-9, §11 "The thing to understand", §7 sync section
- [private notes: spot-automation] items 2-3
- [private notes: mxu-numerics] L898 (`YOUR_V6E_INSTANCE` "preempted by a maintenance event at 13:05:18Z"); `notes/playbook-src/mxu.md` incident 34
- `ergo-private/notes/k6-ops.md` §1(c), §5 item 1; `notes/LESSONS.md` #52
- Related: [006](006-rsync-delete-from-empty-source.md), [026](026-removeipc-wipes-dev-shm.md), `ops/launch-and-recovery.md`
