---
id: PP-pod-hardening-and-idempotent-bootstrap
title: Treat every TPU VM as rebootable - harden memory/disk at boot, bootstrap idempotently from GCS by sha, check boot_id before launch
projects: [spot-automation, glm-5.x, deepseek-v4.1, mxu-numerics]
tags: [layer:infra, layer:launcher, hw:v4-64, hw:v5e, hw:v6e, stack:gcloud, stack:tmux]
last-verified: 2026-08-26 on YOUR_TPU_NAME (rehydration measured); used through 2026-11
---

# Pod hardening and idempotent bootstrap

## When to use
Always. On-demand pods get maintenance reboots without warning (2026-08-26 19:13Z on the v4-64: tmux, gcsfuse mounts
and /dev/shm wiped, QR still ACTIVE); spot pods vanish; a full boot disk or a RAM runaway kills a worker for good
(no per-worker reboot exists).

## Recipe
- Boot hardening ([private notes: spot-automation]): `user.slice` 90 % memory cap, earlyoom, persistent journal;
  `TPU_STDERR_LOG_LEVEL=1`; trim `/tmp/tpu_logs`; `df -h /` guard before writing; guarded direct-to-GCS sync (never via a mount).
- Idempotent bootstrap: env + code + weights restored from GCS by sha (`setup.sh`); env steps non-fatal under `set -e`
  (a venv failure once skipped the backup cron twice).
- Before every launch: check `boot_id`, root disk free on all hosts, `/dev/accel*` holders, and that the commit on every
  host matches (stale worker code ruined a night of GLM fix tests).
- Re-clone from GitHub rather than trusting rsync-restored copies (stale non-editable dirs, dropped exec bits).
- Repair uv venvs whose interpreter symlink dangles after a restore (`uv python install 3.12`).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Rehydration `setup.sh --folder=glm-tpu` | 8 m 18 s on v4 | reported | 2026-08-26 | [private notes: spot-automation] §5 (2026-08-26 entry) and §7 |
| Results restored after a preemption rebuild | 81,288 JSONs; derived CSVs reproduced byte-identically | reported | 2026-06 | `ergo-private/notes/k6-ops.md` §2 (b) |

## Pitfalls
- Full boot disk -> "Server refused our key" on every worker; no remote fix ([dead end](../dead-ends/ssh-key-revival-on-full-disk-pod.md)).
- Writing a systemd unit is not the unit working (both gcsfuse units reported inactive for days).
- Bucket rsync cron died silently for 3 weeks: alarm on staleness.
- Details: [ops/launch-and-recovery.md](../ops/launch-and-recovery.md), [ops/shared-pod.md](../ops/shared-pod.md).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` "Proven paths" (pod hardening); incidents 7-11, 18
- `ergo-private/notes/k6-ops.md` §1 (c), §5; `ergo-private/notes/k3-deepseek.md` §3 item 18
