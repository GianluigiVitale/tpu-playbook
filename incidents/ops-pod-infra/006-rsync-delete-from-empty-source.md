---
id: INC-ops-2026-08-27-rsync-delete-from-empty-source
title: Backup sync with rsync --delete runs against an empty or half-restored source and nearly wipes the bucket copy
date: 2026-05 (near-miss, day unknown) / 2026-08-27 (guarded sync deployed)
project: other
tags: [symptom:data-loss, layer:storage, layer:infra, hw:v4-64, hw:v6e, stack:gcsfuse, stack:gcloud]
status: fixed
---

# Backup sync with rsync --delete runs against an empty or half-restored source and nearly wipes the bucket copy

## Context
The pods (v4-64 and spot v6e/v5e) back up their work tree to GCS with a cron that mirrors with deletion. Occurrences:
- May 2026: a near-miss "nearly wiped 28,713 result JSONs" [reported] (from a half-restored source).
- 2026-08-26: after the maintenance reboot the mount was gone and the sync ran against an empty directory.
- 2026-08-27 evening: first real spot-pod promotion exposed that `setup.sh` step 7 installed a bare
  `rsync -a --delete ${LOCAL_DIR}/ ~/bucket/...`, although the project's agent instructions said every pod got a guarded sync (the guarded
  script existed only on the v4 pod).

## Symptom
No error: a delete-sync from an empty or partial source deletes the matching objects in the mirror. Related defects
found together: the sync log lived inside the mount (it died exactly when needed); step 6 (venv) was fatal under
`set -e`, so a venv failure removed the backup step; promotion left the pod on `main` with none of the local work.

## Root cause
A delete-mirroring backup with no source sanity check, writing through a FUSE mount that silently becomes an empty
local directory when unmounted; docs out of sync with the deployed script; unrelated setup steps coupled by `set -e`.

## How it was attacked
- What worked: reading the deployed script on the pod instead of the docs; checking the mirror object count before
  and after the fix on a live v6e pod (197 objects intact).
- Dead ends: none recorded.

## Fix
[private notes: spot-automation] generates `~/bin/sync-<folder>.sh` that writes straight to `gs://` (API, not the
mount), refuses if the source is missing or has < 50 files (`SKIP: source has only N files (< 50) - refusing -d`),
refuses if the bucket location differs from the baked-in one, logs locally; venv step non-fatal and loud
(`uv venv --clear`); promotion checks for the repo dir, not for `setup.sh` success.

## Cost
No data lost in the documented cases; the May near-miss risked 28,713 result JSONs [reported].

## Generalizable rule
A deleting sync must fail closed on a missing, empty or suspiciously small source and must write through the storage
API, never through a FUSE mount. Prefer non-deleting uploads of immutable run directories.

## Evidence
- [private notes: spot-automation] §5 (Aug 26, Aug 27 evening), §7 "The sync cron"
- [private notes: spot-automation] item 4
- `ergo-private/notes/k6-ops.md` §1(c); `notes/playbook-src/ops-infra.md` incident 9
- Related: [005](005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md), [007](007-backup-sync-silently-not-running.md),
  [008](008-bucket-restore-clobbers-git-checkout.md)
