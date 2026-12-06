---
id: INC-ops-2026-05-30-data-disk-hot-attach-fails
title: A data disk cannot be hot-attached to a running TPU VM ("internal error")
date: 2026-05-30 / 2026-05-30 (worked around)
project: other
tags: [symptom:crash, layer:storage, layer:infra, hw:v6e, stack:gcloud]
status: wont-fix
---

# A data disk cannot be hot-attached to a running TPU VM ("internal error")

## Context
study-a on spot v6e-8, 2026-05-30: Llama-3.1-70B BF16 (~132 GB) did not fit next to the 100 GB boot disk.

## Symptom
`gcloud alpha compute tpus tpu-vm attach-disk` (500 GB) -> backend "internal error"; the `data_disks` PATCH is
accepted but the operation fails.

## Root cause
Not supported on a running TPU VM in practice [reported]; extra disks only at create time (`--data-disk`).

## How it was attacked
- What worked: nothing on the live VM.
- Dead ends: `attach-disk`, the `data_disks` PATCH.

## Fix
Served the model from gcsfuse with eager loading rather than recreate the spot node; plan disks at create time.
On the shared v4 pod `attach-disk` is forbidden anyway and the pod cannot be recreated, so disk, RAM and tmpfs are the
fixed envelope.

## Cost
Unknown (part of the 2026-05-30 session).

## Generalizable rule
Size boot and data disks at create time; never plan on attaching storage to a live TPU VM.

## Evidence
- [private notes: study-a] §3.5
- `ergo-private/notes/k6-ops.md` §2(c), §5 item 4; `notes/playbook-src/ops-infra.md` incident 24
- Related: [004](004-root-disk-filled-by-dumps-and-logs.md)
