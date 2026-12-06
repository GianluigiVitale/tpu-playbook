---
id: DE-hot-attach-data-disk
title: Hot-attaching a data disk to a running TPU VM
date: 2026-05-30
projects: [study-a]
tags: [layer:infra, layer:storage, hw:v6e, stack:gcloud]
verdict: dead (create-time only)
---

# Hot-attaching a data disk

## The idea
A 70B bf16 model (~132 GB) did not fit the 100 GB boot disk of a v6e-8; attach a 500 GB data disk to the running VM.

## What was tried
`gcloud alpha compute tpus tpu-vm attach-disk`, and a `data_disks` PATCH.

## Why it failed
Backend "internal error"; the PATCH is accepted but the operation fails. Extra disks only work at create time
(`--data-disk`), which on the protected v4-64 would mean a recreate (forbidden: `tpu-vm attach-disk|update` are on the hard-rule list).

## Cost
Workaround: served from gcsfuse with eager parallel loading instead of recreating the spot node. [reported]

## Revisit only if
Google supports hot-attach for TPU VMs. Size disks at create time; on the shared pod use /dev/shm within the memory
budget and stream from GCS ([ops/buckets-and-cost.md](../ops/buckets-and-cost.md)).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incident 24; [private notes: study-a] §3.5
- `ergo-private/notes/k6-ops.md` §2 (c)
