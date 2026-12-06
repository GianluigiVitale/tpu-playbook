---
id: INC-ops-2026-05-31-gcsfuse-listing-wedges-shell
title: du / find / ls -R over a gcsfuse mount hangs the shell
date: 2026-05-31 / 2026-05-31 (rule adopted)
project: other
tags: [symptom:hang, layer:storage, hw:v5e, stack:gcsfuse, layer:infra, stack:gcloud]
status: wont-fix
---

# du / find / ls -R over a gcsfuse mount hangs the shell

## Context
study-a v5e-16 run, 2026-05-31; the bucket was mounted with gcsfuse at `~/bucket`. Same rule later adopted on
the v4 pod (gcsfuse ro mount `~/gcs-models` on w6/w7 on 2026-12-02).

## Symptom
`du`, `find`, `ls -R` or shell globs over `~/bucket` hang the shell.

## Root cause
Walking the FUSE tree issues a list/stat per object and saturates host writeback [reported]. Every list is also a
billed operation (0.005 USD per 1,000 lists/writes) [reported].

## How it was attacked
- What worked: replacing listings with per-path `test -f`/`stat`, reading local copies, writing via the GCS API.
- Dead ends: none recorded.

## Fix
Rule: never walk a gcsfuse mount. Address objects by exact path; write with `gcloud storage`/`gsutil` (direct API),
not through the mount; write status snapshots to local `/tmp`, not the mount (a monitor script). On the shared
pod the bucket guard also forbids recursive `ls`/`du` on buckets (co-tenant project's host `gsutil` is a guard wrapper
that refuses `rsync -n` and `du`; verify with a manifest + `gsutil stat`). Bucket size/cost comes from Cloud
Monitoring ([private notes: co-tenant project]), not listings.

## Cost
Wedged shells during the run [reported]; amount unknown.

## Generalizable rule
Never list or walk a bucket through a FUSE mount, and never list big prefixes at all: use exact object paths, the
storage API, and Monitoring metrics for sizes.

## Evidence
- [private notes: study-a] §8
- [private notes: shared-pod infra], §1d, §1e; `notes/k6-ops.md` §2(c), §5 item 13
- `ergo-private/notes/playbook-src/ops-infra.md` incident 5
- Related: `ops/buckets-and-cost.md`; gcsfuse load throughput belongs to `incidents/loading-checkpoints-memory/`

## Second report of the same event (formerly load-014)

This event was filed twice in the working notes, once as load-014 (du / find / ls -R / globs over the gcsfuse bucket mount hang the shell). The second report is kept below, unedited apart from heading levels and links.

### Context
study-a v5e-16 run (v5litepod-16, 4 hosts), 2026-05-31. The bucket was mounted with gcsfuse at `~/bucket`, holding
the small-model weights (`~/bucket/models/`); the run produced 40,626 result JSONs. The same pattern was later carried into every project on the shared v4-64 pod.

### Symptom
Recursive listings or globs over `~/bucket` (`du`, `find`, `ls -R`, shell globs) never return; the shell is wedged.

### Root cause
Walking the FUSE tree saturates host writeback and wedges the shell [reported, [private notes: study-a] §8]. Not confirmed with a
kernel-level trace (unknown beyond that note).

### How it was attacked
- What worked: address files by exact path (`test -f`, `stat`), read local copies, write to GCS through the API.
- Dead ends: none recorded.

### Fix
Per-path `test -f` / `stat` checks; reads from local files; writes with `gsutil` / `gcloud storage` (direct API), not through
the mount; for listing lag in readiness checks, a `ckpt_present()` retry ([private notes: study-a]).
On the shared v4 pod this became a hard rule: no recursive `ls`/`du` and no listing of big prefixes, through FUSE or the API.

### Cost
unknown (lost shells during the v5e run).

### Generalizable rule
Never walk a gcsfuse mount. Address objects by exact path, or use the GCS API with exact object names.

### Evidence
- [private notes: study-a] §8 "Operational notes"
- `ergo-private/notes/playbook-src/ops-infra.md` §5; `ergo-private/notes/k6-ops.md` §(c) and §5 item 13
- Related: [013](../loading-checkpoints-memory/013-gcsfuse-model-load-unusably-slow.md), `ops/shared-pod.md`, `ops/buckets-and-cost.md`
