---
id: INC-ops-2026-10-10-cross-region-egress-cost
title: Spot VMs in the US copied models from an EU bucket on every landing (tens of dollars/day egress)
date: 2026-10-10 / 2026-10-13
project: mxu-numerics
tags: [symptom:cost-spike, layer:storage, hw:v6e, hw:v5e, stack:gcloud]
status: fixed
---

# Spot VMs in the US copied models from an EU bucket on every landing (tens of dollars/day egress)

## Context
mxu-numerics, 2026-10-10..12. Spot v6e/v5e landings in region-US-east and region-US-central fetched Llama BF16/FP8/INT8
(32 GiB per landing) from the region-EU bucket. Churny US zones landed and died often (see
[015](015-spot-zone-churn-and-capacity-absent.md)).

## Symptom
a Cloud Storage cost spike; Monitoring metric `storage.googleapis.com/network/sent_bytes_count` ~500 GiB/day
[reported].

## Root cause
Every new spot instance re-downloaded the models across continents; frequent preemption multiplied the transfers.

## How it was attacked
- What worked: billing plus the bytes-sent metric, traced to the model fetch scripts.
- Dead ends: none recorded.

## Fix
[private notes: mxu-numerics] maps VM region -> same-region bucket (region-EU ->
`gs://YOUR_EU_BUCKET/models`, region-US-east -> `gs://YOUR_US_EAST_BUCKET/models`) and refuses any other region;
`fetch_models.sh` uses it; test `tests/test_models_bucket.py`. The spot-automation GLM watcher enforces "bucket content
never crosses continents" in three places (config, watcher start via `buckets describe --format=value(location)`,
on-pod check against the metadata-server zone before every upload).
Same hazard on the v4 pod: `YOUR_BUCKET` (same region as the TPU) is co-located; `YOUR_EU_BUCKET` is REGION-EU, so
anything the v4 reads from it crosses the Atlantic.

## Cost
~1.5 TiB of egress over 3 days [estimate: 3 days x ~500 GiB/day]. Context: storage is the recurring cost of a project's
bucket, egress the surprise one.

## Generalizable rule
One bucket per region where VMs run, and the fetch code must refuse cross-region reads, not just default to the
right bucket. Check the bucket location before streaming large data and watch the egress metric when adding a region.

## Evidence
- [private notes: mxu-numerics] 2026-10-13 "Infrastructure incident"
- [private notes: spot-automation] §5 (Aug 28), §12
- [private notes: co-tenant project]; [private notes: shared-pod infra]
- `ergo-private/notes/playbook-src/mxu.md` incident 10; `notes/playbook-src/ops-infra.md` incident 3
- Related: `ops/buckets-and-cost.md`, [013](013-gcsfuse-listing-wedges-shell.md)
