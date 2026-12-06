---
id: INC-ops-2026-07-06-model-bucket-deleted
title: The model bucket prefix was deleted; checkpoints had to be re-identified months later
date: 2026-07-06 (deleted) / 2026-10-08 (found and re-pinned)
project: mxu-numerics
tags: [symptom:data-loss, layer:storage, hw:v6e, stack:gcloud]
status: fixed
---

# The model bucket prefix was deleted; checkpoints had to be re-identified months later

## Context
`gs://YOUR_EU_BUCKET/models/` held the 10 model checkpoints of the mxu-numerics study. It was deleted on
2026-07-06 (a deletion manifest `deleted_storage_models_manifest_20260706.txt` exists). Nobody noticed until the v6e
lane bring-up on 2026-10-08. Who deleted it and why: unknown (bucket cleanup is a recurring cost measure).

## Symptom
Models missing at bring-up; which exact revisions had been used was not recorded in git.

## Root cause
Model provenance lived only in the bucket; no manifest of model ids, revisions and sizes/hashes in git.

## How it was attacked
- What worked: re-identified all 10 checkpoints on Hugging Face by exact safetensors byte size against the deletion
  manifest.
- Dead ends: none recorded.

## Fix
Revisions pinned in `configs/models/model_sources.json`, re-cached by `scripts/fetch_models.sh`. Quirk found:
`nm-testing/Mistral-7B-Instruct-v0.3-FP8-Dynamic` ships no tokenizer files, so the base tokenizer is used.

## Cost
Part of the 2026-10-08 bring-up [reported]; exact hours unknown.

## Generalizable rule
Buckets get cleaned up: keep a manifest of every model/checkpoint (id, revision, byte sizes or hashes) in git, so a
deleted cache can be rebuilt exactly.

## Evidence
- [private notes: mxu-numerics] 2026-10-08 (v6e lane)
- `ergo-private/notes/playbook-src/mxu.md` incident 11
- Related: [011](011-cross-region-egress-cost.md), `ops/buckets-and-cost.md`
