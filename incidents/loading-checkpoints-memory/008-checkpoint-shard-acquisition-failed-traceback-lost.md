---
id: INC-load-2026-09-21-checkpoint-shard-acquisition-failed-traceback-lost
title: Checkpoint download to the bucket stopped on one shard with a bare AssertionError (traceback discarded), then on a truncated HTTP body
date: 2026-09-21 / 2026-09-21 (all 141 shards verified at 19:39:56 UTC)
project: glm-5.x
tags: [symptom:crash, symptom:data-loss, layer:loader, layer:storage, layer:network, hw:v4-64, stack:gcloud]
status: fixed
---

# Checkpoint download stopped on one shard with a bare AssertionError, then on a truncated HTTP body

## Context
Migration from GLM-5.2 to GLM-5.3-FP8 (141 FP8 shards, 755,632,050,320 bytes). Acquisition = Hugging Face -> GCS with
verification against the pinned upstream LFS SHA-256s, run on the 8 v4-64 hosts, under a then-current no-retry rule.

## Symptom
1. 2026-09-21 14:16:26 UTC: the dispatched acquisition exited unsuccessfully; shard `model-00015-of-00141.safetensors`
   raised `AssertionError`. The handler kept the file and the exception type but discarded the assertion text and
   the traceback, so the failing check is unknown. Hash mismatch vs network failure was never established.
   17 of 141 shards (91,184,236,216 bytes) were verified and kept.
2. The first continuation stopped on a truncated HTTP body for shard 31.

## Root cause
(1) unknown (evidence discarded by the failure handler). (2) a truncated HTTP response body; the transfer had no
byte-range resume at that point.

## How it was attacked
- What worked: preserve every verified generation; resumable authenticated byte-range recovery kept 38 verified shards
  and fetched the remaining 103; new transfer checks record failure phase, byte counts, hashes and traceback location
  (8 offline transfer and failure-reporting cases passed).
- Dead ends: none recorded; the first attempt simply stopped under the no-retry rule.

## Fix
Byte-range resumable acquisition with per-shard size + upstream SHA-256 checks; completion marker
(`SOURCE_COMPLETE.json`) published only after all shards pass. All 141 shards verified 2026-09-21 19:39:56 UTC; packing
then completed on all 8 hosts at `90777a44` (32 slot files, 786,181,673,984 bytes).

## Cost
About 5.5 h from failure to complete verified source [reported, from the two UTC timestamps]. No data lost.

## Generalizable rule
Verify every shard against pinned LFS metadata (size + SHA-256) before packing, make downloads byte-range resumable,
publish the completion marker last, and make failure handlers keep exception text, traceback, phase and byte counts.

## Evidence
- [private notes: glm-5.x] §"Complete source and current preparation", §"Acquisition recovery",
  §"Preserved initial acquisition failure"
- `glm-tpu @ 5de49dbc` ("Record failed GLM-5.3 acquisition and verified cleanup", 2026-09-21)
- [private notes: glm-5.x] (preserved acquisition-failure receipt, 2026-09-21)
- `ergo-private/notes/playbook-src/glm.md` §37; `ergo-private/notes/k1-glm-main.md` §E item 6
- Related: [009](009-model-bucket-emptied-checkpoints-reidentified.md), `case-studies/glm-5.x.md`
