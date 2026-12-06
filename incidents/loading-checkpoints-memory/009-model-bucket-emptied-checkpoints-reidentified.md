---
id: INC-load-2026-10-08-model-bucket-emptied-checkpoints-reidentified
title: At bring-up the model bucket prefix was empty; which exact checkpoints earlier results used had to be reconstructed
date: 2026-07-06 (prefix deleted) / 2026-10-08 (found and re-cached)
project: mxu-numerics
tags: [symptom:data-loss, layer:storage, layer:loader, hw:v6e, stack:gcloud, stack:vllm]
status: fixed
---

# At bring-up the model bucket prefix was empty; the exact checkpoints had to be reconstructed

## Context
MXU-drift / mxu-numerics serving matrix (Llama-3.1-8B-Instruct BF16/FP8/INT8 compressed-tensors, Qwen, Mistral;
10 checkpoints) on vLLM-TPU. Models were cached in `gs://YOUR_EU_BUCKET/models/`. Bring-up of
the v6e lane (instance `YOUR_V6E_INSTANCE`, zone-EU-a) on the 2026-10-08 stack lock (jax 0.11.0 / libtpu 0.0.44 /
vllm-tpu 0.31.0).

## Symptom
The bucket prefix held no models. A deletion manifest `deleted_storage_models_manifest_20260706.txt` showed it had been
emptied on 2026-07-06, three months earlier, unnoticed.

## Root cause
Bucket cleanup removed the model cache; the repo held no pinned record (id + revision + size/hash) of which checkpoints
had been used. Who or what triggered the deletion is not recorded in the sources (unknown).

## How it was attacked
- What worked: re-identify all 10 checkpoints on Hugging Face by exact safetensors byte size against the deletion
  manifest; pin revisions.
- Dead ends: none recorded.

## Fix
`configs/models/model_sources.json` pins each model id and revision; `scripts/fetch_models.sh` re-caches to the bucket.
Quirk recorded: `nm-testing/Mistral-7B-Instruct-v0.3-FP8-Dynamic` ships no tokenizer files, so the base tokenizer is used.

## Cost
Part of one bring-up session [reported]. No results were lost, but provenance of earlier runs rested on byte sizes only.

## Generalizable rule
Keep a manifest of model ids, revisions and byte sizes or hashes in git, next to the results. Buckets get cleaned up;
the manifest is what lets you prove which weights produced a number.

## Evidence
- [private notes: mxu-numerics] 2026-10-08 (v6e lane) "Models were gone" (entry added at [private notes: mxu-numerics])
- [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/mxu.md` §11
- Related: [008](008-checkpoint-shard-acquisition-failed-traceback-lost.md), [ops-pod-infra/011](../ops-pod-infra/011-cross-region-egress-cost.md),
  `case-studies/mxu-numerics.md`
