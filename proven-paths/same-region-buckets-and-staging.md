---
id: PP-same-region-buckets-and-staging
title: Same-region model buckets with a refusing helper, resumable HF -> GCS staging with sha verification, metadata-only checkpoint census
projects: [mxu-numerics, qwen-flash-v6e, deepseek-v4]
tags: [layer:storage, layer:loader, hw:v4-64, hw:v5e, hw:v6e, stack:gcloud]
last-verified: 2026-10 (mxu-numerics lanes); 2026-08-28 (qwen-flash-v6e staging)
---

# Same-region buckets and resumable staging

## When to use
Any time weights move between Hugging Face, GCS and TPU VMs. Cross-continent copies cost tens of dollars/day in egress; gcsfuse
reads are ~4 MB/s.

## Recipe
- Map region -> same-region bucket in a helper that refuses otherwise ([private notes: mxu-numerics], test
  `tests/test_models_bucket.py`); before any read, check `gcloud storage buckets describe --format='value(location)'`
  equals the pod region.
- For the shared v4-64 pod use only the owner-designated bucket and exact object paths
  ([ops/buckets-and-cost.md](../ops/buckets-and-cost.md)).
- Stage HF -> GCS resumably with LFS SHA-256 verification, never through the VM boot disk ([private notes: qwen-flash-v6e]).
  HF ingress and same-region VM -> bucket are free.
- Census a checkpoint from safetensors headers only (tensor names, dtypes, scale coverage, exclusion closure), no payload
  ([private notes: qwen-flash-v6e]).
- Copy to local disk with `gcloud storage cp` (not gcsfuse); env restore by streamed tarball including
  `~/.local/share/uv/python` (else venv symlinks dangle).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Same-region `gcloud storage cp` | runbook planning figure: 65 GB in ~16 min at ~70 MB/s; separately reported 32 GB of models in ~1 min (these two disagree by ~8x; the 70 MB/s figure is a planning estimate) | reported | 2026-10 | [private notes: mxu-numerics] §0.8 (line ~152); `ergo-private/notes/playbook-src/mxu.md` P4 (32 GB ~1 min) |
| HF -> GCS staging | 185.5 GB in ~11 min; rerun skips all 144 objects | reported | 2026-08-28 | the Qwen v6e port's staging script; `HANDOFF.md` line ~74 and `results/curated/model-stage-resume-check.json` |
| Checkpoint census | 152,089 tensors, no payload fetched | reported | 2026-08-28 | [private notes: qwen-flash-v6e] |
| Storage cost | ~$6/month for 295 GB | reported | 2026-06 | [private notes: deepseek-v4-port] L674 |
| Egress incident avoided | ~500 GiB/day, tens of dollars/day when US spot pods copied from an EU bucket | reported | 2026-10 | [private notes: mxu-numerics] L183-188 |

## Pitfalls
- A model bucket was emptied once and checkpoints had to be re-identified: keep sha manifests.
- `rsync --delete` from a half-restored source nearly wiped 28,713 result JSONs; never `rsync -d` on the shared pod.

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` "Proven paths"; incidents 3, 9
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 11; `ergo-private/notes/k5-mxu.md` §2 item 11, §3 item 11
