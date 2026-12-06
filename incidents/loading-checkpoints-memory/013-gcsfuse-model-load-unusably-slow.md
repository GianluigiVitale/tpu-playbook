---
id: INC-load-2026-05-30-gcsfuse-model-load-unusably-slow
title: Model load through a gcsfuse mount takes 17 min per shard, 70 min-2 h per model, or times out engine init
date: 2026-05-30 (first seen) / open as a hazard (avoided by never loading through FUSE)
project: other, mxu-numerics, deepseek-v4, glm-5.x
tags: [symptom:slow, symptom:hang, layer:storage, layer:loader, hw:v4-64, hw:v5e, hw:v6e, stack:gcsfuse, stack:vllm, stack:gcloud]
status: mitigated
---

# Model load through a gcsfuse mount takes 17 min per shard, 70 min-2 h per model, or times out engine init

## Context
Same root cause (reading weights through a Cloud Storage FUSE mount) in four projects:
- study-a, v6e-8 and v5e, vLLM-TPU 0.20.0, 2026-05-30/31.
- mxu-numerics, v6e/v5e with a gcsfuse bucket mirror, June 2026.
- DeepSeek-V4-Flash 32-chip load on v4-64, 2026-06-14 (same-region bucket, ~94 MB/s per stream).
- GLM-5.2 on v4-64, 2026-07-23 (gcsfuse tried as the load path); GLM-5.3 pack via a read-only mount, 2026-09.

## Symptom
```
Loading shards: 3/19 [52:06<4:38:48, 1045 s/it]        # Mixtral, torch backend, hit --serve-timeout
```
- ~4 MB/s model reads on v5e pods, ~10 min per model, "would never finish" [reported].
- DSV4: ~70 min on 7 of 8 hosts, ~2 h on the head node [reported].
- GLM: FUSE-backed full load ~10x slower than the streamer (hundreds of MB/s vs 12 GiB/s) and engine init died on
  timeout [reported]; the GLM-5.3 pack took 2 h 40 min through the mount [reported].
- GLM 2026-07-30: gcsfuse mounts died during engine loads; a flock-deduped self-heal "mount keeper" loop was deployed on
  8 hosts (root cause not recorded).
Misleading: one torch run looked fast only because the page cache was warm from an earlier JAX read.

## Root cause
- vLLM's safetensors iterator uses an mmap path that disables prefetch on FUSE (it auto-prefetches only NFS/Lustre).
  The JAX `flax_nnx` loader (`safe_open().get_tensor()`, parallel) was unaffected: 132 GB in ~90 s on a v6e-8 host [reported].
- DSV4: a 50 GB gcsfuse file cache, a 159 GB model and a 97 GB local disk: eviction + re-download measured ~906 GB on the
  head NIC (5.7x amplification), and gcsfuse was CPU-starved behind the driver [reported].
- FUSE throughput varied by two orders of magnitude between pods (4 MB/s to ~360 MB/s single stream) [reported].

## How it was attacked
- What worked: comparing the JAX and torch loaders on the same files; NIC byte counters on the head node.
- Dead ends: gcsfuse file cache smaller than the model; gcsfuse as the GLM load path (kept only as a repair mirror).

## Fix
- Torch backend if FUSE is unavoidable: `--safetensors-load-strategy eager` (5-8 s/shard) [reported].
- Preferred: `gcloud storage cp` to local disk from a same-region bucket (~70 MB/s; 32 GB in ~1 min on 2026-10-09)
  [reported], or stream: vLLM `load_format="runai_streamer"` (concurrency 32, memory_limit 32 GiB): DSV4 load ~3.5 min,
  12.3 GiB/s aggregate (needed [015](015-runai-streamer-unknown-f8-e8m0-dtype.md)); or 16-way ranged GETs per host
  (1.23 GB/s measured on one v4 host, 2026-12-02).

## Cost
Hours of timed-out serves (study-a); ~3 h of pod time per DSV4 load attempt [reported]; GLM 2 h 40 min per pack.

## Generalizable rule
Never load weights (or pack checkpoints) through gcsfuse. Copy to local disk / tmpfs with `gcloud storage cp`, or stream
with ranged GETs from a same-region bucket. Never put a model larger than the disk behind a FUSE cache.

## Evidence
- [private notes: study-a] §3.5, §6
- [private notes: mxu-numerics] §6; [private notes: mxu-numerics] 2026-06-02 (PM-2), 2026-10-09; [private notes: mxu-numerics] ("Never load models from gcsfuse")
- [private notes: deepseek-v4-port] (drop gcsfuse, stream via runai); [private notes: deepseek-v4-port] 2026-06-14 (night) §3
- `glm-tpu/docs/RESEARCH_LOG.md @ a7293fd9^` 2026-07-23 16:20; `glm-tpu @ 1dd1b944` (mount keepers); [private notes: glm-5.x] (2 h 40 min)
- `ergo-private/notes/u5-pod-inventory.md` §7 (ranged-read benchmark)
- `ergo-private/notes/playbook-src/ops-infra.md` §4, `mxu.md` §9, `deepseek.md` §10; `notes/k6-ops.md` §5 item 13
- Related: [ops 013](../ops-pod-infra/013-gcsfuse-listing-wedges-shell.md), [015](015-runai-streamer-unknown-f8-e8m0-dtype.md),
  [ops-pod-infra/005](../ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md), `proven-paths/per-host-packed-weight-cache.md`
