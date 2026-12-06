---
id: DE-gcsfuse-model-loading
title: Loading model weights (or listing big prefixes) through a gcsfuse mount
date: 2026-05-30 .. 2026-07-23
projects: [study-a, mxu-numerics, deepseek-v4, glm-5.x]
tags: [layer:loader, layer:storage, hw:v4-64, hw:v5e, hw:v6e, stack:gcsfuse]
verdict: dead (as the serving load path); parked only for parallel eager JAX reads on v6e
---

# Loading weights through gcsfuse

## The idea
Mount the bucket and let the serving stack open safetensors files as if local: no staging, no disk.

## What was tried
- vLLM safetensors mmap through gcsfuse (study-a, v6e).
- Model reads on v5e pods (mxu-numerics).
- DSV4: gcsfuse with a 50 GB file cache for a 159 GB model.
- GLM: gcsfuse as the serving load path; packing the checkpoint through the mount.

## Why it failed
| attempt | result | label |
|---|---|---|
| vLLM mmap on FUSE (prefetch disabled) | 1,045 s per shard (17 min) | reported |
| v5e model reads | ~4 MB/s (~10 min/model) vs `gcloud storage cp` ~70 MB/s | reported |
| DSV4 with cache < model | 70 min to 2 h; 5.7x read amplification (~906 GB through the NIC) | reported |
| GLM serving init | ~10x too slow; kept only as a repair source | reported |
| GLM pack via mount | 2 h 40 m | reported |

FUSE throughput varied by two orders of magnitude between pods. Also: `du`/`find`/`ls -R`/globs on a mount saturate
writeback and wedge the shell; mounts vanish on maintenance reboots and syncs then run against an empty dir.

## Cost
Hours per load attempt across several projects; one wedged shell per listing. [reported]

## Revisit only if
You need a quick one-off read on v6e and use a parallel eager loader: JAX `safe_open().get_tensor()` read 132 GB in
~90 s through gcsfuse on a v6e-8 (~1.5 GB/s). For anything repeated use ranged GETs / streamer
([proven](../proven-paths/native-checkpoint-streamed-on-device-dequant.md)). On the shared v4-64, the bucket rules forbid
gcsfuse for weights and listings ([ops/buckets-and-cost.md](../ops/buckets-and-cost.md)).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incidents 4, 5, 8; `ergo-private/notes/playbook-src/mxu.md` incident 9
- `ergo-private/notes/playbook-src/deepseek.md` incident 10; [private notes: glm-5.x]
- [private notes: study-a] §3.5, §6
