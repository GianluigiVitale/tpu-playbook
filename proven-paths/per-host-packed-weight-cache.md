---
id: PP-per-host-packed-weight-cache
title: Per-host packed weight cache in /dev/shm built from ranged GCS reads, sealed by checksums, each host reading only its own slots
projects: [deepseek-v4.1, glm-5.x]
tags: [layer:loader, layer:storage, hw:v4-64, stack:jax]
last-verified: 2026-10-26 on 6 v4-8 hosts (DeepSeek-V4.1); 2026-09 on v4-64 (GLM WS32 pack)
---

# Per-host packed weight cache

## When to use
Repeated launches of a big model on a multi-host pod (debugging, perf ladders). Packing once per host turns every
later launch into a local mmap+copy, and separates "checkpoint problems" from "TPU problems". Remember /dev/shm is
wiped by maintenance reboots: the cache must be rebuildable from GCS by sha.

## Recipe
- V4.1: GCS JSON API ranged reads, 32 streams, coalesced spans; repack on 16 threads, prefetching the next layer while
  repacking the current one; write per-host files to /dev/shm; sha256 every file.
- Verify by inverse-unpacking a sample of (layer, chip, matrix) sets and comparing against an independent fetch
  (`gcloud storage cat -r`), not against the same code path.
- GLM: re-pack into 32 per-slot files (one per chip), seal after tensor checksums; each rank hashes only its own 4
  owner files. Packing runs without JAX/TPU.
- Budget tmpfs against the `user.slice` memory cap; earlyoom prefers killing python.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| V4.1 per-host build | 58 GB/host in 198-237 s (repack 162-168 s overlapped; write 18 s); 1087-3087 range requests/host | reported | v4-8 hosts, 2026-10-25/26 | [private notes: deepseek-v4-port] |
| Materialize from /dev/shm | 3.2-4.2 s per 17.09 GiB chip set (4.1-5.2 GiB/s, 1 thread); all weights 47-48 s/host | reported | same | `p2-loader.md`, `p2-bringup.md` |
| Cache verification | sha256 201/201 files/host; 0 mismatches over 188.7M codes per sampled set (36 sets) | reported | same | `p2-loader.md` |
| GLM WS32 layer pack | sealed in 70 s without JAX/TPU | reported | CPU, 2026-09 | `docs/greenfield/GATE_D_LESSONS.md` "Keep checkpoint and TPU discriminators separate" ([private notes: glm-5.x], research archive of 2026-09-22) |
| GLM pack through gcsfuse mount (counter-example) | 2 h 40 m | reported | v4-64 | `ergo-private/notes/LESSONS.md` §4 item 13 |

## Pitfalls
- 778 GB of `/dev/shm/dsv41` shards were later found on shared hosts and had to be moved off by the pod owner: clean up
  your own tmpfs, it starves co-tenants.
- Never put a whole checkpoint in one host's RAM ([dead end](../dead-ends/whole-checkpoint-in-one-host-ram.md)).

## Evidence
- `ergo-private/notes/k3-deepseek.md` §2 rows 3-5; `ergo-private/notes/playbook-src/glm.md` "Proven paths" (re-pack row)
- [private notes: shared-pod infra] (host backup of `/dev/shm/dsv41`)
