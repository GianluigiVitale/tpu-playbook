---
id: PP-single-host-processes-on-multihost-slice
title: Run one host (or one chip) of a multi-host slice as an independent TPU instance with explicit bounds env vars
projects: [qwen3.8-27b, mxu-numerics, study-a, glm-5.x]
tags: [layer:launcher, layer:runtime, hw:v4-64, hw:v5e, stack:libtpu, stack:jax, stack:torch-xla]
last-verified: 2026-10-21 on v5litepod-16; 2026-10-03 on v4-8 hosts of the v4-64
---

# Single-host (or single-chip) processes on a multi-host slice

## When to use
Replica-per-host serving, kernel tile sweeps in parallel, independent experiments per chip, or running when a sibling host
is down. By default libtpu waits for all hosts ("Worker failed to join a slice within 15m") or each worker's JAX sees all
chips and fails (`MemoryStats is only supported for addressable PjRt devices`).

## Recipe
- One host, 4 chips (v4): `TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3`
  (Qwen `tests/microtests/env_v4_single_host.sh`). Variant used on v5e:
  `TPU_SKIP_MDS_QUERY=1 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0`
  ([private notes: glm-5.x] in the GLM study artifact).
- One chip per process (v4): `TPU_ACCELERATOR_TYPE=v4-8 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1
  TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=TPU_VISIBLE_DEVICES=<c>
  TPU_PROCESS_PORT=8476+c TPU_MESH_CONTROLLER_PORT=8486+c TPU_WORKER_HOSTNAMES=localhost TPU_SKIP_MDS_QUERY=1`
  (UNVERIFIED: not run by the projects in this playbook).
- Assert before measuring: `jax.device_count() == jax.local_device_count() == chips` and `process_count() == 1`.
- Alternative inside one driver: 4 independent jobs on 4 chips via `jax.device_put(..., devices[i])`.

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| 4 jobs in one driver vs 1-chip sequential (v6e) | 4.32x faster | reported | 2026-10 | `ergo-private/notes/k5-mxu.md` §2 item 9 |
| v5litepod-16 as 4 independent 4-chip instances | worked; kept working with a sibling host down (default init failed DEADLINE_EXCEEDED to `<sibling>:8471`) | reported | 2026-10-21 | [private notes: mxu-numerics] §0 |
| Cost of forgetting the bounds | 15 min hang per occurrence | reported | 2026-10-03 | [private notes: Qwen3.8-27B] |

## Pitfalls
- `TPU_PROCESS_BOUNDS=1,2,3` on a pod sub-slice probed ICI links to hosts outside the allowed set
  ([dead end](../dead-ends/tpu-process-bounds-subslice.md)).
- v4 single-host mode exposes per-TensorCore devices (megacore off) in some setups; record the megacore setting.
- Shared pod: check `/dev/accel*` holders first; `rc=-6 open(/dev/accel*)` means the chip is held by someone else.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incident B1; `ergo-private/notes/k2-glm-research.md` §3 (log entry)
- `ergo-private/notes/k6-ops.md` §2 (b); [private notes: shared-pod infra]
