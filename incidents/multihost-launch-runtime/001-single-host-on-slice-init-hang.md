---
id: INC-mh-2026-05-31-single-host-on-slice-init-hang
title: One host of a multi-host slice hangs at TPU init (DEADLINE_EXCEEDED, "Worker failed to join a slice")
date: 2026-05-31 / mitigated (env pin); recurs whenever the pin is missing
project: amazon-ergo, deepseek-v4, qwen3.8-27b, mxu-numerics, glm-5.x, other (study-a, co-tenant project)
tags: [symptom:hang, symptom:deadline-exceeded, layer:runtime, layer:launcher, hw:v4-64, hw:v5e, stack:jax, stack:libtpu, stack:vllm, stack:tpu-inference]
status: mitigated
---

# One host of a multi-host slice hangs at TPU init (DEADLINE_EXCEEDED, "Worker failed to join a slice")

## Context
Work started on ONE host of a multi-host slice, without launching anything on the other hosts. Seen in six projects:

| Date | Project | Slice | What ran |
|---|---|---|---|
| 2026-05-31 | study-a | v5litepod-16 (4 hosts x 4 chips) | bare `jax.devices()`, `vllm serve` (vllm-tpu 0.20.0, jax 0.9.2) |
| 2026-06 | mxu-numerics | v5e-16 | AdvBench oracle, run as 4 independent single-host instances |
| 2026-06-13 | deepseek-v4-port (DSV4) | v4-64 (2x4x4, 8 hosts) | `jax.devices()` (jax 0.10.1, libtpu 0.0.41) |
| 2026-10-03 | Qwen3.8-27B | v4-64, one v4-8 host | stock vllm-tpu 0.30.0 |
| 2026-10 (log entry) | glm harness study | v5litepod-16 | GLM engine starts per worker |
| 2026-10-10 | mxu-numerics | v5litepod-16 and v4-64 workers | MXU probes |
| 2026-12-02 | ergo-tpu-v4-64 (amazon-ergo) | v4-64, one host (w0), jax 0.11.2, libtpu 0.0.48.1 | `run_single_host.sh` AOT compile of 73 pallas_calls |
| v5e_max run | mxu-numerics | v5e-16, sibling host down after preemption | default slice init |

## Symptom
```
TPU backend initialization is taking more than 60s. Did you run your code on all TPU hosts?
DEADLINE_EXCEEDED            # JAX init trying to reach a sibling host / <sibling>:8471
Worker failed to join a slice within 15m
MemoryStats is only supported for addressable PjRt devices
```
Or a plain hang with no message (deepseek-v4-port, 2026-06-13). In the harness study each worker's JAX saw all 16 chips of the
slice; engine starts failed with the `MemoryStats` error or hung, and the first records scored them as `engine_error`
(a model/engine failure), which was wrong.

## Root cause
libtpu auto-discovers the multi-host topology from the TPU metadata and blocks on the slice rendezvous until every host
runs the program. A sibling host that is down (after a spot preemption) produces the same `DEADLINE_EXCEEDED`.
Confirmed by A/B: with the single-host env pin the same command gets its 4 local chips in 0.6 s [reported, deepseek-v4-port].

## How it was attacked
- What worked: an env pin exported before any `jax`/`vllm` import. Two variants are confirmed:
  - v4 (deepseek-v4-port, Qwen3.8-27B): `TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3`.
  - v5e and v4 (mxu-numerics, glm harness): `TPU_SKIP_MDS_QUERY=1 TPU_HOST_BOUNDS=1,1,1
    TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0`; on v4 also `TPU_ACCELERATOR_TYPE=v4-8`.
    study-a's single-host env script uses the same set without `TPU_SKIP_MDS_QUERY` (verified 2026-05-31 on
    v5litepod-16 w0: 4 local chips).
  - Per chip on v4: `TPU_ACCELERATOR_TYPE=v4-8`, host/chips/process bounds `1,1,1`,
    `TPU_VISIBLE_CHIPS=TPU_VISIBLE_DEVICES=<c>`, distinct `TPU_PROCESS_PORT` / `TPU_MESH_CONTROLLER_PORT` per chip,
    `TPU_WORKER_HOSTNAMES=localhost`, `TPU_SKIP_MDS_QUERY=1`; four such processes per host can run concurrently
    [reported].
  - The pin kept working while a sibling host was down; the default init did not [reported, mxu-numerics v5e_max].
- Follow-ups that bit later:
  - `run_oracle_advbench_v2.sh` unset the override and refused on such hosts; fixed with opt-in `KEEP_TPU_OVERRIDE=1`.
  - On v4 the pin yields per-TensorCore devices with megacore off, which changed some long-K MXU outputs at M=1/M=8.
    Record the topology per run.
  - Inverse hazard: a full-slice launch must unset `TPU_PROCESS_BOUNDS`, `TPU_PROCESS_ADDRESSES` and `MEGASCALE_*`
    left over from single-host work (LESSONS.md item 12; (unverified): the cited Qwen3.8-27B ANALYSIS hazard 9 only
    says missing `TPU_*_BOUNDS` mean a 15-minute hang).
- Dead ends: none recorded beyond waiting for the 15 min timeout.

## Fix
Env-pin scripts plus a startup assertion: [private notes: study-a] (switched on by
`SINGLE_HOST_TPU` in [private notes: study-a]);
[private notes: Qwen3.8-27B] (added in [private commit]; first light [private commit]);
[private notes: glm-5.x] plus the device/process-count check
(`device_count == local_device_count == chips`, `process_count == 1`) in `h7_pod/launch_h7_gt.sh` (README L88);
[private notes: co-tenant project]. mxu-numerics 4694d53 (`KEEP_TPU_OVERRIDE=1`).

## Cost
15 min per occurrence on Qwen3.8-27B [reported]; 4 harness-study sessions quarantined [reported]; other occurrences
unknown.

## Generalizable rule
On a multi-host slice either launch on every host or export the single-host pin before importing jax; assert
`device_count == local_device_count == expected chips` and `process_count == 1`, and record the pin with the results
(on v4 it changes the device model).

## Evidence
- [private notes: study-a] §2a (exact error text)
- [private notes: deepseek-v4-port] 2026-06-13 "(3)"
- [private notes: Qwen3.8-27B] L58, `docs/ANALYSIS.md` §4.2 hazard 9
- [private notes: mxu-numerics] §6; [private notes: mxu-numerics] §0
- [private notes: glm-5.x decision log] (via `ergo-private/notes/k2-glm-research.md` §3)
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- `ergo-private/notes/playbook-src/ops-infra.md` #6, #40; `playbook-src/mxu.md` #8; `playbook-src/deepseek.md` #7; `playbook-src/qwen.md` B1
- Re-confirmed 2026-12-02 on v4-64 for ergo-tpu-v4-64: without the pin a lone host hangs in TPU init; `scripts/tpu/run_single_host.sh` (`TPU_SKIP_MDS_QUERY=1`, `TPU_ACCELERATOR_TYPE=v4-8`, host bounds `1,1,1`, chips-per-host bounds `2,2,1`, `TPU_WORKER_HOSTNAMES=localhost`) then compiled 73/73 production kernels in < 40 s [measured]: `ergo-private/notes/r1-tpu-results.md` row "single-host env"; `ergo-private @ 4ceda7d`. Note: L1 cache-write gate then needs `--mesh 1,4` (default mesh 8,4 needs 32 devices).
- Related: [002](002-distributed-init-needs-explicit-args.md), [016](016-subslice-process-bounds-ici-fault.md),
  [../../proven-paths/replica-per-host-fleet-with-router.md](../../proven-paths/replica-per-host-fleet-with-router.md),
  [../../hardware/v4-64-pod.md](../../hardware/v4-64-pod.md)
