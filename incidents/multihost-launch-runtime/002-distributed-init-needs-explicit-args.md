---
id: INC-mh-2026-06-13-distributed-init-needs-explicit-args
title: No-argument jax.distributed.initialize() hangs or fails RegisterTask DEADLINE_EXCEEDED on the v4-64
date: 2026-06-13 / 2026-12-02 (re-confirmed; explicit args work)
project: deepseek-v4, amazon-ergo, mxu-numerics
tags: [symptom:hang, symptom:deadline-exceeded, layer:runtime, layer:launcher, hw:v4-64, hw:v5e, stack:jax, stack:libtpu]
status: fixed
---

# No-argument jax.distributed.initialize() hangs or fails RegisterTask DEADLINE_EXCEEDED on the v4-64

## Context
Ad-hoc multi-host JAX on the v4-64 `YOUR_TPU_NAME` (8 hosts x 4 chips), launched by parallel ssh fan-out.
- 2026-06-13, deepseek-v4-port (DSV4 bring-up), jax 0.10.1 / libtpu 0.0.41.
- 2026-12-02, amazon-ergo collective benchmark (`scratch/collbench.py`), jax 0.11.2 / libtpu 0.0.48.1.
- mxu-numerics v5e: a sibling host down after preemption made default slice init fail with `DEADLINE_EXCEEDED` to the
  coordinator port 8471.

## Symptom
- deepseek-v4-port: a no-args `jax.distributed.initialize()` hung under parallel ssh.
- amazon-ergo: coordinator auto-detect failed with `RegisterTask DEADLINE_EXCEEDED`.
- With a host down, init blocks until a timeout (about 300 s class [estimate]) instead of refusing.

## Root cause
Auto-detection of coordinator / process count / process id from TPU metadata did not work for these launches. Exact
mechanism unknown (not root-caused further). Confirmed only by the A/B: the explicit form works.

## How it was attacked
- What worked: `jax.distributed.initialize(coordinator_address="<w0-ip>:8476", num_processes=8, process_id=<worker>)`
  ([private notes: deepseek-v4-port]; amazon-ergo m1). glm-tpu always passed `--coordinator-address <host0-internal-ip>:8476`
  and an explicit `process_id` from the hostname suffix `-w-(\d+)$`, then asserted
  `device_count()==32, len(local_devices())==4, process_count()==8`.
- Dead ends: none recorded.

## Fix
Explicit coordinator address (IP literal, port 8476), `num_processes` and `process_id` in every launcher; startup
assertion on device and process counts. Preflight proposed in the dossiers (not yet a recorded fix): TCP-check every
host and the coordinator port before init, so a down host is a clear refusal, not a long hang.

## Cost
unknown

## Generalizable rule
Never rely on distributed-init auto-detection on a pod: pass coordinator, process count and process id explicitly,
assert the resulting device/process counts, and TCP-check all hosts plus the coordinator port first.

## Evidence
- [private notes: deepseek-v4-port] 2026-06-13 "(3)" (via `ergo-private/notes/playbook-src/deepseek.md` #7)
- `ergo-private/notes/m1-collectives-measured.md` (measured 2026-12-02)
- `ergo-private/notes/u1-glm-tpu-methodology.md` §3 items 7-8 (glm-tpu `distributed/parallel_state.py`)
- `ergo-private/notes/k5-mxu.md` item 20 (mxu-numerics exp/v5e-max FINAL_REPORT); `notes/METHODOLOGY.md` §2.3
- Related: [001](001-single-host-on-slice-init-hang.md), [003](003-worker-number-is-not-process-index.md),
  [../../checklists/pre-launch.md](../../checklists/pre-launch.md)
