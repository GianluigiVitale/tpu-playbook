---
id: INC-load-2026-12-03-executor-reset-allocates-new-kv-before-freeing-old
title: Full-model gate OOM (128 MB requested, 30.8 MB free) because the executor `reset` op allocated a new KV state while the old one was alive
date: 2026-12-02 / 2026-12-03
project: amazon-ergo
tags: [symptom:oom-hbm, symptom:crash, layer:runtime, layer:serving, hw:v4-64, stack:jax]
status: fixed
---

# Executor `reset` allocated a new KV state while the old one was still alive

## Context
ergo-tpu-v4-64 (Amazon Ergo 1.1T MoE, MXFP4) on v4-64, 8 hosts, jax 0.11.2, libtpu 0.0.48.1, L3 full-model attempt 1
(run r20261202-232505), 64 layers, real chat prompts. Weights 25.06 GB/chip, KV state 4.5 GB/chip, limit 33.0 GB.

## Symptom
Load and compile succeeded, then OOM in the `score_1024` gate program [measured]:
```
128 MB requested, 30.8 MB free
```
Compile-time program memory had been admitted (decode_b1 total 25.27 GB, prefill_1024 25.59 GB), so the OOM looked like
a program-size or leak problem. A 4-layer diagnostic showed HBM in use after load equal to the live weight arrays
(1.43 GB): no load leak.

## Root cause
The `Executor` op `reset` did `self.state = init_state()`. Python evaluates the right side first, so the old and the new
KV state (4.5 GB each) were alive together. The worker also kept its own reference to the old state, so freeing it in the
executor alone would not have helped. Confirmed by the per-chip numbers and by the fix.

## How it was attacked
- What worked: a per-phase HBM snapshot (`memory_stats` + live arrays) in phase logs and `worker_error`, plus an
  `init_state` phase (commit 10edbca); 4-layer diag run to rule out a load leak.
- Dead ends: load leak (rejected by the diag run); program size (rejected by compile-time admission numbers).

## Fix
Delete the old state's buffers first, then allocate; the worker drops its own state reference (7b981bb, 2026-12-03).
Attempt 3 (r20261203-001123): init_state HBM 25.07 GB/chip against limit 33.0, `score_1024` admitted (temp 354 MB).

## Cost
One failed 8-host full-model run: load 651 s + cold compile 380 s before the OOM [measured].

## Generalizable rule
Any "re-init a multi-GB device state" op must free (`.delete()`, drop every reference incl. the worker's) before it
allocates. `x = init()` holds both. Log HBM per phase so the second copy shows up as a number, not an OOM.

## Evidence
- `ergo-private @ 7b981bb` ("Fix L3 OOM: free the old KV state before reset allocates a new one"), `@ 10edbca`
- `ergo-private/notes/r1-tpu-results.md` rows "L3 attempt 1", "L3 attempt 3"
- Related: [020](020-xla-copies-undonated-or-shared-state-compile-oom.md), [../../case-studies/amazon-ergo.md](../../case-studies/amazon-ergo.md)
