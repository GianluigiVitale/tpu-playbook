---
id: INC-ops-2026-10-15-host-global-state-misattributed
title: Host-global state (kernel OOM counter, libtpu lockfile) shared between jobs caused false kills and failed TPU starts
date: 2026-10-15 / 2026-10-15 (test serialized; launchers check the lockfile)
project: glm-5.x
tags: [symptom:silent-failure, symptom:chip-held, layer:infra, layer:evaluation, hw:v5e, hw:v6e, stack:libtpu, stack:jax]
status: fixed
---

# Host-global state (kernel OOM counter, libtpu lockfile) shared between jobs caused false kills and failed TPU starts

## Context
GLM harness study ("Lowerprint") on shared TPU study hosts (v5e/v6e slices), Oct 2026, with a job runner CLI and
other units' sessions on the same hosts.

## Symptom
- 2026-10-15: a HARNESS-8 OOM test re-queued another runner's jobs as "host kills".
- A CPU-only AOT compile (topology description loads libtpu, takes `/tmp/libtpu_lockfile`, opens no device node)
  made the next TPU job fail at backend init, although the device-node idle check passed.
- Related (Qwen3.8-27B, v4-64): two probes on one host collided on `/tmp/libtpu_lockfile`.

## Root cause
The kernel OOM-kill counter is host-wide, so one job's test read another job's kills; libtpu's lockfile is per host
and is taken by any libtpu load, including CPU-only AOT/topology tools.

## How it was attacked
- What worked: tracing which process incremented the counter / held the lockfile.
- Dead ends: trusting `/dev/accel*` holders alone as the idle check.

## Fix
- The OOM test skips while a runner CLI is live on the host ([private notes: glm-5.x],
  log entry).
- Launchers also check the libtpu lockfile holder, not only device nodes ([private notes: glm-5.x], log entry attempt 1); MaxText's AOT on a TPU host needed
  `ALLOW_MULTIPLE_LIBTPU_LOAD=1`. Never run AOT/inspection tools on a host where a TPU run should start.
- Note: a stale 0-byte `/tmp/libtpu_lockfile` with no holder (seen on w0-w5 on 2026-12-02) normally does not block,
  since libtpu takes an flock (UNVERIFIED for every libtpu version).

## Cost
Falsely re-queued jobs; failed TPU starts [reported]; hours unknown.

## Generalizable rule
Host-global counters and locks (OOM kills, load average, libtpu lockfile) are shared state: attribute them per
process or serialize the jobs that read them, and include the lockfile holder in every idle check.

## Evidence
- [private notes: glm-5.x] (2026-10-15, "the kernel OOM counter is host-wide and re-queues the runner's
  jobs as host kills (log entry)")
- [private notes: glm-5.x decision log]; `notes/k2-glm-research.md` (libtpu lockfile collision)
- `ergo-private/notes/h1-glm-family.md` item 20; `notes/u5-pod-inventory.md` §2; `notes/playbook-src/glm.md` incident 41;
  `notes/playbook-src/qwen.md` B17
- Related: [025](025-shared-pod-co-tenants-hold-chips-and-ram.md), [028](028-shared-host-load-distorts-step-time.md)
