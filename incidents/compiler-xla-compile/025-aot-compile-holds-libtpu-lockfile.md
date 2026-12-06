---
id: INC-xla-2026-10-15-aot-compile-holds-libtpu-lockfile
title: A CPU-only AOT compile held /tmp/libtpu_lockfile, so the next TPU job failed at backend init
date: 2026-10-15 / 2026-10-15
project: glm-5.x
tags: [symptom:chip-held, symptom:crash, layer:compiler, layer:launcher, hw:v5e, stack:jax, stack:libtpu]
status: fixed
---

# A CPU-only AOT compile held /tmp/libtpu_lockfile, so the next TPU job failed at backend init

## Context
Program-identity study (W3 TPU evidence, log entry) on a small v5e host shared by several agent sessions. One session ran
an AOT lowering against a TPU topology description with `JAX_PLATFORMS=cpu`; another launched a TPU probe. 2026-10-15
20:57Z (attempt 1).

## Symptom
The probe could not initialise the TPU backend. The launcher's device-node check (`/dev/accel*` holders) had passed.

## Root cause
Any process that loads libtpu, including a CPU-only AOT compile with a topology description, takes
`/tmp/libtpu_lockfile` for its lifetime without opening a device node. Confirmed from the probe's error record and the
other session's AOT run on the same host.

## How it was attacked
- What worked: correlating the failed start with the other session's AOT run; adding the lockfile to the idle check.
- Dead ends: the device-node-only idle check.

## Fix
The launcher also refuses while the libtpu lockfile is held ([private commit]); attempt 2 ran after the AOT part ended.
MaxText's AOT needed `ALLOW_MULTIPLE_LIBTPU_LOAD=1` on a TPU host.

## Cost
One aborted attempt, no measurement lost [reported].

## Generalizable rule
Never run AOT/inspection tools that import libtpu on a host where a TPU run should start; include the lockfile holder
(`fuser /tmp/libtpu_lockfile`) in every idle probe.

## Evidence
- [private notes: glm-5.x]; [private notes: glm-5.x decision log] "Attempt 1" (~L5786-5791)
- `notes/k2-glm-research.md` §3; `notes/h1-glm-family.md` item 20; `notes/LESSONS.md` 3.10
- Related: [024](024-lowering-records-miss-production-programs.md), `../multihost-launch-runtime/`
