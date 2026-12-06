---
id: INC-mh-2026-07-07-orphaned-process-holds-chip-after-stop
title: Our own leaked or orphaned process kept holding a TPU chip after "cleanup" (1.5 days on one chip)
date: 2026-07-07 / 2026-11 (process-group discipline in place)
project: glm-5.x, other (co-tenant project)
tags: [symptom:chip-held, layer:launcher, layer:runtime, hw:v4-64, stack:vllm, stack:tpu-inference, stack:libtpu, stack:torch-xla, stack:tmux]
status: fixed
---

# Our own leaked or orphaned process kept holding a TPU chip after "cleanup"

## Context
- glm-tpu, v4-64, vLLM + tpu-inference: a leaked EngineCore, found 2026-07-07.
- another tenant's torch_xla harness (one process per chip), 2026-11.
- glm-tpu greenfield orphan-recovery work (WS32), 2026-08/09.

## Symptom
- glm: w-5 `accel0` stayed busy through every non-sudo cleanup sweep for 1.5 days.
- co-tenant project: killing a tmux session left the python child as an orphan holding its chip.
- glm WS32: workers deleted `/tmp/libtpu_lockfile` on exit, so an absent lock path was read as "idle" while an
  open-but-unlinked inode was still held.
- LESSONS: SIGTERM does not stop libtpu workers.

## Root cause
Cleanup targeted the wrong thing: non-privileged sweeps could not see or kill the leaked EngineCore; killing tmux does
not kill its process tree; the lock-path check does not prove nobody holds the lock.

## How it was attacked
- What worked: privileged per-host check of device holders (`sudo fuser /dev/accel* /dev/vfio/*`,
  `sudo find /proc/[0-9]*/fd -lname '/dev/accel*'`).
- Dead ends: non-sudo sweeps; killing the tmux session; checking only for the lockfile path.

## Fix
- glm `33576f90`: launcher stop phase runs `sudo pkill` and removes the libtpu lockfile; later "prove exact ownership
  before cleanup" and an 8-host zero-work census before and after every protected run.
- Harness pattern: `start_new_session=True` per run, `PR_SET_PDEATHSIG`, a job-tag env var inherited by
  every child (a job-tag env var `<chip>:<run_id>:<start>`), TERM the group then KILL after 60 s, post-run sweep of run
  processes still holding the chip, 60 s back-off after a fast non-zero exit; tested with a fake-accel file.

## Cost
One chip unusable for 1.5 days [reported].

## Generalizable rule
Every TPU job runs in its own session/process group with PDEATHSIG and a job tag; stop = kill the recorded group, then
a privileged per-host sweep proving no process holds `/dev/accel*` (a missing lockfile is not proof of idle).

## Evidence
- `glm-tpu @ 33576f90`
- `glm-tpu` `git show archive/research-20260922:docs/greenfield/WS32_ORPHAN_RECOVERY.md` (via `notes/k1-glm-main.md`)
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- `ergo-private/notes/LESSONS.md` §3 item 11, "Pod operations" item 56; `notes/playbook-src/glm.md` #17
- Related: [009](009-crash-leaves-stale-processes-next-init-fails.md), [012](012-chip-held-by-another-process.md), [013](013-unscoped-kill-hit-wrong-process.md)
