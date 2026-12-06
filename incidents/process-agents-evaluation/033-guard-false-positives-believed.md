---
id: INC-proc-2026-07-19-guard-false-positives-believed
title: Guards and monitors with undocumented false-positive modes were believed
date: 2026-07-19 (first seen, GLM) / 2026-10-15 (last listed occurrence fixed)
project: glm-5.x
tags: [symptom:wrong-output, symptom:crash, layer:evaluation, layer:infra, hw:v4-64, hw:cpu, stack:jax]
status: mitigated
---

# Guards and monitors with undocumented false-positive modes were believed

## Context
GLM engine campaign on the v4-64 pod (July 2026) and its harness study on shared CPU hosts (October 2026). Guards were
added to catch cache corruption, disk exhaustion and OOM kills.

## Symptom
| Where, when | Trip | Reality |
|---|---|---|
| Engine-lottery hunt, 2026-07-19 | Guard-2 (striped-cache persistence) tripped; a "conviction" was announced at 06:55 and believed for 4 h | A page-reuse/replay false positive; the caches were clean. The guard's per-step snapshots also caused a 2.7x slowdown misread as a signal. |
| July 2026 | Disk alarm | An ssh transient, not a full disk. |
| Harness study, 2026-10-15 | An OOM test (from a clone without the guard) re-queued two confirmatory jobs of another runner as host kills at 21:08Z | The kernel OOM-kill counter is host-wide. |

## Root cause
The guards' false-positive modes were not documented or tested before their trips were trusted; host-global counters
were read as per-job signals.

## How it was attacked
- What worked: re-checking the caches directly; escalating disk alarms only after 5 failed polls in a row.
- Dead ends: four hours of work on the false conviction.

## Fix
Disk watchdog with a 5-in-a-row rule; skip the OOM test while a runner CLI is live on the host; guards documented with
their false-positive modes (GLM `GATE_D_LESSONS.md`).

## Cost
4 hours on a false conviction [reported]; requeued jobs [reported].

## Generalizable rule
Document each guard's false-positive modes and test them before believing a trip; attribute host-global counters (OOM
kills, load average, lockfiles) per process, or serialize the tests that read them.

## Evidence
- `glm-tpu` @ `75acdc05`, `9d37c3b8`, `04baa8cb`; [private notes: glm-5.x] (OOM test skips while a runner CLI is live, log entry), [private commit] (log entry: two S1c-A confirmatory jobs re-queued at 21:08Z)
- `ergo-private/notes/playbook-src/glm.md` §11, §15(f), §41
- Related: [009](009-root-cause-declared-from-one-clean-run.md), [010](010-instrument-misread-as-signal.md), [../ops-pod-infra/](../ops-pod-infra/)
