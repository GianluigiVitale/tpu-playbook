---
id: INC-ops-2026-07-11-root-disk-filled-by-dumps-and-logs
title: Root disks fill up with dumps, logs and caches, and the failures look like model or engine bugs
date: 2026-07-11 / open (recurs; guards exist per project)
project: glm-5.x, other
tags: [symptom:crash, symptom:silent-failure, layer:storage, layer:infra, hw:v4-64, stack:libtpu, stack:xla]
status: mitigated
---

# Root disks fill up with dumps, logs and caches, and the failures look like model or engine bugs

## Context
v4-64 pod, ~97-100 GB root disk per host, shared by several projects. Occurrences:
- GLM-5.x July 2026 campaign, at least 7 disk incidents (glm-tpu RESEARCH_LOG 2026-07-11 .. 07-27).
- co-tenant project 2026-11-10: Google's `healthagent` container on w1 (512 MiB limit) in an OOM loop since 04:27 UTC
  wrote ~0.7 GB/h of kernel log; root fell to 6 GB free. 2026-11-11: own crash dump (605 MB) on w1.
- Read-only inventory 2026-12-02: w7 root 97G used / **0 free**; w0 17G, w1 13G free.

## Symptom
GLM (each first looked like a model/engine problem):
- w-4 held 55 GB of parked dump archives; its raylet died on 14 relaunches and probes INFRA-failed for 4 h, while the
  disk degraded during gate2's failure window and confounded the "lottery" hypothesis.
- w-2 `/tmp` held ~17 GB of small dump files invisible to top-N listings -> 7/8-node join failure.
- ENOSPC from 22-slot 128K step dumps (draw-2).
- 35 GB of an agent session's own scratchpad debris.
- dense-262K health dumps at 166 MB/step (~34 GB/host).
- a false disk alarm caused by an ssh transient.
- 2.49 GB of duplicate HLO paths + 2.23 GB of XPlanes filled the orchestrator disk after a valid run.
w7 (2026-12-02): any process writing to `/` (libtpu `/tmp/tpu_logs`, JAX `TMPDIR`) can fail with ENOSPC.

## Root cause
Unbudgeted writes to the root disk: debug/step dumps, HLO/XPlane evidence fan-out, libtpu logs that never rotate,
pip unpack leftovers (`/tmp/pip-unpack-*` 3.9 GB on w7), another tenant's model and compile caches on w7, a platform agent's log flood. Confirmed per case with `sudo du -xsh` and prefix counting.

## How it was attacked
- What worked: `sudo du -xsh` plus prefix counting (top-N listings miss many small files); tagging disk-affected runs
  INFRA so they never count as verdicts; for the log flood, saving non-spam lines then emptying `syslog`/`kern.log`
  and an rsyslog rate limit (600 lines / 60 s) on w1 and w5, without restarting the Google agent.
- Dead ends: treating the failures as model or lottery effects (one hypothesis confounded).

## Fix
- glm-tpu `scripts/disk_watchdog.sh` (15 GB floor; a failed poll is an ssh transient, escalated only after 5 in a
  row), `scripts/dump_archiver.sh` (quota'd GCS archival), dumps trimmed to 4 slots, gate-class runs UNARMED (an armed
  128K gate would write ~230 GB), hard-link duplicate evidence, preflight bytes before download.
- mxu-numerics runner: disk guard refuses at >= 80 % root use (`XPROF_DISK_MAX_PCT`, [private notes: mxu-numerics];
  `scripts/tpu_queue.sh` has no disk guard).
- Remaining (2026-12-02): w7 at 0 free; lowest-risk reclaim needs owner OK (pip unpack + pip cache ~8 GB). Put
  `TMPDIR`, libtpu log dir and caches on your own tmpfs root (UNVERIFIED that every libtpu write honours them).

## Cost
GLM: many hours and one confounded hypothesis [reported]. co-tenant project: log flood contained the same day [reported].

## Generalizable rule
Give dumps, logs and evidence a disk budget the way models get an HBM budget, preflight root free space on every
host before every run, and tag disk-affected runs as INFRA, never as results.

## Evidence
- `glm-tpu @ a10782a6`, `75773040`, `e5a38207`, `18edf505`, `8f3d9d35`, `c2a07303`; glm-tpu `RESEARCH_LOG` 2026-07-11
  11:20, 07-13 15:40, 07-24 04:00, 07-27 01:05; GATE_D_LESSONS "Evidence fanout needs a disk budget"
- [private notes: co-tenant project]
- `ergo-private/notes/u5-pod-inventory.md` §2, §6; [private notes: shared-pod infra]; `notes/h3-mxu-misc.md` item 18
- `ergo-private/notes/playbook-src/glm.md` incident 15
- Related: [003](003-full-boot-disk-ssh-key-refused.md), `ops/shared-pod.md`
