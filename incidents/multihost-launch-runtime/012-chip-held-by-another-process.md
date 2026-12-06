---
id: INC-mh-2026-06-02-chip-held-by-another-process
title: TPU job dies at start (rc=-6 open(/dev/accel*) / backend init failure) because another process holds the chip or the libtpu lock
date: 2026-06-02 / mitigated (idle probe before every launch)
project: glm-5.x, qwen3.8-27b, mxu-numerics, other (co-tenant project)
tags: [symptom:chip-held, symptom:crash, layer:runtime, layer:launcher, layer:agent-workflow, hw:v4-64, hw:v5e, stack:libtpu, stack:jax, stack:torch-xla]
status: mitigated
---

# TPU job dies at start because another process holds the chip or the libtpu lock

## Context
Shared hosts (the shared v4-64 has several co-tenant projects; spot v5e/v6e hosts run several agents).
- another tenant's torch_xla harness on the v4-64, 2026-11.
- Qwen3.8-27B fleet on v4-64, 2026-10-03/04.
- glm-tpu greenfield (2026-08) and glm harness study (2026-10, log entry/098).
- mxu-numerics, v5e, 2026-06-02 (about 80 workflow agents).

## Symptom
```
rc=-6
open(/dev/accel3): Operation not permitted
```
The run dies in 5-20 s (seen on a shared host). Other forms: worker 7's TPU held by an unrelated
another tenant's service; two probes on one host collide on `/tmp/libtpu_lockfile`; a pytest "offline CPU" run opened
`/dev/accel*` during collection or lowering; a CPU-only AOT compile against a topology description made the next TPU
job fail at backend init while the device-node check passed; workflow sub-agents launched their own TPU experiments and
blocked the main probe. It looks like a code or libtpu bug.

## Root cause
The chip, or the libtpu lockfile, is held by another process: a foreign project's job, a second probe, our own
orphaned child (a worker that sent SIGTERM to the job only at its time limit left a
child holding `/dev/accel3` for 20 more minutes, see [011](011-orphaned-process-holds-chip-after-stop.md)), or
our own non-TPU tool. Any process that imports libtpu (even `JAX_PLATFORMS=cpu` with a topology description) takes
`/tmp/libtpu_lockfile` for its lifetime.

## How it was attacked
- What worked: `sudo fuser /dev/accel* /dev/vfio/* /tmp/libtpu_lockfile` on every host right before launch.
- Dead ends: checking only device nodes (missed the lockfile holder).

## Fix
- Idle probe in every launcher: no `/dev/accel*` holder and no libtpu lockfile holder, else refuse (exit 2 = refused,
  not an attempt). Probe workers claim a chip only when free (`accel_holders`, state `chip_wait`).
- Every non-TPU Python process on a TPU host exports `JAX_PLATFORMS=cpu` before importing JAX; the equivalence harness
  refuses heavy gates while a TPU run is live (`budget.py`). No AOT/inspection tools on a host where a run should start;
  MaxText AOT on a TPU host needed `ALLOW_MULTIPLE_LIBTPU_LOAD=1`.
- Per-port launch lock (`serve_v4.sh`, not inherited by the server); `profile_decode.py` refuses a busy server.
- Sub-agents never import jax or touch a TPU; one TPU owner per job.

## Cost
Burned runs on one host [reported]; others unknown.

## Generalizable rule
`rc=-6 open(/dev/accel*)` means "chip held", not "code broken". Before every launch check device holders AND the libtpu
lockfile holder on every host; leave other people's processes alone.

## Evidence
- [private notes: co-tenant project] (via [private notes: shared-pod infra], §1c)
- [private notes: Qwen3.8-27B]
- `glm-tpu` GATE_D_LESSONS "Iteration budget and closure rule"; `tools/equivalence/README.md`
- [private notes: glm-5.x decision log] ~L6466; log entry attempt 1, log entry (via `notes/k2-glm-research.md` §3, `notes/h1-glm-family.md` item 20)
- [private notes: mxu-numerics] 2026-06-02 (PM-2) "Operational lesson"
- `ergo-private/notes/u5-pod-inventory.md` §2; `notes/playbook-src/glm.md` #30; `playbook-src/qwen.md` B17; `playbook-src/mxu.md` #22
- Related: [011](011-orphaned-process-holds-chip-after-stop.md), [../../ops/shared-pod.md](../../ops/shared-pod.md)
