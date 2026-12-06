---
id: INC-ops-2026-10-26-shared-pod-co-tenants-hold-chips-and-ram
title: Co-tenants on the shared v4-64 hold chips, host RAM and hosts; launches fail, collide or touch hardware you do not own
date: 2026-10 (Qwen3.8-27B, exact day unknown) / open (structural: the pod is shared)
project: qwen3.8-27b, deepseek-v4.1, other
tags: [symptom:chip-held, symptom:crash, symptom:slow, layer:infra, layer:runtime, layer:launcher, hw:v4-64, stack:libtpu, stack:torch-xla]
status: mitigated
---

# Co-tenants on the shared v4-64 hold chips, host RAM and hosts; launches fail, collide or touch hardware you do not own

## Context
The v4-64 was shared by several projects and CI (see [../../ops/shared-pod.md](../../ops/shared-pod.md)).
Read-only inventory 2026-12-02, in generic terms:
- Other projects' single-chip harnesses on most hosts; when active they can hold every free chip, and some claim any
  free chip automatically.
- Other projects' CPU services (tens of GB RSS each) and chip-holding serving processes on some hosts.
- CI runners of other projects behind a root guard that kills CI cgroups when free disk or MemAvailable drops below a
  floor (it does not kill ML jobs).
- Single-host job queues with their own lock files, and a controller-side spot watcher that could launch once per boot
  with no TPU-busy check.
- A host OOM-guard script: `user.slice` cap 387 GB incl. tmpfs, earlyoom prefers python
  ([001](001-host-ram-runaway-freezes-worker.md)).

## Symptom
- Qwen3.8-27B (Oct 2026): worker 7's TPU held by another tenant's service; two probes on one host collided on
  `/tmp/libtpu_lockfile`; profiling a busy server corrupted the numbers.
- DeepSeek-V4.1, 2026-10-26: `TPU_PROCESS_BOUNDS=1,2,3` on w0-w5 ended `EXIT 134` on 6/6 hosts with
  `ICI fault <(0,0,2),(0,0,1)>`: the attempt probed physical ICI links toward w6/w7 chips held by another tenant.
- Chip held by another process (signature; here caused by an orphaned child process):
  ```
  rc=-6  open(/dev/accel3): Operation not permitted
  ```
  Each run died in 5-20 s.

## Root cause
Several independent tenants share chips, host RAM (one 387 GB `user.slice` cap per host that also counts tmpfs),
root disk, lockfiles and hosts, with no scheduler between projects. A sub-slice of the pod cannot form an ICI mesh
without touching other hosts' chips.

## How it was attacked
- What worked: idle checks before launch (`sudo fuser /dev/accel* /dev/vfio/*`, libtpu lockfile holder, tmux and
  queue-lock checks); running on the hosts that are free.
- Dead ends: assuming "no process of mine" means "chip free".

## Fix
- Qwen3.8-27B: per-port launch lock in `serve_v4.sh` (not inherited by the server), `profile_decode.py` refuses a
  busy server, bench idle guard, PID-verified stops; the fleet ran on 7 of 8 hosts ([private commits]).
- DeepSeek-V4.1: 6 one-host slices over DCN with `TPU_PROCESS_BOUNDS=1,1,1` forced; launchers exit 3 on anything else
  (fork commit, UNVERIFIED); the 32-chip ICI launcher is gated on an explicit owner-OK variable.
- A harness worker pattern: own session/process group per run, `PR_SET_PDEATHSIG`, job-tag env var to
  find chip holders, group TERM then KILL, post-run sweep; probes claim a chip only if no process holds it and never
  signal processes that are not theirs.
- Rules (playbook `ops/shared-pod.md`): never touch others' tmux, venvs, services, CI runners or guards;
  never restart anything on the pod; one TPU process per host (flock); `fuser /dev/accel*` empty on all hosts right
  before launch; leave a generous MemAvailable floor (a CI guard kills CI below it) and stay well above 4 % (else earlyoom picks your
  python); ask the slice owner before using chips or hosts.

## Cost
Qwen: one host unusable for the fleet [reported]. DeepSeek: a failed 6-host smoke and an ICI probe on hardware owned
by someone else [reported].

## Generalizable rule
On a shared pod, "free" must be proven per host right before launch (chips, lockfile, queue locks, RAM, disk), every
launcher must refuse topologies that reach hosts you do not own, and nothing that belongs to another tenant is ever
stopped, restarted or modified.

## Evidence
- `ergo-private/notes/u5-pod-inventory.md` §2, §4, §5 (2026-12-02); [private notes: shared-pod infra];
  `notes/k5-mxu.md` §5(e) items 1-2
- [private notes: co-tenant project]
