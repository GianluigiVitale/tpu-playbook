---
id: INC-ops-2026-06-01-spot-preemption-loses-work-and-env
title: Spot preemption loses in-flight work, leaves a half-restored env and splits paired runs across instances
date: 2026-06-01 / open (inherent to spot; mitigated by idempotent jobs)
project: mxu-numerics, qwen-flash-v6e, other
tags: [symptom:data-loss, symptom:crash, layer:infra, hw:v6e, hw:v5e, stack:gcloud, stack:vllm]
status: mitigated
---

# Spot preemption loses in-flight work, leaves a half-restored env and splits paired runs across instances

## Context
Spot v5e/v6e VMs. Occurrences:
- study-a v5e rebuild 2026-06-01 and mxu-numerics v5e 2026-06-02.
- mxu-numerics v6e-4 instance A (`YOUR_V6E_INSTANCE`) preempted 2026-10-08 22:20-22:37Z; later v6e/v5e instances preempted within
  minutes.
- qwen-flash-v6e: EU v6e-8 unavailable from 2026-09-01; a replacement host appeared 2026-09-03.

## Symptom
- Arm R6 lost mid-flight; node came back under the same name with a NEW GCE id; spot QRs did NOT re-queue themselves.
- Restored env: `~/vllm-env` python symlink dangling (no numpy/jax); `setup.sh` died mid-restore (gcsfuse rsync crash,
  no venv, no cron).
- Twin pairs (R1 vs R1') no longer on one instance; the scored v6e set merged runs from three instances; four XProf
  v6e replications preempted.

## Root cause
Spot capacity is reclaimed at any time (notice best-effort <= 30 s on TPU, no 120 s preview [reported]). Work and env
lived on the instance; uv venvs point at a managed CPython outside the venv tarball.

## How it was attacked
- What worked: identity log per instance (gcloud describe, GCE instance id, `jax.devices()` coords, lspci);
  regression battery before any job; rerun anchors on the new instance.
- Dead ends: assuming the same node name means the same machine.

## Fix
- Every job idempotent and resumable: write `.part` then rename, `git push` after every job, raw outputs to
  `gs://.../runs/`; incremental JSONL so a preemption costs <= 1 unit.
- One-command resume `scripts/v6e_resume.sh` / `v5e_resume.sh` (atomic GCS claim of a new instance letter, bring-up,
  replicate gate, queue); cross-instance skip `scripts/lane_done.py`; a landing hook starts the kit.
- Env as tarball in `gs://.../runs/env/`, plus `uv python install 3.12` when the symlink dangles; 81,288 result JSONs
  re-synced with `gcloud storage rsync`.
- QR watchdog that re-creates SUSPENDED/FAILED QRs every 600 s ([private notes: mxu-numerics] step 0e; written
  in the allocation plan, deployment unverified).
- qwen-flash-v6e: everything in git + bucket, HANDOFF names the exact next command, idempotent `setup.sh`; recovery repeated
  no setup or download.

## Cost
About one night of the v6e lane; a disclosed deviation in the paper; days of schedule [reported].

## Generalizable rule
Treat every spot VM as disposable: any preemption is a new instance with a new id. Rerun bring-up and gates, never
pair runs across instances, and run pairs that must share hardware back-to-back inside one job.

## Evidence
- [private notes: mxu-numerics] 2026-10-09;
  [private notes: mxu-numerics] §6
- [private notes: study-a] (v5e recovery), [private notes: study-a] §8
- [private notes: qwen-flash-v6e] §"Qwen upstream PR preparation while v6e is unavailable"
- `ergo-private/notes/playbook-src/mxu.md` incident 12; `notes/playbook-src/ops-infra.md` incidents 18, 35;
  `notes/playbook-src/qwen.md` A19
- Related: [008](008-bucket-restore-clobbers-git-checkout.md), [015](015-spot-zone-churn-and-capacity-absent.md)
