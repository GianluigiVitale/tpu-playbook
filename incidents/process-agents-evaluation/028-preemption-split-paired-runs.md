---
id: INC-proc-2026-10-09-preemption-split-paired-runs
title: Spot preemption split paired runs and pre-registered stages across instances
date: 2026-10-09 / 2026-10-22 (disclosed merge; resume kit)
project: mxu-numerics
tags: [symptom:no-capacity, layer:evaluation, layer:infra, hw:v5e, hw:v6e, stack:vllm, stack:gcloud]
status: mitigated
---

# Spot preemption split paired runs and pre-registered stages across instances

## Context
mxu-numerics v6e and v5e spot lanes, October 2026. A pre-registered design required that one instance
complete all stages, and twin runs (R1 vs R1') ran on the same hardware.

## Symptom
- Instance A was preempted on 2026-10-09; PINSERVE v6e never completed all 7 stages on one instance.
- Twin pairs were no longer on one instance; the scored v6e set had to merge runs from three instances.
- Four XProf v6e replications were preempted; a v5e US landing ran 13 minutes unwatched.

## Root cause
The evaluation design assumed a stable instance on spot capacity that does not provide one (see
[../ops-pod-infra/](../ops-pod-infra/) for capacity details).

## How it was attacked
- What worked: checking P0/P3 token identity across instances before merging, and disclosing the merge as a deviation.
- Dead ends: waiting for one instance to complete all stages.

## Fix
A new instance letter per landing; an identity log (gcloud describe, GCE instance id, `jax.devices()` coords, lspci);
a regression battery before any job; anchors rerun on the new instance; one-command `v6e_resume.sh` / `v5e_resume.sh`;
`lane_done.py` cross-instance skip; push after every job; a landing hook starts the kit.

## Cost
Days of schedule; a disclosed deviation in the paper [reported].

## Generalizable rule
On spot capacity, make every job idempotent and pushed on completion, run pairs that must share hardware back-to-back
inside one job, and pre-register what happens when an instance disappears.

## Evidence
- [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/ops-infra.md` §35; `playbook-src/mxu.md` §34; `ergo-private/notes/k5-mxu.md` §3 item 18
- Related: [026](026-raw-evidence-lost-with-hosts.md), [027](027-concurrent-workers-same-output-dir.md), [../../hardware/v6e.md](../../hardware/v6e.md)
