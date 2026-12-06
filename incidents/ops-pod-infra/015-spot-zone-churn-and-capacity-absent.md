---
id: INC-ops-2026-08-25-spot-zone-churn-and-capacity-absent
title: Some zones land spot pods every time but preempt them within minutes; on-demand v6e and EU v5e-4 never came
date: 2026-08-25 / open (capacity is external)
project: other, mxu-numerics
tags: [symptom:no-capacity, layer:infra, hw:v6e, hw:v5e, stack:gcloud]
status: mitigated
---

# Some zones land spot pods every time but preempt them within minutes; on-demand v6e and EU v5e-4 never came

## Context
spot-automation measurement 2026-08-25..28; mxu-numerics lanes 2026-10-08..22.

## Symptom
- zone-US-east v6e-8: 77 pods, 41.5 h total, mean life 0.5 h, longest 6.8 h; median life shorter than `setup.sh`
  (8m18s). zone-EU-a v6e-8: 3 pods, 64 h, mean 21.3 h (~43x). v5litepod-16 in zone-EU-b and zone-US-central:
  mean 35-37 h, longest 70.2 h [reported].
- mxu-numerics: "US spot is preempted almost immediately; only the EU holds"; on-demand v6e refused at admission with
  "Insufficient capacity" in every zone (2026-10-12); `YOUR_V5E_INSTANCE` (v5litepod-4) never landed
  (2026-10-10); v5e EU failed provisioning 8 times on 2026-10-21; one US v5e landing ran 13 min unwatched.

## Root cause
Per-zone spot demand (zone-US-east is the highest-demand v6e zone) and external capacity limits.

## How it was attacked
- What worked: heartbeat-based pod uptime (a dashboard script) instead of watcher-observed events (events undercount:
  129.9 vs 146.9 h); zone ranking by mean pod life.
- Dead ends: zone-EU-a was "written off twice on two samples before the data corrected that".

## Fix
Only zone-EU-a (v6e) and zone-EU-b (v5e) are promoted to real work; zone-US-east only for short opportunistic
jobs; stability gate (pod must hold ACTIVE 10 min before rehydration is spent). mxu-numerics: accept whatever lands
(v6e-8 instead of v6e-4; one worker of a v5litepod-16 under the single-host override), make instances interchangeable
via a replicate gate, keep a disclosure log of topology deviations.

## Cost
Repeated lost setups; two wrong zone verdicts; days of schedule; PINSERVE v6e arms merged from 3 instances
(disclosed deviation) [reported].

## Generalizable rule
Choose zones by measured mean pod life, not landing rate, and never judge a zone on 2 samples. Plan for spot
capacity to be absent: any instance must be able to resume any job.

## Evidence
- [private notes: spot-automation] §14, §15; [private notes: spot-automation]
- [private notes: mxu-numerics] "FINAL DECISION"; [private notes: mxu-numerics] 2026-10-10, 2026-10-13;
  [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/ops-infra.md` incident 2; `notes/playbook-src/mxu.md` incident 34
- Related: [014](014-large-spot-slices-never-land.md), [016](016-spot-preemption-loses-work-and-env.md)
