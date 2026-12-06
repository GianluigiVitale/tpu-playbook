---
id: INC-ops-2026-10-17-shared-host-load-distorts-step-time
title: Step-time measurements on shared hosts were uninterpretable: a run under host load 352 was 5.4x slower than its pair
date: 2026-10-17 / 2026-10-17 (timing reported, not interpreted)
project: glm-5.x
tags: [symptom:slow, layer:infra, layer:evaluation, hw:v5e, stack:jax]
status: wont-fix
---

# Step-time measurements on shared hosts were uninterpretable: a run under host load 352 was 5.4x slower than its pair

## Context
GLM harness study review round 4 (log entry, 2026-10-17): four hosts of a 16-chip v5e slice (`4x4` and `8x2`),
fixture-tier engine, other study sessions running on the same hosts.

## Symptom
Every step-time difference came with host load 24-263 from other sessions; none ran under load 20. A pristine run
under load 352 was 5.4x slower than its pair. Pristine runs drifted 1.503 -> 1.566 ms (+4 %, CIs not overlapping)
within one 29-min campaign on an idle host [reported].

## Root cause
Host CPU contention from co-tenant sessions (the step is host-overhead sensitive); time could not be isolated from
other sessions' CPU load.

## How it was attacked
- What worked: recording 1-min loadavg samples in every timing receipt; pairing runs.
- Dead ends: interpreting step-time deltas as effects of the change.

## Fix
Time column reported, not interpreted; study CPU jobs ran at niceness 10 or 19 (decision log); host load recorded in every timing receipt;
heavy CPU gates refuse while a TPU run is live on the host.

## Cost
A timing result of the study could not be used as evidence [reported].

## Generalizable rule
On shared hosts record host load with every timing number and repeat on an idle host before claiming a speed
difference; a same-config twin run is the noise floor.

## Evidence
- [private notes: glm-5.x decision log] (2026-10-17), log entries
- `ergo-private/notes/k2-glm-research.md` (shared hosts, step time)
- Related: [025](025-shared-pod-co-tenants-hold-chips-and-ram.md), [027](027-host-global-state-misattributed.md)
