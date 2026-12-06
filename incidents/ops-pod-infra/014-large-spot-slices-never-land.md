---
id: INC-ops-2026-08-23-large-spot-slices-never-land
title: Spot queued resources for 32+ chip slices never landed (0 of 746 attempts in 41 h)
date: 2026-08-23 / 2026-08-25
project: other
tags: [symptom:no-capacity, layer:infra, hw:v6e, hw:v5e, stack:gcloud]
status: fixed
---

# Spot queued resources for 32+ chip slices never landed (0 of 746 attempts in 41 h)

## Context
spot-automation, spot queued resources for `v6e-32` and `v5litepod-64` across several zones,
2026-08-23..25, while the v4 pod was down.

## Symptom
Every QR went `PROVISIONING -> SUSPENDING -> FAILED` (reclaimed before finishing boot); 746 attempts over 41 h,
0 landings [reported].

## Root cause
Spot capacity at large slice sizes is effectively unavailable; slice size is the variable, not zone or time of day.

## How it was attacked
- What worked: per-attempt telemetry in an events log, landing-rate tables per zone/type
  from a stats script; changed only the slice size, kept the zones.
- Dead ends: waiting on the big slices.

## Fix
Queue `v6e-8` / `v5litepod-16`. First landing 5.2 min after the switch (2026-08-25 14:45 UTC); these sizes land
33-100 % of the time [reported]. Then 249.1 h of spot compute over 84 pods by 2026-08-28 [reported].

## Cost
~2 days of queueing with zero compute [reported].

## Generalizable rule
On spot, ask for the smallest slice that fits the job (v6e-8, v5litepod-16); never wait on v6e-32+ or
v5litepod-64. Measure landing rates per size before planning around a slice.

## Evidence
- [private notes: spot-automation] §4 "PROVISIONING -> SUSPENDING -> FAILED", §5 (Aug 25), §14
- [private notes: spot-automation] item 1
- `ergo-private/notes/k6-ops.md` §1(b); `notes/playbook-src/ops-infra.md` incident 1
- Related: [015](015-spot-zone-churn-and-capacity-absent.md), [017](017-terminal-qrs-hold-quota-watcher-death.md)
