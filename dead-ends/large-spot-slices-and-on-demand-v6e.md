---
id: DE-large-spot-slices-and-on-demand-v6e
title: Waiting for large spot slices (v6e-32, v5litepod-64), on-demand v6e, EU v5litepod-4, and short-lived zones
date: 2026-08-23..25 (spot sizes); 2026-10-10..21 (v5e-4, on-demand v6e)
projects: [spot-automation, mxu-numerics, study-a]
tags: [layer:infra, hw:v5e, hw:v6e, stack:gcloud]
verdict: dead (as of 2026-10); re-check capacity occasionally
---

# Large spot slices and on-demand v6e

## The idea
Get a 32+ chip slice from spot quota (or on-demand v6e) to run multi-host experiments outside the shared v4-64.

## What was tried
| request | result | label | date |
|---|---|---|---|
| v6e-32 / v5litepod-64 spot QRs | 0 of 746 attempts landed in 41 h (`PROVISIONING -> SUSPENDING -> FAILED`) | reported | 2026-08-23..25 |
| v4-32 on-demand QR (not spot) | stuck WAITING_FOR_RESOURCES 24 h+ | reported | by 2026-05-30 |
| On-demand v6e | refused at admission "Insufficient capacity" in every zone | reported | 2026-10-12 |
| EU `v5litepod-4` spot | never landed (2026-10-10); 7-8 failed provisions (2026-10-21); US v5e accepts only v5litepod-16 | reported | 2026-10 |
| zone-US-east v6e-8 | lands every time; mean pod life 0.5 h over 77 pods (shorter than the 8 m 18 s setup + work) | reported | 2026-08-25..28 |

## Why it failed
Spot capacity at large slice sizes is effectively unavailable; slice size, not zone or time of day, is the variable.
Some zones have so much demand that pods are preempted almost at once.

## Cost
~2 days of queueing with zero compute; repeated lost setups in zone-US-east; two wrong zone verdicts from 2 samples. [reported]

## Revisit only if
quota or capacity changes; probe with one QR and a deadline, never a blocking wait. Working path: v6e-8 / v5litepod-16
in zones chosen by measured mean pod life ([proven](../proven-paths/spot-small-slices-watcher.md)).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incidents 1, 2; "Dead ends"; [private notes: spot-automation]
- `ergo-private/notes/playbook-src/mxu.md` incident 34; [private notes: mxu-numerics]
- [private notes: study-a] item 10 (v4-32); [private notes: shared-pod infra]
