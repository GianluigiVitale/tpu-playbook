---
id: INC-proc-2026-10-10-concurrent-workers-same-output
title: Two workers wrote the same output directory, and start-time job lists duplicated in-flight work
date: 2026-10-10 / 2026-10-10
project: mxu-numerics
tags: [symptom:data-loss, layer:evaluation, layer:storage, hw:v5e, stack:jax, stack:vllm]
status: fixed
---

# Two workers wrote the same output directory, and start-time job lists duplicated in-flight work

## Context
mxu-numerics: v5e instances A and B, two workers of `YOUR_V5E_INSTANCE`, running the same battery and serving
arms, 2026-10-10.

## Symptom
- Both started `battery_new` in the same second (`20261010T211110Z`) and wrote the same un-suffixed path; the merge
  collided.
- Serving arm lists were evaluated at start, so concurrent workers could duplicate in-flight arms.

## Root cause
Output paths used second-resolution timestamps without an instance id, and work was not claimed atomically.

## How it was attacked
- What worked: comparing the two copies (their ground-truth sha was equal), so both were kept.
- Dead ends: none.

## Fix
Output directories carry the instance tag (`f412be9`); instance letters claimed atomically in GCS; `SERV_ARMS`
assigned per worker explicitly with `lane_done` as a cross-instance safety net; killed partial output moved to
`_stale/`, never deleted.

## Cost
A merge collision; no data lost [reported].

## Generalizable rule
Every output path includes the host or instance id (plus a random suffix), not only a timestamp, and concurrent workers
get explicit assignments or claim work atomically.

## Evidence
- [private notes: mxu-numerics] 2026-10-10 evening "Fixes"
- `ergo-private/notes/playbook-src/mxu.md` §23; `playbook-src/ops-infra.md` §34; `ergo-private/notes/k5-mxu.md` §3 items 4, 5
- Related: [021](021-parallel-agents-contended-shared-hosts.md), [028](028-preemption-split-paired-runs.md)
