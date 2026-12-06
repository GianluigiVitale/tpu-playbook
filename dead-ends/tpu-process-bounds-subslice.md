---
id: DE-tpu-process-bounds-subslice
title: Carving a multi-host sub-slice of the pod with TPU_PROCESS_BOUNDS (e.g. 1,2,3)
date: 2026-10-25/26
projects: [deepseek-v4.1]
tags: [layer:launcher, layer:runtime, hw:v4-64, stack:libtpu]
verdict: dead on the shared pod
---

# TPU_PROCESS_BOUNDS sub-slice

## The idea
Use 6 of the 8 hosts (w0-w5) as one 24-chip ICI slice by setting `TPU_PROCESS_BOUNDS=1,2,3`, leaving w6/w7, which were in use by other work.

## What was tried
V4.1 bring-up with `TPU_PROCESS_BOUNDS=1,2,3` on the shared v4-64.

## Why it failed
`smoke_mesh_ici` ended EXIT 134 on 6/6 hosts with `ICI fault <(0,0,2),(0,0,1)>`: libtpu probed physical ICI links toward
the w6/w7 chips outside the allowed set. The project ran 6
one-host slices joined over DCN instead, which capped per-request decode (~12.5 tok/s ceiling,
[dead end](hierarchical-collectives-dcn-floor.md)).

## Cost
Small directly; indirectly the DCN latency floor for the whole V4.1 campaign. [reported]

## Revisit only if
You own the whole slice (all 8 hosts, full 2x4x4 topology), or Google documents sub-slice bounds for v4 queued resources.
Single-host and single-chip bounds do work ([proven](../proven-paths/single-host-processes-on-multihost-slice.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 32; "Dead ends"
- [private notes: deepseek-v4-port] (Rules)
