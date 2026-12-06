---
id: INC-mh-2026-10-26-subslice-process-bounds-ici-fault
title: TPU_PROCESS_BOUNDS for a 6-host sub-slice probed ICI links to hosts we do not own (EXIT 134, ICI fault)
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:crash, layer:runtime, layer:launcher, layer:infra, hw:v4-64, stack:libtpu, stack:jax]
status: fixed
---

# TPU_PROCESS_BOUNDS for a 6-host sub-slice probed ICI links to hosts we do not own

## Context
DeepSeek-V4.1 port on w0-w5 of the v4-64 (w6/w7 in use by other work), jax 0.11.2, libtpu 0.0.48,
2026-10-26. Attempt to form one 24-chip ICI mesh with `TPU_PROCESS_BOUNDS=1,2,3`.

## Symptom
`smoke_mesh_ici` ended `EXIT 134` on 6/6 hosts with `ICI fault <(0,0,2),(0,0,1)>` (6 ICI faults at z=1/z=2). The
attempt probed physical ICI links toward hosts that are w6 or w7 [estimate in the source].

## Root cause
The physical slice is 2x4x4 with `TPU_PROCESS_BOUNDS=1,2,4` (GCE metadata, deepseek-v4-port RESEARCH_LOG L3027); hosts w0-w5 are not an ICI box, so a sub-slice of the pod cannot
form an ICI mesh, and trying touches hardware outside the allowed set.

## How it was attacked
- What worked: 6 one-host slices joined by megascale over DCN with `TPU_PROCESS_BOUNDS=1,1,1` forced. On v4 VMs the
  megascale NUMA pools abort (chip NUMA node -1) and needed 5 `--megascale_*numa*=false` libtpu flags
  ([private notes: deepseek-v4-port]).
- Dead ends: the ICI sub-slice ("do not repeat").

## Fix
Fork commit (2026-10-26): `run_host.sh` refuses `TPU_PROCESS_BOUNDS` other than 1,1,1 (exit 3); the 32-chip ICI
launcher `run_serve_ici32.sh` exits 3 unless `DSV41_ICI32_OWNER_OK=yes`; launch refuses forbidden IPs.

## Cost
unknown

## Generalizable rule
A subset of a pod's hosts cannot form an ICI mesh; use DCN multi-slice or the whole slice, and make launchers refuse
topologies and hosts you are not allowed to use.

## Evidence
- [private notes: tpu-inference fork]
- [private notes: deepseek-v4-port] Rules, [private notes: deepseek-v4-port] Rules, [private notes: deepseek-v4-port]
- `ergo-private/notes/k3-deepseek.md` §4-§5; `notes/playbook-src/deepseek.md` #32
- Related: [001](001-single-host-on-slice-init-hang.md), [../../hardware/v4-64-pod.md](../../hardware/v4-64-pod.md)
