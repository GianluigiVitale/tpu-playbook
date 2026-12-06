---
id: INC-mh-2026-08-27-worker-number-is-not-process-index
title: TPU-VM worker number is not jax.process_index(); ownership inferred from hostnames was wrong
date: 2026-08-27 / 2026-12-02 (re-confirmed on the recreated v4-64 pod)
project: glm-5.x, amazon-ergo, mxu-numerics
tags: [symptom:wrong-output, layer:runtime, layer:loader, layer:sharding, hw:v4-64, hw:v5e, stack:jax]
status: fixed
---

# TPU-VM worker number is not jax.process_index(); ownership inferred from hostnames was wrong

## Context
- glm-tpu greenfield engine, direct final-owner weight loading on v4-64 (8 hosts), 2026-08 (RESEARCH_LOG 2026-08-27 13:27).
- amazon-ergo m1 collective benchmark on the recreated `YOUR_TPU_NAME`, 2026-12-02, jax 0.11.2.
- mxu-numerics v5e multi-host run, 2026-10-21 (4 hosts).

## Symptom
glm: "outer host/JAX identity is wrong" in an acquisition; per-host loading placed data by worker suffix. m1: w0
reported `process_index` 3. mxu-numerics: worker w-0 had `process_index` 2 of 4.

## Root cause
JAX assigns process ids independently of the TPU-VM worker suffix. On the glm fleet launch workers 0..7 mapped to JAX
processes `[1,6,0,7,2,4,3,5]`. Two related traps: `NamedSharding.addressable_devices` is an unordered set, and on v4
`local_hardware_id` may be `None`. Confirmed by capturing the launch-host / JAX-process / device permutation.

Note: when `process_id` is passed explicitly from the hostname suffix (glm-tpu launcher), the worker number becomes the
rank by construction; auto-detected ids do not follow worker order (`notes/u6-critic.md` A4 resolves the apparent
contradiction between u2 and u5).

## How it was attacked
- What worked: record the full launch-host/JAX-process/device permutation at runtime (a ~39 s model-free "topology
  binding" fleet job; all 8 hosts agree on one digest) and authenticate it before direct loading.
- Dead ends: none recorded.

## Fix
- Never infer process or device ownership from hostnames or worker suffixes; read it from JAX (`jax.process_index()`,
  `device.process_index`, `device.coords`) and pin it in a topology record checked at init.
- Feed `make_array_from_single_device_arrays` in `addressable_devices_indices_map(global_shape)` order and verify by
  content.
- m1 rule: explicit `process_id=worker` for init, but derive device facts from `jax.devices()`/coords and choose
  "rank 0" duties deliberately.

## Cost
unknown

## Generalizable rule
Worker number, IP order, process index and device order are four different orderings. Capture the mapping from JAX at
runtime, pin it, and never place data by hostname.

## Evidence
- `glm-tpu` `git show archive/research-20260922:docs/greenfield/GATE_D_LESSONS.md` L421-426, L521
- `glm-tpu` RESEARCH_LOG 2026-08-27 13:27 (`git show a7293fd9^:docs/RESEARCH_LOG.md`)
- `ergo-private/notes/m1-collectives-measured.md`
- [private notes: mxu-numerics] (via `notes/k5-mxu.md` item 21)
- `ergo-private/notes/k1-glm-main.md` (topology binding); `notes/playbook-src/glm.md` #29
- Related: [002](002-distributed-init-needs-explicit-args.md), [../../hardware/v4-64-pod.md](../../hardware/v4-64-pod.md)
