---
id: INC-xla-2026-10-16-lowering-records-miss-production-programs
title: Offline lowering recorded 44 of 98 production programs, and CPU-device lowering silently dropped Mosaic kernels
date: 2026-10-16 (MaxText CPU route) ; 2026-10-17 (44/98 capture gap) / 2026-10-23 (closure probe designed)
project: glm-5.x, other
tags: [symptom:silent-failure, layer:compiler, layer:evaluation, hw:cpu, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:pallas, stack:mosaic, stack:maxtext]
status: mitigated
---

# Offline lowering recorded 44 of 98 production programs, and CPU-device lowering silently dropped Mosaic kernels

## Context
Program-identity ("lowerprint") study on the GLM-5.x engine and on MaxText, Oct 2026: lower TPU programs on a CPU host,
fingerprint them, and AOT-compile against a TPU topology description, to check device programs without a pod.
JAX/jaxlib 0.10.1 (GLM), MaxText on v5e-8/v6e-8.

## Symptom
- A test-style lowering of the public program builder recorded 44 of the 98 programs production compiles; every
  weight-unpacking decoder program (FP8 table decoders, compiled outside the builder at 9 geometries) was missing.
- MaxText reads the mesh devices' platform to pick its attention kernel and whether MoE kernels are interpreted
  (18 platform/device-kind read lines); lowered on plain CPU devices, no program held a Mosaic kernel (0, against 32
  of 34 configurations on the topology route; the other 2 are a model without kernels), and identities differed from
  the topology route in 32 of 34 configurations (log entry).

## Root cause
- The record was built from a test path, not production's start-up path (`_load`, real program builder).
- Program builders that query the backend produce different programs when lowered off-TPU.

## How it was attacked
- What worked: capture along the real start-up path, stubbing only device facts (checkpoint loader, cross-host gather,
  device stats, compile call): 98/98 recovered. Lowering with a TPU topology description
  (`jax.experimental.topologies.get_topology_desc("v4:2x4x4", "tpu", chip_config_name="megacore")`) instead of CPU
  devices: v4 2x4x4 AOT on a v5e host's CPUs compiled 98/98 in 453-516 s, byte-identical across 2 fresh processes; on a
  real 4-host v5e slice StableHLO and `memory_analysis()` equal for 98/98 (optimized HLO equal after normalization).
- Dead ends: test-style lowering; CPU-device lowering for kernel-selecting code.

## Fix
Census and precompile lists built from the production start-up path; a static scan forbidding backend queries in
program builders ([private notes: glm-5.x]); AOT via topology description
([private notes: glm-5.x]). Caveat: the production tier (where HBM admission bites) was
never AOT-compiled in the study.

## Cost
unknown (study time) [reported as a capture gap found in review].

## Generalizable rule
Record and precompile programs from the production start-up path, and lower with a TPU topology description, never plain
CPU devices; otherwise kernels and loader-side programs silently drop out of your census and later compile live.

## Evidence
- [private notes: glm-5.x decision log] (2026-10-17), log entry (2026-10-23, 98/44/98 closure probe)
- [private notes: glm-5.x decision log] (2026-10-16, MaxText route), log entry (verifier pass on the MaxText-route decision);
  log entry (AOT 453.6-516.0 s, two fresh processes 98/98 byte-identical), log entry (4-host v5e slice, 98/98)
- `notes/k1-glm-main.md` §C3, §C5; `notes/k2-glm-research.md` §2, §7; `notes/k6-ops.md` §5 item 9; `notes/h1-glm-family.md` item 37;
  `notes/LESSONS.md` 8.24, 8.25, 8.33
- Related: [001](001-serving-live-compile-launch-id-halt.md), [025](025-aot-compile-holds-libtpu-lockfile.md),
  [004](004-cache-key-hashes-pallas-source-locations.md)
