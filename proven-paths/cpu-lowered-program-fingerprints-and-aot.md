---
id: PP-cpu-lowered-program-fingerprints-and-aot
title: Lower every production program for TPU on a CPU host (AOT against a topology description), fingerprint it, and use program identity to prove refactors device-identical
projects: [glm-5.x]
tags: [layer:compiler, layer:evaluation, hw:cpu, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:xla]
last-verified: 2026-10-23 on v5e 2x2 / 4x4 / 8x2 and v6e 2x4 / 8x1, plus CPU AOT for v4 2x4x4 (jax 0.10.1)
---

# CPU-lowered TPU program fingerprints and AOT compile

## When to use
Refactoring an engine without TPU time, catching shape/dtype/sharding errors before a pod run, or checking HBM
admission (`memory_analysis()`) off-pod. Also a cheap regression gate: CPU tests miss device faults (41 % of 156
device-reaching mutants).

## Recipe
- Lower each production program for the TPU topology on a CPU host, strip locations, normalize, digest
  ([private notes: glm-5.x]; normalizer `multihost/hlotext.py` in the study artifact).
- Record the programs the production build compiles, not the ones a test lowers.
- Forced-32 abstract trace from the real inventory before a full-model TPU compile: catches Python, shape, dtype and
  sharding errors in ~2 min with no payload I/O.
- Add jaxpr-census property tests (36 s, 1.15 GB RSS) for faults that change the lowered program.

## Numbers
| metric | value | label | hardware / date | evidence |
|---|---|---|---|---|
| Refactor proven device-identical | 9/9 programs, 1,062/1,062 Pallas kernels; 17/17 identical token streams on TPU | reported | v4-64, 2026-09 | [private notes: glm-5.x] |
| Behaviour-preserving transforms | 0 of 115 changed any output bit (v5e 2x2, v6e 2x4/8x1) | measured (by the study) | 2026-10-18 | [private notes: glm-5.x] (log entry) |
| CPU AOT vs real 16-chip v5e slice | StableHLO 98/98; `memory_analysis()` 98/98 equal; after normalization 98/98 HLO equal | measured (by the study) | 2026-10-17 | [private notes: glm-5.x] (log entry) |
| v4 2x4x4 AOT on a v5e host's CPUs | 98/98 compiled, ~8 min per run, byte-identical across fresh processes | measured (by the study) | 2026-10 | `ergo-private/notes/k2-glm-research.md` §2 (log entry) |
| Census tests | CPU-missed device faults 41.0 % -> 25.6 %; of 94 program-changing faults only 3 escape | measured (by the study) | 2026-10 | same (log entry) |
| HLO proof code with indexed compiler structures | 163.6 -> 25.9 s per offline replay | reported | 2026-09 | `docs/greenfield/GATE_D_LESSONS.md` ([private notes: glm-5.x], research archive of 2026-09-22) |

## Pitfalls
- A CPU-only AOT compile loads libtpu and takes `/tmp/libtpu_lockfile`: the next TPU job then failed at backend init.
  Check the lockfile too, or use `ALLOW_MULTIPLE_LIBTPU_LOAD=1` deliberately.
- JAX's own cache key changes on harmless refactors (Pallas bodies serialize source line numbers): do not use it as identity.
- Reduced layouts (8x1, 4x1) are never output-identical to production and hide collective-axis faults; compare only within
  one layout.
- Program identity does not show numerical equivalence across different programs (CPU-bitwise fused reductions changed TPU tokens).

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (fingerprints row, abstract trace row, HLO proof row)
- `ergo-private/notes/k2-glm-research.md` §2-3; `ergo-private/notes/k1-glm-main.md` §A6, §C1, §C5
