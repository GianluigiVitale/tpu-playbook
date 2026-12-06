---
id: INC-xla-2026-10-18-cache-key-hashes-pallas-source-locations
title: Harmless refactors (moved lines, other checkout path) change JAX cache keys and program hashes
date: 2026-10-18 / open (cache key fixed upstream in JAX 0.11.0; own program hashes need location-free lowering)
project: glm-5.x
tags: [symptom:recompile, symptom:slow, layer:compiler, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:pallas, stack:mosaic, stack:xla]
status: mitigated
---

# Harmless refactors (moved lines, other checkout path) change JAX cache keys and program hashes

## Context
GLM-5.x native JAX/Pallas engine (`glm_tpu`), JAX/jaxlib 0.10.1, program-identity ("lowerprint") study in Oct 2026:
41 behavior-preserving production refactors of the engine, plus artifact reproduction on other hosts/paths.

## Symptom
- JAX's compilation-cache key changed on 9 of 41 harmless refactors (blank lines, moved code) [measured], i.e.
  spurious cache misses and cold recompiles (~20 min cold start class for this engine [reported]).
- Same code at a different absolute path gives different TPU program text/hashes on exactly the Pallas programs
  (log entry); an artifact re-run failed 4 dump checks because HLO and Mosaic text embed the checkout path.
- A jax patch release changed kernel serialization in 18 of 98 program records.

## Root cause
JAX strips locations from the StableHLO module but not from the opaque Mosaic kernel body; Pallas serializes source
line numbers and the absolute source path into the payload, and `cache_key.py` kept Mosaic debug info. Mosaic bodies are
also serialized at a version that depends on the environment (11 when lowered on a CPU-only host vs 13 with `libtpu`
loaded, log entry; 9 under jax 0.10.0), so raw digests change with a jax upgrade or a different lowering host. Confirmed by ablation: location-free lowering (normalization N1) alone explains all 9 alarms (log entry).
Fixed upstream in JAX 0.11.0 (jax-ml/jax PR 35699, rolled forward as PR 39033).

## How it was attacked
- What worked: a location-free lowering and digest (`tools/equivalence`), mutation self-test of the normalizer
  (23 cases), per-refactor comparison of JAX's cache key vs program identity.
- Dead ends: none recorded.

## Fix
- Program fingerprints computed with locations stripped (`jax_include_full_tracebacks_in_locations=False`,
  `source_info_to_location -> Location.unknown()`, Mosaic bodies decoded and hashed location-free) in
  [private notes: glm-5.x].
- On JAX >= 0.11.0 the persistent cache is no longer invalidated by line moves; own all-host graph hashes still need
  location-free lowering or one identical import path on every host (e.g. a sha-named staging dir).
- Re-warm caches and re-record goldens after any jax pin change.

## Cost
Spurious cold recompiles (~20 min class per engine start) [estimate from reported cold start]; 4 false FAILs in an
artifact reproduction run [reported].

## Generalizable rule
Before 0.11.0, expect JAX cache-key drift from harmless Pallas refactors. For your own program hashes, strip locations,
decode Mosaic bodies, import from one fixed path on all hosts, and re-baseline after every jax upgrade.

## Evidence
- [private notes: glm-5.x] (cache-key fix upstream since 0.11.0)
- [private notes: glm-5.x decision log] (2026-10-18); log entry (absolute path, per h1 §36); log entry (jax 0.10.2:
  18 of 98 records change, kernel serialization only); log entry (serialization version 11 CPU host vs 13 with libtpu)
- [private notes: glm-5.x]
- `notes/playbook-src/glm.md` §38; `notes/k1-glm-main.md` §A6, §C4; `notes/k2-glm-research.md` §2, §8 item 10;
  `notes/k6-ops.md` §5 item 10; `notes/h1-glm-family.md` item 36; `notes/playbook-src/mxu.md` §32(a); `notes/LESSONS.md` 8.32
- Related: [003](003-compile-cache-dir-key-hygiene.md), [024](024-lowering-records-miss-production-programs.md)
