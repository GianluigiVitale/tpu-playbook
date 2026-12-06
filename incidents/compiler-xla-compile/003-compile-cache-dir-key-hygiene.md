---
id: INC-xla-2026-10-03-compile-cache-dir-key-hygiene
title: Compile cache never reused (log lines in the key) or silently reused across flag profiles (quality loss)
date: unknown (earlier local v4 project, before 2026-10-03) / 2026-10-03
project: qwen3.8-27b, other
tags: [symptom:recompile, symptom:slow, symptom:wrong-output, symptom:silent-failure, layer:compiler, layer:launcher, hw:v4, stack:xla, stack:vllm, stack:tpu-inference]
status: fixed
---

# Compile cache never reused (log lines in the key) or silently reused across flag profiles (quality loss)

## Context
Launchers that key the vLLM-TPU XLA compile-cache directory by a config hash.
- Qwen3.8-27B: `scripts/serve_v4.sh` on a v4-8 host, vllm-tpu 0.30.0 + `q38` overlay; cache dir keyed by
  patch-set hash and env knobs (2026-10-03).
- Earlier local v4 project (Gemma serving through vLLM): a vLLM compile cache mounted from a local model dir (date
  unknown).

## Symptom
- Qwen: every server start recompiled (cold start ~18 min, mostly compile [measured, `docs/STATUS.md`, `docs/ANALYSIS.md` E3];
  playbook-src gives ~12-18 min).
- The earlier Gemma v4 project: a host served with a cache built under a different flag profile lost 12.3 points on its quality metric, with no error.

## Root cause
- Qwen: PATCHSET was parsed from the stdout of a Python process that imported `tpu_inference`; the import logs to
  stdout, so log lines (with timestamps) leaked into PATCHSET and hence into the cache hash, and the key changed every
  start. Stated in the fix's code comment ([private commit]: "locate the package without importing it"); on the main line
  [private commit] filtered a `TI_DIR=`-prefixed line and [private commit] added a guard refusing a PATCHSET that is not 12 hex chars.
- The earlier Gemma v4 project: one cache dir shared across serving-flag profiles; programs compiled under another profile were reused.
  Which flags were missing from the cache key is unknown.

## How it was attacked
- What worked: compute the key without importing; hash every compile-affecting env knob.
- Dead ends: unknown.

## Fix
`serve_v4.sh` L127-135 at HEAD [private commit] (L84-91 at [private commit]): cache dir = sha256(versions + patchset + server args + MIN_TOKEN_BUCKET + GDN tiles + every
compile-affecting env when set: `LIBTPU_INIT_ARGS`, `RPA_V3_*_BLOCK_SIZES`, requantize patterns, `ROPE_CACHE_ROW_MAJOR`,
...). Knobs join the hash only when set, so old keys stay valid. The profiler hook is added after hashing because it
does not change programs ([private commits]). The earlier Gemma v4 project: one cache dir per serving-config hash.

## Cost
Qwen: a full cold compile (~18 min) per start until fixed [reported]. The earlier Gemma v4 project: -12.3 quality-metric points on one host [reported].

## Generalizable rule
Key the compile-cache dir on a clean hash of (versions + patch bytes + server args + every compile-affecting env/flag).
Never let free-form output into the key, never share a cache dir across flag profiles, and refuse on manifest mismatch.

## Evidence
- [private notes: Qwen3.8-27B] (commit "fix PATCHSET (log lines leaked into cache hash)"),
  [private commit] (fix comment: import logs leaked into PATCHSET), [private commits]; `scripts/serve_v4.sh` L127-135 (HEAD [private commit])
- [private notes: Qwen3.8-27B] item 8; `docs/ANALYSIS.md` hazard 11
- `notes/playbook-src/qwen.md` B12; `notes/k4-qwen.md` §1d item 5, §1e; `notes/h2-moe-qwen.md` §1.3
- Related: [002](002-persistent-cache-zero-hits-on-followers.md), [004](004-cache-key-hashes-pallas-source-locations.md),
  [006](006-hlo-dump-missing-backbone-cache-on.md)
