---
id: INC-serve-2026-07-23-done-markers-on-aborted-empty-arms
title: Serving runs with hundreds of aborted/empty outputs (or zero results) were marked DONE because only row counts were checked
date: 2026-07-23 / 2026-10-10
project: mxu-numerics, glm-5.x
tags: [symptom:silent-failure, symptom:data-loss, layer:serving, layer:evaluation, hw:v6e, hw:v4-64, stack:vllm, stack:jax]
status: fixed
---

# DONE markers on invalid serving runs

## Context
- mxu-numerics SERV-01 on spot v6e, vllm-tpu 0.31.0, instance A's arms R3 and R4, 2026-10-08/09; found
  2026-10-10.
- GLM-5.2 greenfield engine on the v4-64 pod, gate4 long-context needle orchestrator, 2026-07-23.

## Symptom
- mxu: R3 had 464 `abort` finish reasons and 456 empty outputs (load_s 244.6 vs 91.9 for R1); R4 had 196 aborts, 195 empty.
  Both still got DONE markers.
- GLM: a depth whose engine was refused produced 0 needles and was counted as "0/11 correct, 0 miss, done".

## Root cause
Completeness was judged by row counts (`run_serv01.sh is_complete`) or by the stage finishing, not by content. The mxu aborts
were probably caused by an unscoped EngineCore reaper killing the live engine ([mh-013](../multihost-launch-runtime/013-unscoped-kill-hit-wrong-process.md)), not proven.

## How it was attacked
- What worked: auditing committed arms' `meta.json` (finish reasons, empty outputs, load time) against a clean arm.
- Dead ends: none recorded.

## Fix
- mxu: an arm counts as done only with a clean `meta.json` (0 aborts, 0 empty outputs), enforced in
  `scripts/v6e_lane_done.py` / `lane_done.py` (`9c7e226` per source); invalid arms rerun (`80ffcdd`); partial outputs moved to
  `_stale/`, nothing deleted.
- GLM: per-depth retry loop (0 needle lines means relaunch, up to 4 attempts, never counted) (`39634939`).

## Cost
mxu: qwen-R1 lost plus R3/R4 rerun on another instance, about 3-4 TPU-h [reported].

## Generalizable rule
A completeness check validates content (finish reasons, empty outputs, error counts, n_compared > 0), not row counts. Empty
results are "no data", never pass or done.

## Evidence
- [private notes: mxu-numerics] 2026-10-10 "Finding about instance A's committed arms"
- `glm-tpu @ 39634939`
- `ergo-private/notes/playbook-src/mxu.md` §13, §2; `ergo-private/notes/playbook-src/glm.md` §20
- Related: [014](014-health-probe-not-on-serving-engine.md); fail-closed gates with zero comparisons:
  `ergo-private/notes/playbook-src/deepseek.md` §39 (process-agents-evaluation)
