---
id: INC-proc-2026-07-23-fail-open-gates
title: Gates and judges passed with zero comparisons, empty results or invalid content
date: 2026-07-23 (first seen, GLM gate4) / 2026-10-26 (DSV4.1 gates fixed); recurred in several projects
project: glm-5.x, deepseek-v4.1, mxu-numerics, other (co-tenant project, study-a)
tags: [symptom:silent-failure, symptom:wrong-output, layer:evaluation, hw:v4-64, hw:v6e, stack:jax, stack:vllm, stack:tpu-inference]
status: fixed
---

# Gates and judges passed with zero comparisons, empty results or invalid content

## Context
Correctness gates, serving-arm completion checks and resume scripts in four projects, all mostly written by agents.
Each had been treated as evidence until an audit or review looked inside it.

## Symptom
| Where, when | What passed that should not have |
|---|---|
| GLM gate4, 2026-07-23 (v4-64) | A depth whose engine was refused produced 0 needles and was counted "0/11 correct, 0 miss, done". The health probe ran in a separate driver process and never checked the serving engine, which explains why gate3 died after a healthy probe. |
| GLM gate waiters | Stale success tokens from an earlier run triggered a gate, because waiters did not check mtime (`h2-moe-qwen.md` §1.9). |
| GLM fused-reduction candidate, 2026-09-19 | All-zero tokens while the metadata health flag stayed true (`LESSONS.md` #76). |
| mxu-numerics SERV-01 R3/R4, v6e, 2026-10-08/09 | R3: 464 `abort` finish reasons and 456 empty outputs (load 244.6 s vs 91.9 s for R1); R4: 196 aborts, 195 empty. Both got DONE markers, because `run_serv01.sh is_complete` counted rows. |
| mxu-numerics resume scripts, 2026-10-10 | A recorded FAIL gate could count as pass; `vm_bringup push()` returned 0 on failure, so `mark_done` ran anyway. |
| mxu-numerics analysis scripts | `threshold_invariance.py` always printed "OPERATING-POINT INVARIANT"; `probe_batch_order.py` printed "same lever (probe-confirmed)"; a smoke test asserted a withdrawn phrase, so "fixing" the test would revert a correction. |
| DSV4.1 audit, 2026-10-26 (v4, 24 chips) | [private notes: deepseek-v4-port] reported all_ok with 0 comparisons; `compare.py` printed ALL_EQUAL with scenarios missing; attn/MTP gates dropped comparisons whose reference keys were missing, so a mutated result went from 992 to 787 comparisons and still PASSed; a gmm test tolerance was about 6 orders of magnitude looser than the actual error; judges exited 0 on FAIL and on wrong prompts. |
| co-tenant project audit | "PASS often means it ran"; gates had no numeric bar written before the run. |
| study-a, 2026-05 | The GPU runner wrote flat JSON that ingestion silently dropped; a schema gate was then required before any TPU run. |

What it looked like each time: a green gate.

## Root cause
Gates computed their verdict from existence, row count or exit status instead of from content checked against an
expected count. Missing or empty data counted as pass. No known-bad input had ever been run through the gate.
Confirmed by audits that mutated inputs (DSV4.1) and by reading arm contents (mxu-numerics).

## How it was attacked
- What worked: independent audits (DSV4.1 AUDIT, 38 items; mxu-numerics adversarial review of the resume scripts) and
  mutation tests: in the DSV4.1 per-op harness a 2e-5 mutant FAILs 2495/2495.
- Dead ends: none recorded. The holes were found by review, not by symptoms.

## Fix
- DSV4.1 [private notes: deepseek-v4-port]: `n_compared > 0`, fail on missing cases or None, check the expected count; rc 1 =
  FAIL, rc 2 = INVALID.
- mxu-numerics: an arm is done only with a clean `meta.json` (0 aborts, 0 empty outputs), enforced in `lane_done.py`;
  arms rerun (`80ffcdd`); partial outputs moved to `_stale/`, never deleted. Resume-script fixes in `0381c15`.
- GLM: per-depth retry (0 needle lines means relaunch, up to 4 attempts, never counted, `39634939`); the serving
  engine verifies itself at load; a refused draw is a protection event, not a stage failure (`74ed4ba5`).

## Cost
mxu-numerics: two serving arms rerun [reported]. GLM: gate3/gate4 runs lost [reported]; hours unknown. DSV4.1: found before
publication; cost unknown.

## Generalizable rule
Every gate fails closed: assert the compared count equals the expected count, treat empty or missing data as INVALID,
check content (finish reasons, empty outputs, finite values, token sanity), run the health check in the process that
serves, and push one known-bad mutant through every gate before trusting it.

## Evidence
- `glm-tpu` @ `39634939`, `74ed4ba5`; `ergo-private/notes/playbook-src/glm.md` §20
- [private notes: deepseek-v4-port] (on a private branch); [private notes: deepseek-v4-port] items 17-19, 33, 34, 38; `ergo-private/notes/playbook-src/deepseek.md` §39; `ergo-private/notes/k3-deepseek.md` §3 item 16
- [private notes: mxu-numerics] 2026-10-10 "Finding about instance A's committed arms"; [private notes: mxu-numerics] §6 items 3-5, 10; `ergo-private/notes/k5-mxu.md` §3 items 1, 8
- [private notes: co-tenant project]; [private notes: study-a]; [private notes: shared-pod infra], §3
- Related: [007](007-tests-that-cannot-fail.md), [015](015-fix-on-unexecuted-code-path.md), [../../checklists/parity-gates.md](../../checklists/parity-gates.md)
