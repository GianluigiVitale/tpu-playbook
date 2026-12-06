---
id: PP-determinism-pair-and-offline-dumps
title: Turn a "quality lottery" into a byte diff - determinism pairs of engines, banked dumps analysed offline, structural HLO diff instead of one-variable guessing
projects: [glm-5.x]
tags: [layer:model-math, layer:loader, layer:evaluation, hw:v4-64, stack:jax, stack:tpu-inference]
last-verified: 2026-07-23 on v4-64 (GLM-5.2, vLLM + tpu-inference fork)
---

# Determinism pair and offline analysis of banked dumps

## When to use
Quality that varies between launches, or a bug that shows on some engines and not others. TPU runs of one compiled
program are bit-deterministic (353 item runs + 72 control runs, 0 bits differ, v5e/v6e), so any between-launch
difference is a real difference in program or state.

## Recipe
- Determinism pair: two engines, same inputs; compare selections and per-leaf state sums bitwise before long campaigns.
- Bank dumps to GCS (exact paths, with sha) and analyse offline on CPU; replay only the disputed op on TPU.
- Evidence ladder for numerics: localize the first failing tensor boundary, capture the smallest tensor, recompute offline,
  replay the op on TPU. Switch from manual one-variable guessing to a structural (live-SSA) HLO diff after a timebox.
- Instrumented runs are different executables: compare their fingerprint and tokens with the plain run
  ([dead end](../dead-ends/observing-the-production-program.md)).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| GLM engine lottery root cause | found almost entirely on banked artifacts: loader zeroed half of a fused FP8-dequantized tensor | reported | 2026-07 | `docs/17-engine-lottery-postmortem.md` §4.4, §6(c) ([private notes: glm-5.x]) |
| TPU run-to-run determinism of one program | 0 bits differ across runs, attempts, hosts (v5e 2x2, v6e 2x4/8x1) | measured (by the study) | 2026-10-18 | [private notes: glm-5.x] (log entry) |
| Two lottery "fixes" built downstream | null: 1,930 (one-hot gather) and 2,030 (un-donate) vs 1,925 divergent keys of 2,310 | reported | 2026-07-21/22 | [private notes: glm-5.x] (one-hot null), `fe56c9bf` (un-donate null) |

## Pitfalls
- Fixes built downstream of the entry point (on a sibling prior) are nulls; find the first wrong bytes.
- An ad-hoc comparator claimed "bitwise identical" and had to be retracted (GLM incident 10): use the shared, tested tool.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (determinism pair, banking dumps); incidents 1, 10, 27
- `ergo-private/notes/k2-glm-research.md` §2
