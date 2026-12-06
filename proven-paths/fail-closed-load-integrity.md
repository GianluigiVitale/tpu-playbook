---
id: PP-fail-closed-load-integrity
title: Fail-closed load integrity - per-leaf checksums of loaded device state against a golden manifest, and "every parameter loaded" checks
projects: [glm-5.x, deepseek-v4.1]
tags: [layer:loader, layer:serving, hw:v4-64, stack:jax, stack:tpu-inference]
last-verified: 2026-07-23 on v4-64 (GLM-5.2, vLLM/tpu-inference fork)
---

# Fail-closed load integrity

## When to use
Any engine where a loader bug, a stale worker or a racy host-to-device copy can corrupt weights without an error. GLM's
"engine lottery" (a loader silently zeroed half of a fused FP8-dequantized tensor on some launches) looked like a
quality problem for days.

## Recipe
- After load, compute per-leaf uint32 sums of device state on every rank; compare against a golden manifest built by
  majority-of-3 engines plus an offline ground truth computed from the checkpoint bytes.
- Refuse to serve on mismatch (a "manifest refusal"), and repair from the source.
- Serving load must also check that every parameter was loaded (V4.1 serving did not, incident 41 in deepseek).
- Run a determinism pair before long campaigns ([determinism pair](determinism-pair-and-offline-dumps.md)).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Catches | 2-for-2, 0 false positives | reported | v4-64, 2026-07-23 | [private notes: glm-5.x] |
| Stale-worker recurrence (w6 on an old commit) | refused at init in ~75 s per draw, by the companion code-fingerprint guard (not the checksum manifest) | reported | same | RESEARCH_LOG 2026-07-23 23:15 ([private notes: glm-5.x]); 2-for-2 catches in entry 2026-07-23 15:50 |
| Sparse 128K gate run behind the refusal | 77/77, zero misses (runs 293-314) | reported | v4-64, 2026-07-25 | [private notes: glm-5.x] |

## Pitfalls
- A guard's false positive was believed for four hours (GLM incident 11): give the guard a positive and negative control.
- Fixes were "tested" all night on stale worker code (GLM incident 7): record commit + dirty flag per host per run.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (fail-closed load integrity); incidents 1, 2, 7, 11
- `docs/17-engine-lottery-postmortem.md` ([private notes: glm-5.x])
