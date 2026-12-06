---
id: INC-ker-2026-10-25-wrong-results-256-tiles
title: Plain bf16 Pallas matmul on v4 returns 10-97% wrong outputs for some 256-wide tiles (order-dependent, unresolved)
date: 2026-10-25 / open
project: deepseek-v4.1
tags: [symptom:wrong-output, symptom:silent-failure, layer:kernel, layer:compiler, hw:v4, stack:pallas, stack:mosaic, stack:libtpu]
status: mitigated
---

# Pallas on v4 returns wrong values for some 256-wide tiles

## Context
DeepSeek-V4.1-Flash port, P0 expert-kernel microbenchmark on one v4 chip (worker w4, `TPU_VISIBLE_DEVICES=0`),
2026-10-25. Stacks: jax/jaxlib 0.11.2 + libtpu 0.0.48 (tpu-inference v0.32.0 pins) and, for cross-check, jax 0.11.0 +
libtpu 0.0.44. Kernel: a plain bf16 tiled matmul written for the benchmark (E=8, m=64).

## Symptom
At bk=bn=256 (or bk=256, bn=512) 10-97 % of outputs were wrong; K=5120/N=2304 at 256/256 gave 97 % wrong [measured].
Deterministic within a process, but which shape fails depends on compile order: K=2304/N=5120 at 256/256 was correct
in repro 1 and 97 % wrong in repro 2. Also wrong with all grid dims "arbitrary" (so not megacore). Tiles of 512 or more
were always correct. The first report also said "NaN"; the review found 0 NaN rows in the JSONs (UNVERIFIED claim).

## Root cause
Unknown. Suspected Pallas/Mosaic/libtpu bug on v4, present on both jax 0.11.0/libtpu 0.0.44 and jax 0.11.2/libtpu
0.0.48. Whether it was reported upstream: unknown.

## How it was attacked
- What worked: a bit-exact identity check (x = I so out == W, all K rows) run before every timed config exposed it;
  standalone repros `nan_repro.py`, `nan_repro2.py` on both venvs; review re-checked the claims.
- Dead ends: megacore as the cause (all-"arbitrary" grid still fails).

## Fix
Mitigation only: every packing tile >= 512, and an identity gate per tile config before use. The later `gmm_fp4` kernel
passed the gate on 69/69 compiled configs (9 more failed to compile on VMEM, not wrong results) [reported].

## Cost
Unknown; it shaped the DSV4.1 kernel design (tile floor 512, gate per config).

## Generalizable rule
On v4, never trust a new Pallas kernel or tile config without a bit-exact identity check on TPU, run in the same process
order as production. Prefer tiles >= 512 for packed/bf16 matmuls until this is understood.

## Evidence
- [private notes: deepseek-v4-port] "Open problems" 1 (private commit, 2026-10-25);
  [private notes: deepseek-v4-port] (order dependence, NaN claim UNVERIFIED); [private notes: deepseek-v4-port] (69/69 identity)
- Repros: [private notes: deepseek-v4-port]
- `ergo-private/notes/playbook-src/deepseek.md` §29; `notes/u2-other-repos.md` §3; `notes/LESSONS.md` §2 item 2
- Related: [015 Mosaic K=256 split](015-mosaic-k256-dot-split-changes-accumulation-order.md),
  [case study deepseek-v4.1](../../case-studies/deepseek-v4.1.md)
