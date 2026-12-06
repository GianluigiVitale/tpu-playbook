---
id: PP-lane-table-rope-roll
title: Interleaved RoPE with lane tables and rolls (no minor-dim-2 arrays) — bitwise, -0.6 ms at b6 and -0.8 ms at b16 on v4-64
projects: [amazon-ergo]
tags: [layer:model-math, layer:compiler, hw:v4-64, stack:jax, stack:xla]
last-verified: 2026-12-04 on v4-64, jax 0.11.2, libtpu 0.0.48.1 (Ergo 1.1T, rs1 placement, glue bundle on)
---

# Lane-table RoPE (`rope_roll`)

## When to use
Interleaved (pairwise) RoPE written as `reshape(.., D/2, 2)` + `stack`: arrays with minor dim 2 are padded and
relaid out on TPU ([xla-012](../incidents/compiler-xla-compile/012-narrow-minor-dim-relayout-copies.md)). Pays most where many rows run per step
(b6 = the DSpark verify geometry b*(K+1) at K5 b1; b16). Flat at b1.

## Recipe
- Precompute per-step lane tables C, S of shape [T, D] (row take as before + a constant lane take:
  C[t, l] = cos[p_t, l // 2]).
- `xn = roll(x, -1)`; `y = where(even_lane, x*C - xn*S, roll(x*S + xn*C, +1))`.
- Bitwise vs the reshape form needs care: keep four distinct single-use products and the reshape form's operand
  order (XLA:CPU let LLVM contract a shared `x*C` into FMA -> 1-ulp diffs).
- Gate with a standalone probe on the run's backend (optimized HLO has no dot/convolution, bitwise f32 and bf16 at every
  bucket) AND in-program variant_parity (b1 + b16, greedy + sampled), AND a separate spec-path parity before the spec
  path uses it.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| ops with minor dim 2 (4-layer CPU lowering) | 42 -> 30 | measured (CPU lowering) | 2026-12-04 | `notes/glue2-handover.md` "Copy evidence" |
| decode b1 / b6 / b16 slope | 18.555 -> 18.506 / 31.086 -> 30.439 (-0.57 ms) / 47.119 -> 46.340 ms (-0.79 ms) | measured | v4-64, 2026-12-04 | rr1-20261204-074857 |
| plain-decode parity | variant_parity PASS, b1 + b16 bitwise (also alone: vprr-20261204-053639) | measured | same | rr1, vprr |
| spec-path parity | 16 spec cases (K4 + K5) bitwise incl. verify logits of every round, on bundle (rr2) and on the pinned old path (rr3) | measured | same | rr2-20261204-080318, rr3-20261204-091250 |

## Pitfalls
- Its glue2 partner `router_onehot` broke b16 bitwise parity in-program while the standalone probes were clean:
  [dead end](../dead-ends/router-onehot-select-at-b16.md). Test flags one at a time when a combined variant fails.
- A pin on one code path needs its own parity on the base that path actually runs (rr2 was on the bundle; spec launches
  ran the pinned old path, so rr3 was required before the spec pin on rope_roll was removed).

## Evidence
- `ergo-private/notes/glue2-handover.md` (change, rope_roll-only pre-registration, default flip);
  `notes/r1-tpu-results.md` rows glue2, vprr/vpro, rr1, rr2, rr3
- `ergo-private` (private history 11b76e4) (default ON), ef7447f (golden HLO re-recorded), 75e3d8f (spec rope pin removed)
