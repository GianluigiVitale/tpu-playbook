---
id: PP-decode-glue-bundle-qdq-rowgather-onesort-slots
title: Replace decode glue (MXFP8 input qdq, MoE row gathers, sampler gathers, slot planning) with 4 small kernels/rewrites; -8 to -9 % per decode step on a collective-bound MoE
projects: [amazon-ergo]
tags: [layer:kernel, layer:sampler, layer:model-math, hw:v4-64, stack:pallas, stack:jax, stack:xla]
last-verified: 2026-12-04 on v4-64 (32 chips, mesh expert=8 x feature=4), jax 0.11.2, libtpu 0.0.48.1, Ergo 1.1T MXFP4
---

# Decode glue bundle: Pallas qdq, row-gather DMA, one-sort sampler, SMEM slot planner

## When to use
After the step breakdown ([step-breakdown-before-tuning](step-breakdown-before-tuning.md)) shows a large "glue"
share (Ergo diag2 xprof: glue 6.50 ms of ~21 ms at b1, 7.97 ms at b16 [measured, diag2-20261203-222302]) made of many
tiny XLA fusions and gathers per MoE layer. Each lever is small; they pay as a bundle. Not a fix for the collective floor.

## Recipe (each behind a runtime flag; flag false = old programs byte-identical, pinned by golden HLO hashes)
1. `mxfp8_input_kernel`: MXFP8 qdq of the routed up-GEMM input as ONE standalone Pallas kernel (same block-32 int32
   math as the fused epilogue, [mxfp8-fused-moe-epilogue](mxfp8-fused-moe-epilogue.md)) instead of ~20 XLA ops
   (XLA cost 1.01 / 2.71 ms per step at b1 / b16). Pad to Tp before the qdq (qdq(0) = +0).
2. `moe_row_gather`: the expert_norm take (XLA streamed the whole 8 MB table per layer) and the route gather written
   straight into the C2 psum payload by a scalar-prefetch row-DMA kernel (pure copies).
3. `sampler_one_sort`: one multi-operand stable `lax.sort((-vals, vals, ids))` instead of argsort + two
   `take_along_axis` gathers (~0.53 ms/step at b16). Same key/comparator/stability -> bitwise.
4. `plan_slots_kernel`: the decode MoE slot metadata (~5 tiny fusions per layer, ~0.39 ms/step b1) as one Pallas SMEM
   scalar kernel; static cap `plan_slots_kernel_max_routes` 128 (serial loops; above it the XLA planner is kept).
- Prove each bitwise on CPU (interpret), then one pre-registered pod A/B of the four as one unit (decode_bench
  b1/b6/b16 A/A arms + variant_parity), then flip defaults and re-record golden HLO + rounding pins.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| decode b1 | 20.90 -> 18.93 ms/step (-9.4 %, 52.8 tok/s) | measured | v4-64, 2026-12-04, identity placement | glue3np-20261204-015533 |
| decode b6 / b16 | 33.56 -> 31.67 / 52.69 -> 48.23 ms/step (-8.5 % at b16) | measured | same | same |
| replication | glue-r1 and glue2np within 0.2 % (both FAIL on quality bars only: trace size, co-tenant loadavg) | measured | same day | glue-20261204-010951-r1, glue2np-20261204-013957 |
| collectives | all_reduce census 138 == production at b1/b6/b16 | measured | same | glue3np |
| production (bundle + rs1 placement) | b1 18.53 ms (54.0 tok/s), b16 47.32 ms (338 tok/s) | measured | 2026-12-04 | glue2-20261204-050115 arms v0/v1 |
| certification | plain decode b1/b16 vs CPU fp32 oracle: decode_parity PASS (held-out prompts) | measured | 2026-12-04 | hop-20261204-110505 |

## Pitfalls
- **Certified against the oracle, not bitwise vs the old path.** variant_parity was bitwise under identity placement
  and at b1, but under the rs1 expert placement at b16 the production program differs from the old path in 8-12 of 16
  lanes (svp-20261204-061009). Cause is a compile effect, location undetermined:
  [num-022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md).
- Spec path not covered by plain-decode parity: spec launches pin the four flags false until a spec-path variant parity
  passes ([pre-registration page](pre-registration-and-numbers-ledger.md), "Per-path adoption pin"). Cost of the pin:
  2k K5 98.9 -> 92.8 tok/s (specv2 vs specv2old). Pin lifted 2026-12-04 (svo/svos PASS); the spec default is now
  bundle + rope_roll: 101.8 / 78.4 tok/s at 2k / 32k (specrrb).
- Not timed by the GO run: prefill/score (the qdq kernel also runs there), spec verify, XLA-MoE fallback.
- Gate-run quality bars (profiler trace size, co-tenant loadavg) failed two otherwise clean runs; a FAIL status is not
  read as GO even when every speed clause holds (third clean run needed).

## Evidence
- `ergo-private/notes/r1-tpu-results.md` rows glue-r1, glue2np, glue3np, glue2, hop; `ergo_tpu/config.py`
  (flag comments) @ d77cd83; `notes/bundle-cfg-handover.md` "Outcome", "Measurement debt"
- Default flip: `ergo-private` (private history ce57c8c) (flags ON), 12e739f (golden HLO re-recorded); GO record 472d9d5
- Related: [lane-table-rope-roll](lane-table-rope-roll.md), [router-onehot-select-at-b16](../dead-ends/router-onehot-select-at-b16.md),
  [gather-free-selection](gather-free-selection.md)
