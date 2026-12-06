---
id: DE-full-order-pinning-in-production
title: Bitwise cross-generation identity (order-pinned matmuls, fixed row sums, replacement transcendentals) as the production serving path
date: 2026-10-12..2026-10-13 (XGEN-ABL decode timing, PINSERVE)
projects: [mxu-numerics]
tags: [layer:model-math, layer:kernel, layer:serving, hw:v4, hw:v5e, hw:v6e, stack:pallas, stack:jax, stack:vllm]
verdict: dead (as a production default); kept as a debug / audit mode
---

# Full order pinning as the production path

## The idea
Pin every reduction order (Pallas matmuls with an explicit K order, `fixed_sum` row sums, `exp_fixed` / Newton
rsqrt and reciprocal, host RoPE tables, fixed-order all-reduce) so that v4, v5e and v6e produce identical logits and
text, and serve that way.

## What was tried
XGEN-PIN / XGEN-ABL ladders on pure-JAX Llama-3.1-8B (rung L4b = full pin) and PINSERVE inside vLLM-TPU, jax 0.11.0 /
libtpu 0.0.44, Oct 2026. The identity works: logits identical at 177,916 / 177,916 positions on all three generations,
greedy decode identical on 64/64 prompts x 128 tokens ([proven path](../proven-paths/pinned-order-deterministic-serving.md)).

## Why it failed (as a default)
Cost [measured there]:

| measure | v4 | v5e | v6e |
|---|---|---|---|
| decode step, L4b over L0 (median warmed steady state, batches 2..8) | **1.73x** | **1.54x** | **1.45x** |
| pinned forward (compute-bound shapes) | | | 2.33x |
| fixed-order elementwise package alone, 4096-token bucket | 7.69x | | |

The order itself is not what costs: at matched tiling the 128-lane order is free on 128-wide MXUs (v5e 0.999x
`XprofFiveDevRatioMedPinOneTwoEightNatTwoFiveSixBlock`; v4 matched-order device time 0.997x `RthreeCostFourMatchedMed`).
The overhead is the Pallas implementation vs XLA's dot (v5e device time 4.36x median at decode M <= 64,
`RthreeCostFiveImplDecodeMed`; v4 3.03x, `RthreeCostFourTotalDecodeMed`) and the slow replacement elementwise ops. And the gain is small for a correct engine: under XLA defaults cross-generation argmax flips are only
0.30-0.34 % of positions, 92-95 % of them at exact bf16 top-2 ties.

## Cost
The XGEN-ABL decode timing and PINSERVE stages of the study [reported].

## Revisit only if
Bitwise reproducibility across hardware is a hard product requirement (audits, regression oracles), or XLA gains a
deterministic-order mode at near-zero cost. Otherwise use near-tie-aware token gates against an fp32 oracle.

## Evidence
- [private notes: mxu-numerics]
  (`XablDecStepRatioFour` 1.735, `XablDecStepRatioFive` 1.539, `XablDecStepRatioSix` 1.452; 7.69x elementwise entry);
  [private notes: mxu-numerics] (2.33x forward; `XpinLowFlip*`);
  [private notes: mxu-numerics] (`RthreeCost*`, `XprofFive*` macros)
- [private notes: mxu-numerics reproduction evaluation] §1 item 7, §4 P-10(d)
- Note: some older pages quoted the per-generation ratios in reverse order (v4 1.45x, v6e 1.73x); the ledger above is
  authoritative (corrected 2026-12-02).
- Related: [libtpu-flags-to-change-mxu-order](libtpu-flags-to-change-mxu-order.md),
  [fit-reduction-order-to-xla-row-sums](fit-reduction-order-to-xla-row-sums.md),
  [zero-tolerance-bitwise-parity](zero-tolerance-bitwise-parity.md)
