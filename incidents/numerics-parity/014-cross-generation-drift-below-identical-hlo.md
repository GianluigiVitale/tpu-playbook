---
id: INC-num-2026-10-12-cross-generation-drift-below-identical-hlo
title: Same weights, same optimized HLO, bit-identical standalone dots, yet v4 and v5e logits matched at only 2 of 177,916 positions
date: 2026-10-11..2026-10-12 / 2026-10-12 (localized; mitigated by pinning)
project: mxu-numerics
tags: [symptom:drift, symptom:parity-mismatch, layer:compiler, layer:model-math, hw:v4, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:libtpu, stack:vllm]
status: mitigated
---

# Cross-generation drift lives in row sums and transcendentals, below the HLO

## Context
mxu-numerics XGEN-PIN / XGEN-ABL / NORMDIFF / PINSERVE experiments: pure-JAX Llama-3.1-8B and vLLM-TPU serving, v4 / v5e /
v6e, jax 0.11.0, libtpu 0.0.44 (stack lock 2026-10-08), pre-registered.

## Symptom
- v4 and v5e have bit-identical standalone dots, but under XLA defaults their model logits were identical at only 2 of
  177,916 positions; 535-612 flips per pair below the full-pin rung, 92-95 % at exact ties [measured there].
- PINSERVE: matmul-only pinning still left 194/256 prompts different v5e vs v6e; matmul+norm+act+rope 196/256.
- Optimized HLO of the rsqrt/exp/divide/f32-reduce computations was identical on v4 and v5e.

## Root cause
All 840 first divergences at the unpinned rung were at RMSNorm or softmax, none at a pinned matmul. The v4-v5e difference
is in the f32 row sums of RMSNorm/softmax and native transcendentals, lowered differently below the HLO. Native exp max
error 83.4 ulp on v4/v5e (63.1 on v6e). v6e additionally differs in the matmul cross-pass order (256-lane chunks vs
sequential 128-lane fold on v4 = v5e).

## How it was attacked
- What worked: a pinning ladder on the same rows (L0 all-XLA -> pinned linears -> + lm_head -> + QK/PV -> + explicit bf16
  roundings and host RoPE tables -> + fixed-order row sums and replacement exp/rsqrt/reciprocal), with a "hashed"
  executable per rung (per-op checksums) so the first differing checksum names op and layer; ablations L4s / L4t / L4n.
- Dead ends: libtpu flags (MECH-14, e.g. `xla_tpu_enable_dot_strength_reduction=false`) did not change the M >= 8 order;
  "identical HLO => identical bits".

## Fix
Not needed for serving; for bitwise cross-generation identity: fixed-order sums (enough for v4/v5e), plus order-pinned
Pallas matmuls and replacement transcendentals for v6e (L4b: identical logits at 177,916/177,916 on every pair).
Cost of pinning: v6e 2.30x XLA at compute-bound shapes, v4 2.83x device time [measured there].

## Cost
unknown (a multi-week research study; the finding is its result).

## Generalizable rule
Identical HLO is not proof of identical bits. Expect cross-generation (and CPU-vs-TPU) mismatch first in RMSNorm /
softmax row sums and exp/rsqrt, not in the GEMM; make tolerances ulp-aware there and localize with per-op checksums
before touching a kernel.

## Evidence
- [private notes: mxu-numerics] 2026-10-12 entries (~L272-289 XGEN-ABL, ~L340-386 NORMDIFF, L644-650)
- [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/mxu.md` P5, P7, "Dead ends" (MECH-14); `ergo-private/notes/k5-mxu.md` §1.3; [private notes: shared-pod infra] §2(b); `ergo-private/notes/h3-mxu-misc.md` A.5
- Related: [006](006-cpu-reference-is-not-a-tpu-bitwise-oracle.md), [003](003-matmul-precision-default-is-bf16-highest-not-portable.md), [kernels 015](../kernels-pallas-mosaic/015-mosaic-k256-dot-split-changes-accumulation-order.md)
