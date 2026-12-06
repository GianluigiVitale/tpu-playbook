---
id: INC-num-2026-10-11-logit-head-dtype-creates-or-removes-ties
title: Logit dtype differed between compared arms - a bf16 head quantised logprobs to 1/8-logit steps with exact ties; unrounded Pallas logits had zero ties
date: 2026-10-11 (mxu-numerics ORDER-ISO) / 2026-10-26 (deepseek-v4.1 head fixed)
project: deepseek-v4.1, mxu-numerics
tags: [symptom:parity-mismatch, symptom:drift, layer:sampler, layer:evaluation, hw:v4-64, hw:v6e, stack:vllm, stack:tpu-inference, stack:pallas]
status: fixed
---

# Logit dtype mismatch between arms changes tie and flip statistics

## Context
- DSV4.1 serving on 24 v4 chips via the vLLM runner (tpu-inference fork), compared against the official fp32 head.
- mxu-numerics ORDER-ISO pre-registered experiment ([private notes: mxu-numerics], one v6e chip, pure-JAX Llama).

## Symptom
- DSV4.1: logprobs came in 1/8-logit steps with exact ties between top candidates.
- mxu: H1 ("pinned order changes the next token more than the null") met the 1.25 threshold but gate G2 failed; Pallas
  arms had 0 exact ties in 177,916 positions, flip rate 50 % vs 23 % in the null.

## Root cause
- DSV4.1: the vLLM head computed bf16 logits; the official head is fp32 (bf16 x bf16 GEMM with fp32 output).
- mxu: the Pallas arms' logits were never bf16-rounded, unlike every XLA arm, so they broke every exact tie; that
  explains the H1 excess without any order effect.

## How it was attacked
- What worked: count exact ties per arm; XG detector (if a program claims bf16 logits, the low 16 bits of the f32 pattern
  of both top-2 logits must be 0); matched rounding in XGEN-PIN (agreement 16,550 = 16,550 unchanged).
- Dead ends: reading the flip-rate excess as an order effect (withdrawn).

## Fix
DSV4.1: `compute_logits = x.float() @ W.float()` behind `DSV41_LOGITS_FP32`. mxu: force matched output rounding in every
arm; H1 reading withdrawn.

## Cost
mxu: the order-effect reading of a pre-registered result (ORDER-ISO H1) withdrawn and replaced in the paper by the XGEN-PIN section [reported]; DSV4.1 unknown.

## Generalizable rule
Match the logit dtype and rounding of every compared arm to the reference (usually an fp32 head), and check exact-tie
rates before interpreting token-flip rates.

## Evidence
- [private notes: deepseek-v4-port] §2 (fork fix); `ergo-private/notes/k3-deepseek.md` §1.6
- [private notes: mxu-numerics] 2026-10-11 night Item 3 (~L745) and 2026-10-12 XGEN-PIN verifier entry; [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/mxu.md` §30; `ergo-private/notes/k5-mxu.md` §1.3 (gate XG); `ergo-private/notes/LESSONS.md` §8 item 18
- Related: [../kernels-pallas-mosaic/014-xla-elides-bf16-rounding-of-pallas-output.md](../kernels-pallas-mosaic/014-xla-elides-bf16-rounding-of-pallas-output.md) (the mxu Pallas-arm occurrence), [../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md](../compiler-xla-compile/007-excess-precision-drops-astype-rounding.md), [proc 015](../process-agents-evaluation/015-fix-on-unexecuted-code-path.md)
