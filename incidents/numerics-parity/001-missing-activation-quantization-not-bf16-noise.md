---
id: INC-num-2026-10-26-missing-activation-quantization-not-bf16-noise
title: bf16 TPU port 2-8x further from the official fp8 model than expected; the gap was missing activation quantization, not bf16 rounding
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:parity-mismatch, layer:model-math, layer:kernel, hw:v4-64, stack:jax, stack:pallas, stack:tpu-inference]
status: fixed
---

# Missing activation quantization looked like bf16 noise

## Context
DeepSeek-V4.1-Flash (FP8 attention / MXFP4 experts) on 24 v4 chips (w0-w5 as 6 one-host slices over DCN),
tpu-inference fork from [fork commit], jax/jaxlib 0.11.2, libtpu 0.0.48. P4 "noise lane",
2026-10-26. The port ran bf16 activations into dequantized fp8/fp4 GEMMs.

## Symptom
Teacher-forced from official fp8 dumps (real layers L0/1/2/20): attention rel 0.033-0.061, MoE rel 0.016-0.026, layer-h
rel 0.012-0.021 [reported]. Pre-declared token gate Q1 FAILed (deficit 3.13). First guess: "bf16 rounding floor",
or matmul precision / mHC / router precision.

## Root cause
The official model applies `act_quant(x, 32, ue8m0)` (block-32 fp8 fake-quant with E8M0 scales) before every fp8/fp4
GEMM; the port did not. With e8m0 scales the fake-quantized bf16 operands give exactly the official GEMM products, so
the remaining difference is only f32 summation order. Confirmed by per-site ablation switches.

## How it was attacked
- What worked:
  1. Built a noise anchor first: official fp8 vs official fp32 (no quant) over 762 positions; pair-gap p99 3.07 logit,
     argmax agreement 146/148 on continuations [reported].
  2. Ablation switches per site (fork commit): `DSV41_ACT_QUANT=all|attn,index,shared,experts,engram`,
     `DSV41_ATTN_PREC` / `DSV41_MHC_PREC` exact fp32, `DSV41_QAT=0`.
  3. Result: act quant all sites -> MoE error x0.12 (/8), attention x0.61 (/1.6); routed-expert gmm lhs dominant.
- Dead ends: exact-fp32 matmuls (`hi`), mHC precision, router precision: x1.00 (no effect). Removing QAT: x1.41 (worse).
- Metric trap: the layer-h rel metric was dominated by row 0 (BOS), 80-100x the median row norm and 65-99 % of squared
  error; report per-row median and separate row 0.

## Fix
`DSV41_ACT_QUANT=all` made the default. Gate Q1 PASS 623/636 against a bar committed before the run. Cost +1.5-2.3 %
MoE time [reported].

## Cost
About half a day of one lane (P4, 2026-10-26) [estimate]; caught before release claims.

## Generalizable rule
When the reference is a quantized model, replicate its activation quantization (block size, scale format, rounding)
before attributing the gap to bf16. Measure the reference's own fp8-vs-fp32 noise and declare the bar before the run.
For Ergo-style MXFP4 checkpoints the same applies: vLLM states "the reference runs its MXFP8 and MXFP4 experts on MXFP8
activations"; SGLang attributes ~0.05 nats p90 per token to skipping it (toy models, [reported]).

## Evidence
- [private notes: deepseek-v4-port] §1-2; [private notes: deepseek-v4-port]
- `ergo-private/notes/playbook-src/deepseek.md` §37; `ergo-private/notes/LESSONS.md` §1 items 12, 14, 22
- `ergo-private/notes/u3-ergo-reference-math.md` §5.7; `ergo-private/notes/u6-critic.md` §B8 (Ergo applicability)
- Related: [002](002-near-tie-flips-misjudged.md), [load 011](../loading-checkpoints-memory/011-int8-requantizer-truncates-instead-of-rounding.md),
  [../../proven-paths/pre-declared-gate-from-reference-noise.md](../../proven-paths/pre-declared-gate-from-reference-noise.md)
