---
id: INC-load-2026-10-04-int8-requantizer-truncates-instead-of-rounding
title: Load-time W8A16 requantization had 2x the expected int8 error and shrank weights ~2 % (biased): the quantizer truncated toward zero
date: 2026-10-04 / 2026-10-04
project: qwen3.8-27b
tags: [symptom:drift, symptom:parity-mismatch, layer:loader, layer:model-math, hw:v4, stack:tpu-inference, stack:vllm, stack:xla]
status: fixed
---

# Load-time W8A16 requantization had 2x the expected int8 error: the quantizer truncated toward zero

## Context
Qwen3.8-27B on TPU v4 (single host), vLLM 0.30.0 + tpu-inference 0.30.0. W8A16 = BF16 checkpoint requantized to int8 at
load through `BF16_LINEAR_REQUANTIZE_PATTERNS`, which uses tpu-inference `quantize_tensor`. Speed win measured on one
chip: int8 6.05 ms vs bf16 12.03 ms at M=8..64 [measured in the cited commit].

## Symptom
Per-weight relative error 0.018-0.036 truncated vs 0.009-0.018 rounded; weights shrank ~2 % on average (biased toward
zero) [reported]. Would have shown up as extra quality loss attributed to "int8".

## Root cause
`quantize_tensor` did `clip(w / scale).astype(int8)`, which truncates toward zero instead of rounding to nearest.
Confirmed by measuring the error on real weights (`tests/correctness/int8_weight_error.py`).

## How it was attacked
- What worked: measure quantizer error on real weights before benchmarking; CPU fp32 fake-quant of the HF model to
  separate quantization error from TPU numerics.
- Dead ends: none recorded.

## Fix
Overlay `int-quant-round-to-nearest` (integer dtypes only) in `q38/patch_tpu_inference.py` ([private commit]). Even with
rounding, W8A16 failed the quality gate on 1/9 prompts (`compare_vllm` chat_think 35/38; flips at HF logit gaps <= 0.32,
reproduced by CPU fake-quant), so it stayed opt-in (`W8A16=1`), off by default.

## Cost
unknown (found in the same session as the W8A16 measurement).

## Generalizable rule
Grep any quantizer for `astype(int...)` without `round`, and measure its error and bias on real weights before
benchmarking or judging quality. Separate quantization error from hardware numerics with a CPU fake-quant.

## Evidence
- [private notes: Qwen3.8-27B] (2026-10-04); `docs/PERF.md` L111; `docs/STATUS.md`;
  `tests/correctness/int8_weight_error.py`, `tests/correctness/fakequant_hf.py`
- `ergo-private/notes/playbook-src/qwen.md` B14, B15
- Related: [010](010-quantized-checkpoint-format-rejected-by-vllm-tpu.md), `proven-paths/w8a16-xla-fused-int8-dot-v4.md`,
  `case-studies/qwen3.8-27b.md`
