---
id: INC-num-2026-12-02-bf16-sibling-checkpoint-is-a-different-model
title: The published bf16 sibling of an MXFP4 checkpoint is numerically a different model (weight corr 0.993); an oracle on it, or reused FP8-era byte guards, would mis-gate the port
date: 2026-12-02 / 2026-12-02 (rule adopted before any oracle run)
project: amazon-ergo
tags: [symptom:parity-mismatch, layer:evaluation, layer:loader, hw:cpu, stack:jax]
status: mitigated
---

# Run the oracle on dequantized MXFP4, not on the bf16 sibling repo

## Context
Planning the Amazon Ergo port to v4-64: the MXFP4 checkpoint (`Amazon-FMR/Ergo`) and a bf16 repo (`Amazon-FMR/Ergo-bf16`)
both exist; HF transformers supports only the bf16 repo per its README. Read-only byte comparison, 2026-12-02.

## Symptom
Notes disagreed on nibble order and E8M0 bias (UNVERIFIED in two notes), and a natural plan was to build the oracle
from HF on Ergo-bf16.

## Root cause
Reading layer 1 slices (experts 0, 137, 200) of both repos: the MXFP4 experts are [E, out, in], low nibble = even K
(lo_even max rel err 0.12-0.15; hi_even 1.0-1.4), E8M0 bias 127 with scale byte = `ceil(log2(amax_32/6)) + 127` for 100 %
of checked blocks (not OCP `floor(log2 amax) - 2`, ~58 % match). Correlation bf16 vs dequant(fp4) = 0.993: the MXFP4
checkpoint is a post-training quantization of Ergo-bf16, so the two are different models numerically. Non-expert
tensors appear identical (first 4 KB of `shared_up_proj` and `wqkv` byte-identical; not checked in full).

## How it was attacked
- What worked: ranged reads of real bytes plus scripts `notes/u6-scripts/cmp.py`, `cmp2.py`, `scales.py`
  (full scale histograms of 3 tensors, layers 1/32/63: bytes 99..126, no 0/255; other layers not scanned).
- Dead ends: trusting a generic vLLM helper for nibble order (it happened to be right, but was unverified).

## Fix
Every parity oracle runs on dequantized MXFP4 weights (transposed to [E, in, out] for the SGLang naive reference);
Ergo-bf16 is used only as a quality upper bound. Same review: glm-tpu's loader check that rejects U8 bytes 0x7F/0xFF must
be removed for packed FP4 data, because 0x7F is the valid pair (even K -6, odd K +6) and 0xFF is (-6, -6); keep the
0xFF NaN check only for E8M0 scale bytes.

## Cost
Avoided: a whole parity campaign against the wrong model [estimate].

## Generalizable rule
When a model ships both a quantized and a high-precision checkpoint, establish from bytes which one is the deployed
model and run the oracle on the dequantized deployed weights; settle layout (orientation, nibble order, scale bias) on
real checkpoint bytes, not on helper code; re-check every byte-level guard inherited from another format.

## Evidence
- `ergo-private/notes/u6-critic.md` §A10, §B1; `ergo-private/notes/u6-scripts/cmp.py`, `cmp2.py`, `scales.py`
- `ergo-private/notes/LESSONS.md` §1 items 1-2
- Related: [proc 016](../process-agents-evaluation/016-harness-protocol-bugs-looked-like-model-errors.md), [load 006](../loading-checkpoints-memory/006-load-integrity-guards-misfired.md), [001](001-missing-activation-quantization-not-bf16-noise.md)
