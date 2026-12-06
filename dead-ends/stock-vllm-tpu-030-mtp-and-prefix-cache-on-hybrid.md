---
id: DE-stock-vllm-tpu-030-mtp-and-prefix-cache-on-hybrid
title: Stock MTP and stock prefix caching on vllm-tpu 0.28/0.30 for a hybrid GDN (linear-attention) model on v4
date: 2026-10-03/04
projects: [qwen3.8-27b]
tags: [layer:serving, layer:kernel, hw:v4-8, stack:vllm, stack:tpu-inference]
verdict: dead on the stock release; fixed by the q38 overlay
---

# Stock MTP and prefix caching on vllm-tpu 0.30 (GDN hybrid)

## The idea
Turn on the stock features: MTP speculative decoding ("tpu-inference >= 0.29 fixes MTP" was claimed by third parties)
and prefix caching.

## What was tried
Stock MTP on 0.28/0.30; prefix caching on the single-host uni executor; GDN SPEC mode on v4; "prefix-cache multiplier"
tuning at long MAXLEN.

## Why it failed
- Stock MTP: "3x" speed of corrupted output; GDN SPEC mode halted v4.
- Prefix caching (uni executor): the hybrid coordinator hooks were never installed, block ids came from the attention
  pool and were clipped to the last slot, so every request shared ONE GDN state slot: garbage under concurrency; with c64
  it halted the chip (reproduced twice).
- Prefix-cache multiplier: no effect, the pool is re-split to 2 x SEQS + 1.
- `--language-model-only` crashed at warm-up on 0.30.0 (`StageMissingLayer(vision_tower)`).

## Cost
~1 day within the 2-day port; caught by the critic and the validation matrix before scale-out. [reported]

## Revisit only if
A newer vllm-tpu release fixes hybrid-state coordination; re-test with the serving matrix (two concurrent requests ->
distinct slots) and score every MTP token against HF fp32. The working versions are the overlay's lossless MTP
([proven](../proven-paths/lossless-mtp-weight-streaming-bound.md)) and the hooks overlay for prefix caching. Rule adopted:
third-party claims ("RPA v3 runs on v4", "0.29 fixes MTP") are wrong until measured on metal.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incidents B5, B6, B10; "Dead ends"
- `ergo-private/notes/k4-qwen.md` §1d items 2, 6
