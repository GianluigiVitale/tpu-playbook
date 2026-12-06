---
id: INC-serve-2026-10-03-mtp-logprobs-misaligned-rows-kill-api
title: MTP + logprobs at 24-48 concurrent requests killed the API process (OverflowError decoding a -1 token id, then HTTP 500 for all)
date: 2026-10-03 / 2026-10-04
project: qwen3.8-27b
tags: [symptom:crash, layer:serving, layer:sampler, layer:tokenizer, hw:v4, hw:v4-8, stack:vllm, stack:tpu-inference]
status: fixed
---

# MTP + logprobs killed the API output handler

## Context
Any speculative-decoding config on stock tpu-inference 0.30.0 (vllm-tpu 0.30.0, Qwen3.8-27B, v4-8 hosts), requests asking
for sampled-token `logprobs`, under concurrency.

## Symptom
```
OverflowError   (in tokenizer.decode of a logprob token id)
```
then the API output handler died and every later request returned HTTP 500. Under 24-48 concurrent requests the API process
died within a minute. One earlier one-off `OverflowError` crash with MTP + logprobs did not reproduce in 4 retries.

## Root cause
`_jax_logprobs_materialize` skipped `filter_speculative_logprobs` on steps where no request had drafts (zero-draft steps) and
read rows 0..n-1, while the sampled tokens used the speculative layout. Misaligned rows carried `-1` placeholders into
`tokenizer.decode`. Confirmed with a CPU repro: stock failed 78/108 zero-draft steps.

## How it was attacked
- What worked: a CPU unit repro of the materialize path over zero-draft steps; then TPU repro at 24/48 concurrent requests.
- Dead ends: the one-off crash was first not reproducible (4 retries); the concurrency mix (prefill-only + decode steps) was
  the missing ingredient.

## Fix
Overlay `mtp-spec-logprobs`: always filter when spec metadata exists, plus a per-step alignment self-check (logprob column 0
must equal the sampled token and ids must be inside the vocab, else drop the row and log it); vLLM patch
`api-logprobs-decode-guard`. Results [reported]: CPU test 300/300 pass (stock 78/108 fail); on TPU `tests/mtp/logprobs_repro.py` 162 requests,
0 non-200; `long_decode.py gen` at 24 and 48 concurrent: 0 errors (`docs/STATUS.md` 2026-10-04 MTP section).

## Cost
Unknown [no number in sources].

## Generalizable rule
Test speculative decoding with logprobs at high concurrency, mixing prefill-only and decode steps; zero-draft steps are the
edge case. Return (token, logprob of token) together and assert they agree per step before detokenizing.

## Evidence
- [private notes: Qwen3.8-27B] (fix + CPU test), [private commit] (verified on TPU, 24/48
  concurrent), [private commit] (merge)
- `ergo-private/notes/playbook-src/qwen.md` §B8, §B19; `ergo-private/notes/k4-qwen.md` §1d item 4
- Related: [003](003-mtp-spec-decode-garbage-no-state-rollback.md), [004](004-prompt-logprobs-with-spec-decode-kills-engine.md),
  [002](002-prefix-caching-shared-gdn-state-slot.md)
