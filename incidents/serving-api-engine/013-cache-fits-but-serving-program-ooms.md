---
id: INC-serve-2026-06-17-cache-fits-but-serving-program-ooms
title: KV cache allocation fit, but the serving prefill/decode program then failed to get HBM (fragmentation) at higher batch or chunk
date: 2026-06-17 / 2026-09-21
project: deepseek-v4, glm-5.x
tags: [symptom:oom-hbm, symptom:crash, layer:serving, layer:compiler, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax, stack:xla]
status: mitigated
---

# KV cache fit, but the serving program OOMed

## Context
- DeepSeek-V4-Flash, v4-64 pod via vLLM + tpu-inference fork, decode bench at gmu 0.95, 2026-06-17.
- GLM-5.2 greenfield JAX engine on the v4-64 pod, release batching at 32K context per conversation, 2026-09-21.

## Symptom
- DSV4: `max_num_batched_tokens=128` -> `RuntimeProgramAllocationFailure`: a 1.39 GiB prefill program could not fit in
  fragmented HBM (`Reason: Fragmentation`). At 2048 non-chunked: 23 `RuntimeProgramAllocationFailure` events, all
  `final_attempt:false`, recovered by defragmentation.
- GLM: eight concurrent conversations failed at `compile_batch_decode` with a TPU OOM including 2.87 GiB of fragmentation,
  although cache allocation alone had passed. Four conversations worked (4.89-5.12 tok/s per chat).

## Root cause
Capacity was budgeted as weights + KV cache; the per-step program (scratch, logits `[T, vocab]`, MoE GMM temporaries) plus
HBM fragmentation did not fit after the cache was allocated. Confirmed by the allocation-failure reasons in the logs.

## How it was attacked
- What worked: grepping logs for `final_attempt: true` (fatal) vs `false` (recovered); keeping per-step programs small.
- Dead ends: blocked prefill attention (correct) did not fix the DSV4 5-shot OOM: the peak was the non-attention
  linear-in-T terms.

## Fix
- DSV4: chunk 32 for generation; chunked prefill + `DSV4_DECODE_CACHE=1` for scoring (see
  [008](008-chunked-prefill-dropped-cross-chunk-attention.md)).
- GLM: concurrency kept at the validated level; failure recorded with a JSON receipt (`acf03917`). Eight conversations:
  open in sources.

## Cost
Unknown [no number in sources].

## Generalizable rule
A cache allocation that fits does not prove the compiled serving programs fit. The capacity test must compile and run the
full prefill/decode programs at the target batch, chunk and context after the cache is allocated, and budget program scratch
plus fragmentation (largest free block), not only weights + KV.

## Evidence
- `glm-tpu @ acf03917`; `glm-tpu/docs/release/CONCURRENT.md`; receipt
  `git show acf03917:docs/release/concurrent-failure-20260921.json` (removed from HEAD in `1101451b`, preserved at tag
  `archive/research-20260922`)
- [private notes: deepseek-v4-port] 2026-06-17 PR-A iv, LATEST-7/9
- `ergo-private/notes/playbook-src/deepseek.md` §24, §22; `ergo-private/notes/playbook-src/glm.md` §36;
  `ergo-private/notes/k3-deepseek.md` §3 items 6-7
- Related: [007](007-prompt-logprobs-multihost-fetch-and-oom.md), [012](012-kv-cache-budget-miscounted.md)
