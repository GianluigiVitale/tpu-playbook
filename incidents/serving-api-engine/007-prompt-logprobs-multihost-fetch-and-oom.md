---
id: INC-serve-2026-06-15-prompt-logprobs-multihost-fetch-and-oom
title: prompt_logprobs crashed on a 32-chip multi-host engine (non-addressable fetch), then its [T, vocab] gather could not get HBM
date: 2026-06-15 / 2026-06-19
project: deepseek-v4
tags: [symptom:crash, symptom:oom-hbm, layer:serving, layer:sharding, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax, stack:xla]
status: fixed
---

# prompt_logprobs crashed on a multi-host engine, then its gather OOMed

## Context
DeepSeek-V4-Flash on the v4-64 pod (8 hosts x 4 chips) through vLLM (LKG `a30addc7`) + Ray + the tpu-inference fork
(torchax path), jax 0.10.1, libtpu 0.0.41, DP-attention. Benchmarks (MMLU etc.) score loglikelihood via `prompt_logprobs`.

## Symptom
First 32-chip prefill, 2026-06-15, in `_get_prompt_logprobs_dict`:

```
Fetching value for jax.Array that spans non-addressable (non process local) devices
```

Later (5-shot scoring): the prompt-logprobs gather `[tokens/8, vocab]` (about 4.93 GiB) could not reserve contiguous HBM.

## Root cause
- The prompt-logprob tensors were sharded `P(ATTN_DATA)` across hosts; `device_get` can only fetch process-local shards.
- The first fix (a separate per-call reshard to replicated) was a fresh data-shaped program each call: a live compile that
  became one of the racers in the multi-host "different launch id" halt ([xla-001](../compiler-xla-compile/001-serving-live-compile-launch-id-halt.md)), and its
  `copy_to_host_async` input layout could not be reproduced by precompile.
- The `[T, vocab]` logprob gather was a large linear-in-T term of the prefill program peak.

## How it was attacked
- What worked: reading the fetch path; compile histograms per serving step that named the racers
  (`_get_prompt_logprobs_dict._host -> replicate`); per-program memory analysis for the OOM.
- Dead ends: precompiling the reshard on dummy inputs did not match the serving executable (layout differs).

## Fix
- 2026-06-15: reshard the 3 tensors to replicated (all-gather) before host transfer, gated on `process_count>1` (fork commit; deepseek-v4-port).
- Then: fold the all-gather into the already precompiled program via `with_sharding_constraint(P())` and return replicated
  small outputs (fork commits, 2026-06-19).
- OOM: shard the prompt-logprobs logits token axis over `EXPERT_DATA` (all 32 chips): ~1.25 GiB instead of ~4.93 GiB
  [reported] (fork commit, 2026-06-17; [private notes: deepseek-v4-port] "PR-C inc 5").

## Cost
Unknown separately; part of the multi-day launch-id halt hunt ([xla-001](../compiler-xla-compile/001-serving-live-compile-launch-id-halt.md)) [reported].

## Generalizable rule
In multi-host SPMD, anything you `device_get` must be replicated or process-local first, and the gather must live inside an
already compiled program, not a per-call reshard. Return logits/logprobs only for the rows needed; prompt-logprob rows go
in their own program and are sharded across all chips. Assert no `[T, vocab]` buffer exists in the serving prefill.

## Evidence
- [private notes: tpu-inference fork] ("Fix prompt_logprobs fetch on multi-host"), [fork commit]
  (OOM: shard over EXPERT_DATA), [fork commits] (fold the all-gather into the precompiled gather program)
- [private notes: deepseek-v4-port] 2026-06-15
- `ergo-private/notes/k3-deepseek.md` §3 items 2 and 6; `ergo-private/notes/k4-qwen.md` §3 item 4
- `ergo-private/notes/playbook-src/deepseek.md` §11, §15
- Similar class (full logits built to keep the last row, 4.00 GiB OOM, torch_xla co-tenant on v4):
  `ergo-private/notes/LESSONS.md` §8 item 70 ([private notes: co-tenant project])
- Related: [004](004-prompt-logprobs-with-spec-decode-kills-engine.md), [013](013-cache-fits-but-serving-program-ooms.md)
