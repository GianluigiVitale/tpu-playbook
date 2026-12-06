---
id: INC-serve-2026-10-26-cross-request-leak-unpaged-prefill
title: At concurrency 8 one request answered with another request's content ("The capital of France is Paris.")
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:wrong-output, symptom:silent-failure, layer:serving, layer:model-math, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# At concurrency 8 one request answered with another request's content

## Context
DeepSeek-V4.1-Flash port (lane P3, then P4), served through the vLLM OpenAI server on 24 v4 chips (pod workers w0-w5 as
6 one-host slices joined over DCN). Stack: tpu-inference v0.32.0 fork, jax/jaxlib 0.11.2, libtpu 0.0.48, vLLM 273a04964ed9.
All single-request tests had passed.

## Symptom
OpenAI-server test at concurrency 8 (`serve24e_conc8_client.json`): the `chat_count_en` prompt (a counting prompt) answered

```
The capital of France is Paris.
```

i.e. the content of a different request in the same batch. No error, no crash. Single-request tests could not see it.

## Root cause
The vLLM runner still used the unpaged prefill path for V4.1, so with batch > 1 the requests' state was mixed. The P3 review
also found the V4.1 KV budget wrong (51 holder arrays undercounted; sharding over model>1 not counted; see
[012](012-kv-cache-budget-miscounted.md)). Confirmed by code review of the runner ([private notes: deepseek-v4-port] "Blocker: paged
decode is not wired into the vLLM runner").

## How it was attacked
- What worked: a serving correctness matrix over fixed prompts, 32 greedy tokens: conc1, conc8, shuf8 (fixed shuffled
  order), stag8 (4 + 4 after 3 s, so prefills mix with decodes), conc32. Gate A = engine tokens == offline `full_decode`
  b1/b8/b32; Gate B = isolation (conc1 output == output in every other scenario).
- Dead ends: none recorded; the bug was found by the matrix, not by hypothesis.

## Fix
- Immediately: hard-refuse `max_num_seqs > 1` until fixed.
- P4 wired `Dsv41PagedBatch` (paged decode, caches via `layer_name_to_kvcache_index`, donated and returned) into the runner,
  and recounted the KV budget.
- Gate 5 added: engine == full_decode plus the request-isolation test. After the fix [reported]: fp32 Gate A 67/67, Gate B
  56/56 (conc1/8/32, shuffled, staggered); bf16 default: no cross-request leak, every divergence at a near-tie (see
  [017](017-batched-serving-not-batch-invariant.md)).
- Fork sha of the P4 runner change: unknown (P4 lane in the private fork).

## Cost
Unknown in hours; the bug was caught inside the 2-day V4.1 port before any batched claim was published [reported].

## Generalizable rule
Before claiming batched serving, run a request-isolation gate (conc1 vs conc8/shuffled/staggered/conc32, engine vs offline
decode, in fp32): each output must not depend on its batch-mates or their order. Single-request tests cannot find leaks.

## Evidence
- [private notes: deepseek-v4-port] lines 18-21, 64-66 (leak, blocker, refuse mns>1, Gate 5)
- [private notes: deepseek-v4-port] lines 22, 34-35 (67/67, 56/56, no leak in bf16)
- [private notes: deepseek-v4-port] §2 (serving matrix) [reported via k3]
- `ergo-private/notes/playbook-src/deepseek.md` §36; `ergo-private/notes/k3-deepseek.md` §1.6;
  `ergo-private/notes/LESSONS.md` §8 item 19
- Related: [002](002-prefix-caching-shared-gdn-state-slot.md) (same symptom "garbage only under concurrency", different
  cause), [012](012-kv-cache-budget-miscounted.md), [017](017-batched-serving-not-batch-invariant.md)
