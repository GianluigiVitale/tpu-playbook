---
id: INC-serve-2026-10-25-kv-cache-budget-miscounted
title: KV cache budget miscounted (allocated twice, or undercounted by holder arrays and sharding) so gates passed only at gmu 0.05
date: 2026-10-25 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:oom-hbm, symptom:wrong-output, layer:serving, layer:sharding, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:xla]
status: fixed
---

# KV cache budget miscounted

## Context
DeepSeek-V4.1-Flash port, runner gates on 4 chips (P1/P2, 2026-10-25), then serving on 24 chips (P3, 2026-10-26).
tpu-inference v0.32.0 fork, jax 0.11.2, libtpu 0.0.48.

## Symptom
- P1/P2: `CompileTimeHbmOom` (15.37 GiB x2) in prefill at gmu 0.5, and 53.79 GB of temporaries in decode. Runner gates passed
  only with `DSV4_NUM_GPU_BLOCKS=256 DSV4_GMU=0.05`.
- P3: the V4.1 KV budget was wrong while the cross-request leak ([001](001-cross-request-leak-unpaged-prefill.md)) was live.

## Root cause
- P1/P2: shared `KVCacheTensors` were allocated twice, and the decode step copied the cache [reported].
- P3: the KV size counted too few holder arrays (51 holder arrays undercounted) and ignored sharding over model>1 [reported].
- Same class on the 8-host plan (h2, from the V4.1 audit): KV was sized as if split 24 ways while some arrays were
  replicated per chip -> OOM; and budgets taken from local chip 0 only, while hosts differ by 20-70 KB HBM [reported].

## How it was attacked
- What worked: per-lane reviews ([private notes: deepseek-v4-port]) that refused to accept the tiny-gmu
  workaround as a config.
- Dead ends: none recorded.

## Fix
Fix landed in the private tpu-inference fork around 2026-10-26 (V4.1 vLLM-engine prefill work); the exact fix
commit is UNVERIFIED. P3/P4: count all 51
holder arrays and divide by the devices they are actually sharded over; gmu-based sizing. Cross-host MIN of
`bytes_limit - bytes_in_use` before sizing KV.

## Cost
Unknown [no number in sources].

## Generalizable rule
When gates pass only at a tiny gmu or a block override, that is a bug report, not a config. Size KV from every holder array
and the devices each is actually sharded over, using the cross-host minimum free HBM.

## Evidence
- [private notes: deepseek-v4-port] lines 20-21, 65
- [private notes: tpu-inference fork] (see caveat above)
- `ergo-private/notes/playbook-src/deepseek.md` §31, §36; `ergo-private/notes/h2-moe-qwen.md` §1.9
- Related: [001](001-cross-request-leak-unpaged-prefill.md), [009](009-dp-scheduler-per-rank-kv-starvation.md),
  [013](013-cache-fits-but-serving-program-ooms.md)
