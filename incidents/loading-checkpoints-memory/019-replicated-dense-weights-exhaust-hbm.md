---
id: INC-load-2026-06-15-replicated-dense-weights-exhaust-hbm
title: Engine refuses to start (total_hbm_used 909 > cap 836) and 5-shot prefill OOMs, because dense/attention weights were replicated on all 32 chips
date: 2026-06-15 / 2026-06-17
project: deepseek-v4
tags: [symptom:oom-hbm, symptom:crash, layer:loader, layer:sharding, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# Engine refuses to start and 5-shot prefill OOMs, because dense/attention weights were replicated on all 32 chips

## Context
DeepSeek-V4-Flash, 32 chips of v4-64 (32 GiB HBM per chip), vLLM + tpu-inference fork, DP-attention mesh (pure DP over
attention, experts sharded), 2026-06-15..17.

## Symptom
1. First 32-chip prefill, 2026-06-15: HBM admission failure `total_hbm_used 909 > cap 836` at the default
   `gpu_memory_utilization` 0.85 [reported].
2. After raising GMU: 5-shot loglikelihood prompts (700-2800 tokens) OOM in prefill. The prefill program needs ~6.74 GiB
   at `max_len 1024`, but only ~2.3 GiB is free after 28.41 GiB/chip of weights; blocked prefill `Used 35.37G`, chunked
   decode-cache `Used 35.06G` [reported]. It looked like a prefill-algorithm problem.

## Root cause
DP-attention replicates the dense / attention weights x32, so ~909 GiB of total HBM went to weights (28.41 GiB per chip).
The program peak is dominated by non-attention terms linear in T. Confirmed by per-chip weight accounting and two
"honest nulls" (blocked prefill, chunked decode cache) that did not change the peak.

## How it was attacked
- What worked: per-chip HBM accounting of replicated vs sharded weights; increment plan (PR-C) with parity at each step.
- Dead ends: blocked prefill attention (correct, but no HBM win); `with_sharding_constraint` at the use site (frees no
  HBM); load-time sharding with a replicated `P()` shard_map in_spec, which all-gathers the full weight back into the
  forward peak (the thing that OOMs). The compressed layers kept re-gathering head-sharded weights until increment 3.

## Fix
- Stopgap: GMU 0.95 (deepseek-v4-port).
- Fix: shard wq_b / wo_a / wo_b / attn_sink over ATTN_HEAD at LOAD (`device_put` with `NamedSharding`,
  `_shard_ds_v4_attn_weights`, gated `DSV4_SHARD_ATTN`) and consume them head-sharded in the forward (local heads + explicit
  psum): fork commit (dense) and [fork commit] (HCA/CSA prefill). Weights 28.41 -> ~20.1 GiB/chip (~8 GiB freed); MMLU
  5-shot runs (acc 90.00, n=20) [reported]. Parity at each step: cos 0.999860 vs replicated 0.999864.

## Cost
About 3 days (2026-06-15 to 06-17) [estimate from dates].

## Generalizable rule
Budget replicated weights x chips explicitly before choosing a mesh. Shard at load AND consume sharded: a replicated
in_spec or a sharding constraint at use re-inflates the peak. Census rule: no all-gather of a weight-sized operand inside
any forward program.

## Evidence
- [private notes: deepseek-v4-port] (status, increments 1-5)
- [private notes: deepseek-v4-port] (GMU 0.95, 909 GiB weights); fork [private notes: tpu-inference fork]
- `ergo-private/notes/playbook-src/deepseek.md` §11; `notes/k3-deepseek.md` §2(b), §3 item 5; `notes/LESSONS.md` §8 item 71
- Related: [collectives-sharding-perf/011](../collectives-sharding-perf/011-implicit-spmd-resharding-all-gathers-and-full-replication.md),
  [serving-api-engine/007](../serving-api-engine/007-prompt-logprobs-multihost-fetch-and-oom.md) (the prompt_logprobs fetch
  half of the 2026-06-15 blockers), [012](012-bf16-dequant-before-sharding-exceeds-host-ram-and-hbm.md)
