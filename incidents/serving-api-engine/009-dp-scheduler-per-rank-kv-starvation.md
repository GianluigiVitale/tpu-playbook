---
id: INC-serve-2026-06-20-dp-scheduler-per-rank-kv-starvation
title: Long-context scoring spun silently for ~40 min ("Should not schedule a request that does nothing!"); per-rank KV blocks too few
date: 2026-06-20 / 2026-06-20
project: deepseek-v4
tags: [symptom:hang, symptom:silent-failure, layer:serving, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference]
status: fixed
---

# Per-rank KV-block starvation under DPScheduler looked like a compute hang

## Context
DeepSeek-V4-Flash on the v4-64 pod, 8K+ passkey scoring, model=4 / attn_dp=8, custom `DPScheduler` (active when
`dp_size >= 2`), KV block = 1024 tokens.

## Symptom
```
tpu_runner.py:1237 Should not schedule a request that does nothing!
```
repeated, then the run spun silently for about 40 min. The global KV-size number in the log looked sufficient.

## Root cause
`DPScheduler` pins each request to one DP rank and gives that rank only `num_gpu_blocks // dp_size` blocks. An 8192-token
prompt needs 9 blocks; the rank had 8, so it could never allocate and the scheduler returned 0 tokens forever. The global KV
number hid the per-rank cap. Second occurrence in the same campaign: 32 blocks were too few for 209 aux-cache tensors and
wedged a build after 17 min of compile [reported]. Confirmed by a read-only re-derivation against the source.

## How it was attacked
- What worked: a 6-agent read-only re-derivation against the scheduler source. It also refuted the agent's own pessimistic
  HBM estimate (KV about 0.0256 GiB per block, not 0.088).
- Dead ends: treating it as a compute hang.

## Fix
- Bench: `required_kv_blocks = dp_size * ceil((max_len+1)/1024) * max_seqs`, auto-raised (`bench/test_kv_sizing.py`;
  `bench/dsv4_bench.py:53` "THE TRAP").
- Fork: `_warn_if_per_rank_kv_insufficient` prints a loud startup warning (fork sha unknown).
- Result [reported]: 100% retrieval at 8K/12K/16K (model=4) and 16K/32K (model=8).

## Cost
About 1 session plus wedged pod time [reported].

## Generalizable rule
With DP-pinned scheduling, size the KV pool per rank, not globally, and turn "scheduler makes no progress" into a startup
error: check at startup that the longest admissible request fits one rank's block share.

## Evidence
- [private notes: deepseek-v4-port] LATEST-10
- `ergo-private/notes/playbook-src/deepseek.md` §17; `ergo-private/notes/k3-deepseek.md` §3 item 8
- Related: [011](011-kv-block-size-unit-mismatch-admission.md), [012](012-kv-cache-budget-miscounted.md)
