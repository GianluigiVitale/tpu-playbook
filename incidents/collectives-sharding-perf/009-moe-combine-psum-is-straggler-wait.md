---
id: INC-coll-2026-09-19-moe-combine-psum-is-straggler-wait
title: Routed-expert combine psum took 238-374 us against 27 us of wire time; idle chips waited on the busiest expert owner
date: 2026-09-19 / open
project: glm-5.x
tags: [symptom:slow, layer:collectives, layer:sharding, hw:v4-64, stack:jax, stack:pallas]
status: open
---

# Routed-expert combine psum was straggler wait (expert load imbalance)

## Context
GLM-5.2 FP8 native engine, mesh expert=8 x feature=4 on v4-64, batch-1 decode, 256 routed experts top-8, experts
partitioned contiguously over 8 expert-owner groups. Perf campaign 2026-09-19. Also seen in prefill MoE row pooling.

## Symptom
Decode: a 3 KB expert-axis psum (o-proj) cost 27 us, but the routed-expert psum `bf16[1,1536]` (75 calls/step) averaged 374 us (frozen, 28.0 ms/step) and 238 us after grouped MoE
+ BF16 residency (17.9 ms/step) [measured]; the whole routed-expert path (kernels + straggler wait) was ~30 ms of the 70.3 ms step [source estimate]. Looked like a slow collective.
Prefill: pooling 1,024 routed rows as 1xB1024 instead of 8xB128 gave 55.7 -> 14.4 ms (3.87x) for balanced routes but
no gain when routes concentrated on one owner (55.7 / 53.0 / 53.2 ms; B1024 p99 88.8 vs 55.8 ms) [measured].

## Root cause
Load imbalance, not wire time: with 8 routes over 8 owners, one owner usually holds 2-3 routes and computes while the
others idle inside the collective. Per-layer critical path = the busiest expert group's routed weight bytes. Capacity
estimates that assume balanced routing are optimistic.

## How it was attacked
- What worked: comparing the routed psum with a same-axis psum of similar size (o-proj) on the same step; benchmarking
  prefill MoE with a concentrated-routes case, not only balanced.
- Dead ends: none recorded.

## Fix
Open. Recommended: log per-layer max-routes-per-owner next to step time; size prefill blocks >= 512 rows and always
benchmark the concentrated case; the owner rewrite spec requires MoE prefill to handle all routes concentrating on one owner.
Later (amazon-ergo, 2026-12-04): a load-balancing expert placement cut b16 decode 52.43 -> 50.80 ms (-3.1 %);
replicating hot experts on top gave -0.35 ms, below the noise floor
([dead end](../../dead-ends/hot-expert-replicas-at-b16-after-placement.md)).

## Cost
17.9 ms/step of routed psum [measured]; ~30 ms of a 70.3 ms step for the whole routed path [source estimate].

## Generalizable rule
A collective that is slow relative to an equal-size collective on the same axis is waiting on a straggler. In expert
parallelism, measure and report max-routes-per-owner; time MoE paths under concentrated routing, not only balanced.

## Evidence
- [private notes: glm-5.x] §6
- [private notes: glm-5.x] (prefill row pooling 55.7/14.4 ms, p99 88.8 ms)
- [private notes: glm-5.x] §24.2 (MoE prefill concentration requirement)
- `ergo-private/notes/h1-glm-family.md` §A item 2; `ergo-private/notes/k1-glm-main.md` §B2, §A3; `ergo-private/notes/LESSONS.md` §5a item 6
- Related: [008](008-hundreds-of-tiny-same-axis-psums-per-token.md), [004](004-pipeline-parallel-pp8-2x-slower-single-stream.md),
  [hot-expert replicas](../../dead-ends/hot-expert-replicas-at-b16-after-placement.md), [amazon-ergo](../../case-studies/amazon-ergo.md)
