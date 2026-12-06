---
id: INC-coll-2026-10-26-dcn-psum-latency-floor-caps-decode
title: Decode at 1.9 tok/s, flat from batch 1 to 32, on 24 chips joined over DCN; 40 MoE psums per step at 1.3-1.5 ms each
date: 2026-10-26 / open
project: deepseek-v4.1
tags: [symptom:slow, layer:collectives, layer:network, hw:v4-64, stack:tpu-inference, stack:vllm, stack:jax]
status: mitigated
---

# Decode at 1.9 tok/s, flat from batch 1 to 32, on 24 chips joined over DCN

## Context
DeepSeek-V4.1-Flash (MXFP4 experts) on workers w0-w5 of `YOUR_TPU_NAME`: 24 chips as 6 one-host slices
(`TPU_PROCESS_BOUNDS=1,1,1`) joined over DCN, not one ICI slice. tpu-inference v0.32.0, jax 0.11.2, libtpu 0.0.48,
Ray-free SPMD executor. Owner target: >= 50 tok/s per request. Expert parallelism spanned the hosts.

## Symptom
b1 decode 1.9 tok/s at first; a 0.45 s step, flat from b1 to b32 [reported]. Kernel work looked like the obvious lever.

## Root cause
Measured with xprof + `parse_xplane` + a flight recorder: every decode step has exactly 40 DCN all-reduces (MoE EP psum,
f32 `[T,5120]`) plus 2 Engram row gathers. DCN psum f32 at T=1 costs 1.32-1.46 ms (T=8 1.9 ms, T=32 3.2 ms) versus
13 us for a 4-chip ICI psum [measured, `coll_chain.py`, 24 chips]. DCN recv/send-done was 68 ms of a 103 ms traced
b1 step [measured]. bf16 costs the same as f32: latency-bound. (366 collectives per step were counted once when the
bring-up driver profile was traced instead of the engine; count on the serving engine.)

## How it was attacked
- What worked: a collective-chain microbench (`coll_chain.py`: chain of L dependent collectives, per-collective =
  (t(L=40)-t(L=1))/39, plus a noop variant) to fix the floor; one trace split into DCN / ICI / compute / host;
  a projection table to the target.
- Dead ends: hierarchical psum and reduce-scatter + all-gather: no gain (the cost is latency, not bandwidth);
  explicit-add Sinkhorn and the upstream Pallas mHC kernel: same ITL, tokens differ 4/8.

## Fix
Mitigated, not removed: host-side wins (see [005](005-host-overhead-dominates-decode-step.md)), the 315 MB per-step
weight all-gather removed ([011](011-implicit-spmd-resharding-all-gathers-and-full-replication.md)), b1 buckets T=16 -> 2
([010](010-decode-token-bucket-padding-taxes-collectives.md)). Result 6.5 tok/s at b1, 112 tok/s aggregate at b64
[measured]. Ceiling on DCN ~12.5 tok/s (~35 with MTP at 2.83 tokens/verify) [estimate].
50 tok/s needs one 32-chip ICI slice + async decode + on-device sampling; a 32-chip ICI launcher and dry run were
prepared but not run ([private notes: deepseek-v4-port]).

## Cost
About one day of the V4.1 perf lane (2026-10-26) [reported]; the target was not met.

## Generalizable rule
Never span one model instance across DCN for latency-bound decode if an ICI slice is available: a DCN psum is ~100x an
ICI psum. Microbenchmark the collective floor on the exact topology first; (collectives per step) x (latency) bounds
tok/s before any kernel work. Alternative that worked elsewhere: one independent replica per host plus a router
(Qwen3.8-27B: 7 replicas, 12,921 tok/s at c448, linear scaling).

## Evidence
- [private notes: deepseek-v4-port] (§1 breakdown, §2 wins, "What is left to 50 tok/s"); [private notes: deepseek-v4-port] (lines ~90-104: 1.9 tok/s b1, ~0.45 s step flat in batch)
- [private notes: tpu-inference fork]
- `ergo-private/notes/playbook-src/deepseek.md` §42; `ergo-private/notes/h2-moe-qwen.md` §1.6; `ergo-private/notes/playbook-src/qwen.md` Proven path 2
- Related: [001](001-tp32-decode-bound-by-tiny-global-combines.md), [005](005-host-overhead-dominates-decode-step.md), `case-studies/deepseek-v4.1.md`
