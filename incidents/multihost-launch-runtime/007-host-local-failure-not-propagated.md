---
id: INC-mh-2026-10-26-host-local-failure-not-propagated
title: A failure on one host is invisible to its peers; they sit in a collective until a 300 s barrier and SIGABRT (EXIT 134)
date: 2026-10-26 / open (fixes specified by the audit; landing status unknown)
project: deepseek-v4.1
tags: [symptom:hang, symptom:crash, symptom:silent-failure, layer:runtime, layer:serving, layer:collectives, hw:v4-64, stack:jax, stack:vllm, stack:tpu-inference]
status: open
---

# A failure on one host is invisible to its peers (300 s barrier, then SIGABRT EXIT 134)

## Context
DeepSeek-V4.1-Flash on w0-w5 of the v4-64 (6 one-host slices over DCN), Ray-free SPMD executor
`executors/spmd_multihost_executor.py` (`TPU_MULTIHOST_BACKEND=spmd`): rank 0 broadcasts every worker call through the
JAX coordination-service KV store. tpu-inference v0.32.0, jax 0.11.2, libtpu 0.0.48. Audit at fork commit.

## Symptom
Found by the 2026-10-26 audit with CPU repros (`[V]` evidence per item), not seen as a production outage; item 2 was
"never seen in P4 logs", item 11 is reachable only with in-process `LLM.collective_rpc` or dev mode.
- A host-local exception on a follower: the other hosts wait in collectives until the 300 s shutdown barrier, then
  SIGABRT, `EXIT 134`. Rank 0 can hang.
- A follower whose chips use ~20-70 KB more HBM raises `ValueError` on itself only (KV budget), and rank 0 hangs.
- A follower more than 256 messages behind waits forever on a deleted key: the whole server hangs silently.
- One failed send leaves a sequence hole and followers spin forever.

## Root cause
The hand-rolled broadcast had no failure propagation, no flow control and no acks (AUDIT items 2, 9, 10, 11):
- item 10: follower exceptions are never propagated (`spmd_multihost_executor.py:165`);
- item 9: per-host KV budget extrapolated from the host's chip 0, no cross-host minimum, slack under 1 block;
- item 2: no flow control, followers read keys rank 0 already deleted (`:75`, recv `:89-91`);
- item 11: `_Channel.send` bumps seq before pickle and set (`:73`).
Confirmed by the audit's verifiers (CONFIRMED status for 2, 10; PLAUSIBLE merged for 9).

## How it was attacked
- What worked: a multi-agent audit with independent verifiers against the code ([private notes: deepseek-v4-port]).
- Dead ends: none recorded.

## Fix
Specified by the audit: follower try/except writes an abort key to the coordinator KV store and calls `os._exit`; rank
0 runs an abort watcher; shorter timeouts; per-follower acks on broadcasts; `process_allgather` the minimum available
HBM on every host before sizing KV; serialize and set before bumping seq. Whether every fix landed: unknown.

## Cost
unknown. Related risk [estimate]: earlyoom prefers killing `python`, so a host-RAM kill of one rank would hang its
peers the same way (`notes/k6-ops.md` §5 item 2).

## Generalizable rule
Any multi-host control path needs failure propagation from day one: abort key in the coordinator KV + `os._exit` on
any exception, a rank-0 abort watcher, per-follower acks, fail-closed timeouts, and cross-host MIN of any per-host
budget. Each worker logs "rank r failed: reason" before peers time out.

## Evidence
- [private notes: deepseek-v4-port] items 2, 9, 10, 11
- [private notes: deepseek-v4-port]
- `ergo-private/notes/h2-moe-qwen.md` §1.9; `notes/LESSONS.md` §3 item 5; `notes/playbook-src/deepseek.md` #33
- Related: [008](008-one-host-missing-file-looks-like-tpu-wedge.md), [ops 010](../ops-pod-infra/010-inter-host-ports-blocked-by-firewall.md)
