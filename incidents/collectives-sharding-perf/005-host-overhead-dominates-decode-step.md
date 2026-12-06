---
id: INC-coll-2026-09-19-host-overhead-dominates-decode-step
title: Decode wall time far above device step time; host prep, sampling, syncs and thread oversubscription ate the token budget
date: 2026-09-19 / open
project: glm-5.x, deepseek-v4.1, other
tags: [symptom:slow, layer:runtime, layer:serving, hw:v4-64, stack:jax, stack:vllm, stack:tpu-inference, stack:torch-xla]
status: mitigated
---

# Decode wall time far above device step time: host work ate the token budget

## Context
Three occurrences on `YOUR_TPU_NAME`:
1. GLM-5.2 native engine (WS32, 32 chips), 2026-09-19 perf campaign: per-token host votes and per-token uniform `device_put`.
2. DeepSeek-V4.1 on 24 chips over DCN, vLLM/tpu-inference v0.32.0 + SPMD executor, 2026-10-26.
3. Another tenant's torch_xla decode loop on v4 single chips, 2026-11: decode throughput vs plan.

## Symptom
1. GLM: 3 fleet votes per token and a sampling-uniform `device_put` on every token [reported].
2. DSV4.1: b1 step 151 ms = 28 ms host exec + 120 ms sample/wait vs a 78-80 ms device-only step; ~68 ms/token of engine
   host overhead [measured]. The Engram numba pool ran 240 threads at 13 ms/call = 50 ms host per step [measured].
3. Co-tenant: measured decode rates were several times below the planned rates; `steps_per_sync=4` gave nothing
   [reported].

## Root cause
1. Host round trips per token (votes, per-token uploads) serialize with the device step.
2. vLLM engine host path (prep/dispatch ~28 ms, logits/sampling/D2H ~40 ms [estimate]) plus thread oversubscription of a
   host-side numba pool.
3. UNVERIFIED: likely per-step host cost (lazy tracing of every op each step); not proven.

## How it was attacked
- What worked: flight recorder with host phases (engram_ms / exec_ms / sample_ms) vs device-only loop; derive host
  overhead as TPOT minus device step (never from a trace: the profiler inflated the inter-step gap 0.73 -> 4.24 ms on Qwen).
  Host-bound check: run tok/s at batch 1/8/32; if throughput grows ~linearly with batch, the host is the limit.
- Dead ends: `steps_per_sync=4` (co-tenant): no gain.

## Fix
1. GLM D4 "packed host loop": sampling uniforms placed on device once per request (a "uniform bank" indexed by position),
   one int32 result vector per step, votes/token 3 -> 2, per-token uniform `device_put` removed (source: "100 -> 0"): 13.3195 -> 14.0446-14.0451 wall tok/s (+5.44 %) on
   real weights [measured]; executable temp +512 bytes.
2. DSV4.1: `DSV41_ENGRAM_THREADS=16` -> 1.1-1.6 ms/call [measured] (private fork). The remaining ~68 ms
   is open: needs one jitted step with on-device sampling + async scheduling (blocked by host-side Engram rows).
3. Co-tenant: open; proposed a compiled step (dynamo / scan loop) and re-plan chip-hours from measured rates.

## Cost
DSV4.1: host work was ~45 % of the 151 ms b1 step [derived: ~68 of 151 ms]. Co-tenant: chip-hour plans several times too optimistic [reported].

## Generalizable rule
Keep the decode loop on device: no per-token host votes, uploads or syncs; sample on device with per-request RNG state.
Measure host overhead as TPOT minus device step, and classify host- vs device-bound with a batch sweep before sizing any budget.
Cap host thread pools explicitly.

## Evidence
- [private notes: glm-5.x]
- [private notes: deepseek-v4-port] §1, §2a, "Open problems" 1
- [private notes: co-tenant project]
- `ergo-private/notes/k1-glm-main.md` §B1; `ergo-private/notes/h2-moe-qwen.md` §2; `ergo-private/notes/k4-qwen.md` §1c; `ergo-private/notes/LESSONS.md` §5a item 1, §8 item 72
- Related: [002](002-dcn-psum-latency-floor-caps-decode.md), [018](018-host-sync-and-profiler-distort-timings.md)
