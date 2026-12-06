---
id: INC-load-2026-06-18-auto-sized-kv-pool-fills-chip
title: An eval scores for 16 minutes, then dies with HBM OOM; the auto-sized KV pool had taken the chip's headroom
date: 2026-06-17 / 2026-06-18 (recipe: always cap the pool)
project: deepseek-v4, glm-5.x
tags: [symptom:oom-hbm, symptom:crash, symptom:hang, layer:serving, layer:runtime, hw:v4-64, stack:vllm, stack:tpu-inference]
status: mitigated
---

# An eval scores for 16 minutes, then dies with HBM OOM; the auto-sized KV pool had taken the chip's headroom

## Context
vLLM + tpu-inference on v4-64. When `num_gpu_blocks` is not given, the KV pool is sized automatically from free HBM.
- DeepSeek-V4-Flash: hybrid mesh work (2026-06-17) and a WinoGrande n=500 run on the Base model (2026-06-18).
- GLM-5.2: 128K fit checks (2026-07-09), see [018](018-hbm-fragmentation-not-capacity.md).

## Symptom
- DSV4 WinoGrande: scored for about 16 min, then HBM OOM. Afterwards: persistent `ActorUnavailableError: Socket closed`,
  stale TPU-holding processes, and an ~1800 s placement-group-acquire timeout on warm reuse [reported].
- DSV4 hybrid mesh: the KV pool auto-sized to fill the chip, ignoring `gpu_memory_utilization` [reported].
- GLM: the auto pool sized itself to 1,796,703 tokens at gmu 0.92 and fragmented the arena for compile scratch [reported].

## Root cause
The auto-sized pool consumes headroom that later programs need (larger prefill buckets, compile scratch), so the failure
appears only when a long-enough request arrives, minutes into a run. The post-OOM wedge was leaked EngineCore /
placement-group / TPU processes (see multihost incident below). Under the DSV4 hybrid mesh the auto-sizing did not honor
GMU (a runner-sizing artifact, per `docs/12` increment 1).

## How it was attacked
- What worked: logging the pool size in tokens at startup; capping it explicitly.
- Dead ends: lowering `gpu_memory_utilization` alone (inert once the pool is overridden on GLM; ignored under the DSV4 hybrid mesh).

## Fix
Cap the pool from the start: recipe `--num-gpu-blocks 32/64` for DSV4 evals (deepseek-v4-port), GLM
`num_gpu_blocks_override` ~258-300 blocks for 128K. Do a full cluster relaunch after any crash.

## Cost
DSV4: one 16-min eval run plus a wedged cluster needing relaunch [reported]. GLM: part of ~1 day (see 018).

## Generalizable rule
In eval and gate runs, size the KV pool explicitly from a computed budget (and log it in tokens); never let it auto-fill
the chip. Treat every HBM OOM as needing a full relaunch.

## Evidence
- [private notes: deepseek-v4-port] ("post-OOM-wedge landmine", 2026-06-18); [private notes: deepseek-v4-port] landmines
- [private notes: deepseek-v4-port] increment 1 note
- `glm-tpu/docs/RESEARCH_LOG.md @ a7293fd9^` 2026-07-09 09:20
- `ergo-private/notes/playbook-src/deepseek.md` §20; `notes/k3-deepseek.md` §3 item 9
- Related: [multihost-launch-runtime/009](../multihost-launch-runtime/009-crash-leaves-stale-processes-next-init-fails.md),
  [018](018-hbm-fragmentation-not-capacity.md), [serving-api-engine/012](../serving-api-engine/012-kv-cache-budget-miscounted.md)
