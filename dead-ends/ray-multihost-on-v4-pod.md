---
id: DE-ray-multihost-on-v4-pod
title: vLLM + Ray multi-host executor on the shared v4-64 pod
date: 2026-06/07 (DeepSeek-V4, GLM); 2026-10-26 (DeepSeek-V4.1)
projects: [deepseek-v4, deepseek-v4.1, glm-5.x]
tags: [layer:launcher, layer:runtime, layer:network, hw:v4-64, stack:vllm, stack:tpu-inference]
verdict: dead on this pod (firewall, flakiness, latency); works on v5e-16 for TP=16 serving
---

# vLLM + Ray multi-host on the v4-64

## The idea
The standard vLLM multi-host path: Ray cluster across 8 hosts, RayDistributedExecutor, compiled DAG.

## What was tried
DeepSeek-V4-Flash and GLM-5.2 on Ray across 32 chips (June-August 2026); V4.1 attempted Ray again in October.

## Why it failed
- Firewall: the pod VPC passes only ssh and TPU ports (8470/8471/8474/8476 plus one service port); old Ray rules targeted old pod tags
  and were orphaned when the pod was recreated.
- Flakiness: ~60 % of builds hit an FP8-dequant crash that dropped nodes (32 -> 28 chips); after any crash, warm reuse
  hit an 1,800 s placement-group timeout; an HBM-OOM wedged the pod with stale TPU processes `ray stop` did not reap.
- Env: Ray carries only `VLLM_*` plus an allow-list, so `DSV4_*` env vars never reached workers.
- Speed: GLM on vLLM + Ray reached ~3.3 tok/s.

## Cost
Days across DSV4 and GLM; each crash needed a full relaunch. [reported]

## Revisit only if
A pod where you control firewall rules and nobody else runs. Replacements that worked: a Ray-free SPMD executor that
broadcasts calls through the JAX coordination-service KV store on ports 8474/8471 (`executors/spmd_multihost_executor.py`,
`TPU_MULTIHOST_BACKEND=spmd`; add acks, failure propagation and fail-closed timeouts, audit items 2/10/11), or a native
JAX engine with explicit `jax.distributed.initialize`. Ray TP=16 did work on a 4-host v5e-16 (study-a).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incidents 12, 19, 20, 33; "Dead ends" (Ray on V4.1)
- `ergo-private/notes/playbook-src/glm.md` incident 16; `ergo-private/notes/k3-deepseek.md` §3 item 9
- [private notes: shared-pod infra] (ports); `ergo-private/notes/LESSONS.md` §5b
