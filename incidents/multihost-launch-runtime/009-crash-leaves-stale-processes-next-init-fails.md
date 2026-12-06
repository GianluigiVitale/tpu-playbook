---
id: INC-mh-2026-06-18-crash-leaves-stale-processes-next-init-fails
title: After a crash, warm reuse of the cluster times out (ActorUnavailableError, 1800 s placement group, stale SliceBuilder)
date: 2026-06-18 / mitigated (full relaunch after any crash)
project: deepseek-v4, glm-5.x, qwen3.8-27b
tags: [symptom:hang, symptom:chip-held, symptom:crash, layer:runtime, layer:launcher, layer:serving, hw:v4-64, stack:vllm, stack:tpu-inference, stack:libtpu]
status: mitigated
---

# After a crash, warm reuse of the cluster times out

## Context
Multi-host vLLM + tpu-inference with the Ray executor on v4-64.
- deepseek-v4-port DSV4, WinoGrande n=500 on Base, 2026-06-18.
- glm-tpu, 2026-07-11 (rung 3 attempt 2) and 2026-07-30 (chain3 after chain2's messy death).
- Qwen3.8-27B (single host), 2026-10-03: GDN kernel halts.

## Symptom
- DSV4: scored ~16 min, then an HBM OOM from the auto-sized KV pool. Afterwards: persistent
  `ActorUnavailableError: Socket closed`, stale TPU-holding processes, and an ~1800 s placement-group-acquire timeout on
  warm reuse. Separately a flaky FP8-dequant build crash dropped the cluster to 28/32 chips.
- glm: "attempt 2 died separately at TPU init: stale SliceBuilder grpc after the wedged engine's SIGTERM"; on
  2026-07-30 sparse arms "died to a WEDGED TPU (SliceBuilder grpc - the leaked-engine landmine)".
- Qwen: after a core halt the process cannot use the TPU again; a new process can.

## Root cause
Leaked EngineCore / Ray placement group / TPU-holding processes survive the crash; `ray stop` did not reap the stale TPU
processes (`TPU already in use by pid ...`). The next init on the same cluster then waits on them. glm: the launcher's
stop-hygiene relaunch cleared it. DSV4 (2026-06-18): even killing EngineCore/RayWorkerWrapper on all 8 workers plus a
clean relaunch (`0.0/32.0 TPU`) still failed persistently with `ActorUnavailableError: Socket closed`; the log defers
to a fresh cluster or an owner pod reset (exact mechanism not root-caused).

## How it was attacked
- What worked: the launcher's stop-hygiene relaunch (glm). DSV4: prevention (`--num-gpu-blocks 32 --max-seqs 8` from
  the start of batched loglikelihood runs) and a fresh cluster.
- Dead ends: warm reuse after a crash (1800 s timeout); `ray stop` alone (left TPU processes); DSV4: all-worker process
  kill plus relaunch on the same cluster.

## Fix
Treat every crash as needing a full relaunch with a verified-clean stop (no `/dev/accel*` holder on any host). Cap the
KV pool explicitly in eval runs (`--num-gpu-blocks 32/64`). For kernel-halt bisection run each case in its own process
with `timeout` (Qwen `tests/microtests/run_gdn_bisect.sh`). Retry loop for the flaky build (relaunch if degraded).

## Cost
~1800 s per failed warm reuse [reported]; otherwise unknown.

## Generalizable rule
After any crash or halt, stop everything, verify per host that nothing holds the chips, and relaunch the whole cluster;
never reuse a warm cluster or process that has crashed.

## Evidence
- [private notes: deepseek-v4-port] ("post-OOM-wedge landmine"); `serving_recipe.md` landmines
- `glm-tpu` RESEARCH_LOG 2026-07-11 01:10 and 2026-07-30 05:30 (`git show a7293fd9^:docs/RESEARCH_LOG.md`)
- `ergo-private/notes/k4-qwen.md` §1d item 1; `notes/k3-deepseek.md` §1 item 9; `notes/u2-other-repos.md` (Ray path)
- `ergo-private/notes/playbook-src/deepseek.md` #19, #20
- Related: [011](011-orphaned-process-holds-chip-after-stop.md), [008](008-one-host-missing-file-looks-like-tpu-wedge.md)
