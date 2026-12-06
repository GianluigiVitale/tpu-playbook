---
id: INC-serve-2026-06-02-previous-engine-still-holds-tpu-hbm
title: A second vLLM engine failed at init ("Engine core initialization failed" / HBM cap exceeded by 0.03 GiB) because the previous engine had not released the TPU
date: 2026-06-02 / 2026-08-31
project: mxu-numerics, qwen-flash-v6e
tags: [symptom:crash, symptom:chip-held, symptom:oom-hbm, layer:serving, layer:runtime, hw:v5e, hw:v6e, stack:vllm, stack:tpu-inference, stack:jax]
status: mitigated
---

# A second engine failed because the previous one still held the TPU

## Context
- mxu-numerics AdvBench oracle script on v5e/v6e, vllm 0.20.0, several vLLM generations started back-to-back as
  subprocesses, 2026-06-02.
- qwen-flash-v6e selected-ID v1 acquisition on v6e-8: an instrumented and a baseline engine created one after the other in ONE
  process, 2026-08-31.

## Symptom
```
Engine core initialization failed
```
on rapid successive generations (mxu), and

```
ValueError: total_hbm_used_gb=3.15GiB exceeds total_hbm_limit_cap_gb=3.12GiB by 0.03GiB
```
for the second engine in the same process (qwen-flash-v6e).

## Root cause
The previous engine had not released the TPU device (separate processes started too fast) or its HBM (same process: JAX/TPU
memory of the first engine lifetime was still allocated). Confirmed by the fixes: a release gap and one engine per process
removed the failures.

## How it was attacked
- What worked: serializing TPU processes; isolating engine lifetimes into fresh worker processes.
- Dead ends: none recorded.

## Fix
- mxu: `sleep 15` between vLLM subprocesses (`4095980`); rule ONE TPU process per VM; `flock ~/.tpu_queue.lock` in
  `scripts/tpu_queue.sh` / `v5e_resume.sh`, inherited by every child (commit for the lock: unknown); workflow sub-agents
  never import jax.
- qwen-flash-v6e: one engine per fresh worker process ([private commit] "Isolate selected ID engine lifetimes").
- Related lifecycle failures filed elsewhere (multihost-launch-runtime): vLLM-TPU teardown hang holding the TPU, and an
  unscoped `VLLM::EngineCore` reaper that killed a live engine ([mh-013](../multihost-launch-runtime/013-unscoped-kill-hit-wrong-process.md),
  [mh-010](../multihost-launch-runtime/010-engine-teardown-hang-holds-tpu.md)).

## Cost
Unknown [no number in sources].

## Generalizable rule
Run each engine configuration in its own process, serialize TPU-owning processes per host with a lock, and leave a release
gap (or verify no `/dev/accel*` holder) before the next engine starts. TPU memory is not reliably released inside a process.

## Evidence
- [private notes: mxu-numerics] §6; [private notes: mxu-numerics] "TPU rules"
- [private notes: qwen-flash-v6e]
- `ergo-private/notes/playbook-src/mxu.md` §3; `ergo-private/notes/playbook-src/ops-infra.md` §22;
  `ergo-private/notes/playbook-src/qwen.md` §A13
