---
id: INC-mh-2026-06-02-engine-teardown-hang-holds-tpu
title: vLLM-TPU process does not release the TPU at exit (teardown hang; back-to-back start fails "Engine core initialization failed")
date: 2026-06-02 / 2026-10-08
project: mxu-numerics, deepseek-v4.1
tags: [symptom:hang, symptom:chip-held, symptom:crash, layer:runtime, layer:serving, hw:v5e, hw:v6e, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: mitigated
---

# vLLM-TPU process does not release the TPU at exit

## Context
- mxu-numerics, vllm 0.20.0 on v5e, AdvBench oracle script running vLLM subprocesses back to back, 2026-06-02.
- mxu-numerics, vllm-tpu 0.31.0 on v6e-4, SERV-01 R1 (2257 prompts, TP=4), 2026-10-08.
- deepseek-v4-port V4.1 (v4), teardown aborts: exit 134 after a PASS ([private notes: deepseek-v4-port]).

## Symptom
- 2026-06-02: `Engine core initialization failed` on rapid successive generations.
- 2026-10-08: outputs were written but the process never exited; the TPU stayed held, so the next arm could not open it.
- V4.1: `EXIT 134` at interpreter finalization after the gate passed.

## Root cause
- Back-to-back: the previous process had not yet released the TPU device.
- Teardown: the vllm-tpu engine-core teardown hangs at interpreter exit (upstream behaviour; not root-caused further).

## How it was attacked
- What worked: outputs were already atomically renamed, so teardown was not needed; skip it.
- Dead ends: none recorded.

## Fix
- `sleep 15` between vLLM subprocesses (mxu-numerics 4095980); one TPU process per VM under `flock ~/.tpu_queue.lock`
  inherited by every child (`scripts/tpu_queue.sh`, `v5e_resume.sh`).
- `_hard_exit()` in [private notes: mxu-numerics]: `llm.llm_engine.engine_core.shutdown()`, flush, `os._exit(0)`; the
  wrapper `scripts/run_serv01.sh` reaps leftover `VLLM::EngineCore` (mxu-numerics b0718f2; reaper later scoped, see 013).
- Record the gate result before teardown and classify the teardown rc separately (LESSONS §3 item 17).

## Cost
One stalled arm, about 1 h (2026-10-08) [reported].

## Generalizable rule
Write outputs atomically, record the result, then shut the engine down explicitly and `os._exit(0)`; serialize TPU
processes per host with a lock and wait until no process holds `/dev/accel*` before the next one.

## Evidence
- [private notes: mxu-numerics] §6; [private notes: mxu-numerics] "TPU rules"
- [private notes: mxu-numerics] 2026-10-08 SERV-01 entry (~L128); [private notes: deepseek-v4-port] L19, L48
- `ergo-private/notes/playbook-src/mxu.md` #1, #3; `playbook-src/ops-infra.md` #22, #23; `notes/h3-mxu-misc.md` items 18-19
- Related: [011](011-orphaned-process-holds-chip-after-stop.md), [013](013-unscoped-kill-hit-wrong-process.md)
