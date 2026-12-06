---
id: INC-serve-2026-07-23-health-probe-not-on-serving-engine
title: Health probe said healthy but the serving engine died; the probe checked a different process (and /health 200 is not readiness)
date: 2026-07-23 / 2026-07-26
project: glm-5.x, other (side project, GPU)
tags: [symptom:silent-failure, layer:serving, layer:evaluation, hw:v4-64, hw:gpu, stack:jax, stack:vllm]
status: fixed
---

# Health probe checked a different engine than the one serving

## Context
- GLM-5.2 greenfield JAX engine on the v4-64 pod, long-context needle gates (gate3, gate4), 2026-07-23.
- GPU serving side project (vLLM).

## Symptom
- GLM gate4: the health probe ran in a separate driver process, so it never validated the serving engine. This
  retroactively explained why gate3 had died after a healthy probe.
- GPU serving side project: `curl /health` returned a blank 200 while the model was not yet ready to answer; the UI could appear before
  inference was ready.

## Root cause
The health signal was produced by something other than the instance that serves (a separate process, or an HTTP liveness
route that does not exercise the model). Confirmed in GLM by reading the gate orchestrator (`39634939`).

## How it was attacked
- What worked: code review of the gate orchestrator after gate4 v1 holes appeared.
- Dead ends: none recorded.

## Fix
- GLM: the serving engine verifies itself at load (manifest refusal); refused draws are protection events, not stage
  failures (`74ed4ba5`). See [016](016-done-markers-on-aborted-empty-arms.md) for the empty-depth half of the same commit.
- GPU serving side project: readiness = one short real `/v1/chat/completions` request with a reasonable output budget, checking non-empty
  content and a stop reason.

## Cost
GLM: gate3 run lost [reported]; hours unknown.

## Generalizable rule
A health check must run in the same process and instance that serves, and readiness means one real short completion with
non-empty content and a stop reason, not an HTTP 200 on `/health`.

## Evidence
- `glm-tpu @ 39634939` ("health-vs-depth engine hole discovered"), `@ 74ed4ba5`
- [private notes: side project] lines ~203-211 (no git history in that folder)
- `ergo-private/notes/playbook-src/glm.md` §20; `ergo-private/notes/h1-glm-family.md` item 42;
  `ergo-private/notes/LESSONS.md` §6 item 17
- Related: [015](015-health-flags-green-on-garbage-tokens.md), [016](016-done-markers-on-aborted-empty-arms.md)
