---
id: INC-proc-2026-07-08-fix-on-unexecuted-path
title: Fixes, hooks and flags landed on code the run never executes
date: 2026-07-08 (first seen, GLM) / open as a class
project: glm-5.x, deepseek-v4, other (co-tenant project, study-a)
tags: [symptom:silent-failure, symptom:wrong-output, layer:agent-workflow, layer:evaluation, hw:v4-64, hw:v6e, stack:vllm, stack:tpu-inference, stack:jax]
status: mitigated
---

# Fixes, hooks and flags landed on code the run never executes

## Context
vLLM + tpu-inference ports with several model paths (flax vs vLLM wrapper, compiled DAG vs worker), and research
harnesses with numerics flags. Agents patched or instrumented a function and validated it with a test that called that
function directly.

## Symptom
| Where, when | What happened |
|---|---|
| GLM DCP persistence fix, 2026-07-08 | A reviewer said "SHIP". The fix and its CPU test exercised `get_flax_model`, but `GlmMoeDsa` is in `_VLLM_PREFERRED_ARCHITECTURES` and is served via `VllmModelWrapper`, so the fix was a no-op for GLM. |
| tpu-inference fork (GLM-5.2 / DSV4 owner work; date unknown) | A profiling hook on `tpu_worker.execute_model` saw zero decode steps; the compiled-DAG path never calls it. Every remote capture route had failed on metal in 4 different ways first. |
| co-tenant project audit | An "fp32 head" flag gave the bf16 numbers to every digit. |
| study-a | A served "BF16" config silently used an `fp8_e5m2` KV cache. |
| DSV4 pure-DP serving | select/sample were precompiled only for `num_reqs % attn_data_size == 0`; the serving batch never matched, so the precompile was silently skipped. |

## Root cause
Validation proved that the patched function works, not that the production path calls it. Confirmed by tracing the
chain of custody (GLM), by counting hook sightings (fork), and by checking that output or program changed with the
flag (audit).

## How it was attacked
- What worked: a second reviewer tracing which wrapper serves the model (saved an ~18-minute pod build of a no-op);
  moving the hook to `tpu_runner.execute_model`; testing that each flag changes the compiled program or output.
- Dead ends: four remote trace-capture routes before the hook location was questioned.

## Fix
GLM fix redirected (`2c2c852e`). Hook moved (fork commits). Census asserts and "each numerics flag must
change the compiled program" (`LESSONS.md` §8 #29). Effective cache dtype logged in every receipt.

## Cost
GLM: a no-op pod build avoided (~18 min) [reported]. Others: unknown.

## Generalizable rule
Before validating on hardware, prove the production path runs the patched function: log or assert it at run time,
count hook sightings, and check that each flag changes the compiled program or the output.

## Evidence
- `glm-tpu` @ `2c2c852e`
- [private notes: tpu-inference fork] (as cited in `ergo-private/notes/playbook-src/qwen.md` D7)
- [private notes: co-tenant project]; [private notes: study-a] §3; [private notes: deepseek-v4-port] banner
- `ergo-private/notes/playbook-src/glm.md` §8; [private notes: shared-pod infra], §3; `ergo-private/notes/k3-deepseek.md` §3 item 4
- Related: [014](014-code-under-test-not-code-believed.md), [006](006-fail-open-gates.md)
