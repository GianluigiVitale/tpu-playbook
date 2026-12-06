---
id: INC-proc-2026-06-17-premature-root-cause
title: A root cause was declared from one clean run or a plausible story, then retracted
date: 2026-06-17 (first seen, DSV4) / open as a class
project: deepseek-v4, glm-5.x
tags: [symptom:crash, symptom:hang, symptom:wrong-output, layer:agent-workflow, layer:evaluation, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# A root cause was declared from one clean run or a plausible story, then retracted

## Context
Multi-host serving and accuracy debugging on the v4-64 pod (32 chips), vLLM + tpu-inference fork, jax 0.10.1,
libtpu 0.0.41. Failures were probabilistic or config-dependent, and each pod run cost 13 to 38 minutes of cold warmup.

## Symptom
| Where, when | Declared cause | Real cause |
|---|---|---|
| DSV4 worker-3 "different launch id" halt, 2026-06-17 to 06-19 | (a) "divisibility"; (b) precompile the prompt-logprobs gather; (c) `JAX_SHARE_BINARY_BETWEEN_HOSTS=1`; (d) "KEYSTONE COMPLETE" after one n=20 pass, retracted when n=100 halted ([private commit]); (e) non-degenerate seq_lens; a "6-approach genuine wall" | Live HLO compiles during serving whose layouts differed from the dummy-input precompile; the slow-compiling host lost the next collective's launch group. |
| DSV4 MMLU 25 vs 88.7, 2026-06-19 | Head-TP numerics, long context, multi-request | Chunked prefill dropped cross-chunk attention. |
| GLM batched-serving core halt, 2026-07-07 | Host binary skew; `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` declared the fix after one clean run and made a launcher default (`5af5f256`); retracted the same day as "a Ray-dedup artifact plus composition luck" | Out-of-bounds read in the `mla.v2` `pack_new_kv` kernel at the first 512-page crossing (fork commit). |
| GLM engine lottery, 2026-07-19 | Guard-2 trip, "conviction" announced at 06:55 | Guard false positive, believed for 4 h (see [033](033-guard-false-positives-believed.md)). |

## Root cause
Hypotheses were closed without a mechanism or a replicated A/B, and probabilistic failures were "fixed" at a smaller n
than the failing one. Confirmed by each retraction (n=100 halts after the n=20 pass; the OOB found by review round 7).

## How it was attacked
- What worked: building the missing detector instead of trying more variants. DSV4: per-host executable fingerprints,
  an `ExecutableCompileObserver` hooked at `backend_compile_and_load` (the lowering-cache check cannot see backend
  compiles), and a cold-cache repro on a 4-chip sub-cube. DSV4 MMLU: a runner-vs-runner diff across configs. GLM: a
  read-only RCA that re-framed the trigger as the request-FINISH step, then independent review.
- Dead ends: the (a) to (e) list above, plus recycling worker-3, which the owner ruled out ("FIX don't PATCH").

## Fix
DSV4: precompile on real layouts; serving compiles went 9 to 0 (fork commits).
GLM: OOB fix with a kv_len 511/512/513 test; GSM8K n=32 then ran clean at 32.9 tok/s aggregate [reported].
Process: three consecutive clean runs at the failing size before closing a root cause (`LESSONS.md` §8 #36).

## Cost
DSV4 race: about 3 days and 15+ pod runs [reported]. DSV4 MMLU: about 2 days [reported]. GLM halt: about 1 day and
several pod runs, and a wrong fix became a launcher default [reported].

## Generalizable rule
One clean run after a config flip is not a root cause. Close only with a mechanism or a replicated A/B at the failing
n (three consecutive clean runs), and when stuck, build the detector that would show the cause rather than trying
another variant.

## Evidence
- [private notes: deepseek-v4-port] LATEST-4..7
- `glm-tpu` @ `43cff961` (docs/06), `5af5f256`, `6c2b1580`; RESEARCH_LOG 2026-07-07 12:40 and 15:05 (`git -C glm-tpu show a7293fd9^:docs/RESEARCH_LOG.md`)
- `ergo-private/notes/playbook-src/deepseek.md` §14, §16; `playbook-src/glm.md` §3, §11; `ergo-private/notes/k3-deepseek.md` §3 item 1; `ergo-private/notes/LESSONS.md` §7 #8
- Related: [010](010-instrument-misread-as-signal.md), [033](033-guard-false-positives-believed.md), multihost and kernel incidents in [../multihost-launch-runtime/](../multihost-launch-runtime/) and [../kernels-pallas-mosaic/](../kernels-pallas-mosaic/)
