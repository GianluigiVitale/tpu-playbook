---
id: INC-xla-2026-08-29-hlo-dump-missing-backbone-cache-on
title: HLO dump had 1,447 files but no model backbone, because the compile cache was on (and XLA_FLAGS were rewritten)
date: 2026-08-29 / 2026-08-30
project: qwen-flash-v6e, mxu-numerics
tags: [symptom:silent-failure, layer:compiler, layer:evaluation, hw:v6e, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: fixed
---

# HLO dump had 1,447 files but no model backbone, because the compile cache was on (and XLA_FLAGS were rewritten)

## Context
qwen-flash-v6e (Qwen3.8-Flash-Next-FP8) public-runner optimized-HLO acquisition on v6e-8, vLLM LKG `d626108` +
tpu-inference `de4362d`, JAX 0.11.0.dev20260618, libtpu 0.0.45. 2026-08-29/30.

## Symptom
- 1,447 dumped files, none containing the decoder backbone, a dot, or a TPU custom call.
- A strict flag check failed: `--xla_cpu_max_isa=AVX2` appeared in `XLA_FLAGS` after process start.

## Root cause
1. With vLLM's persistent compile cache enabled, the step function was a cache hit, was not recompiled, and so was never
   dumped. Confirmed by a cache-disabled run in which the backbone appeared.
2. tpu-inference prepends `--xla_cpu_max_isa=AVX2` to `XLA_FLAGS` at import, so the initial flags are not the effective ones.

## How it was attacked
- What worked: a cache-disabled acquisition (`VLLM_DISABLE_COMPILE_CACHE=1`); the backbone is in
  `module_*.jit_step_fun_impl.*.after_optimizations.txt`.
- Dead ends: acquisitions v1..v4 with the cache on. In the cache-disabled successor every gate passed except the
  predeclared literal `backbone_dot_present`.

## Fix
Dump with every compile cache disabled (vLLM + JAX persistent); look for `jit_step_fun_impl`; compare against the
effective flags read inside the process. The mxu cluster's dump tool applies the same rule and also gates that dump
flags change no output ([private notes: mxu-numerics]).

## Cost
~1 day across 4 acquisition versions [reported].

## Generalizable rule
To dump HLO, disable every compile cache (a cache hit skips the dump), check the dump actually contains your model's
main program, and record the effective `XLA_FLAGS`/`LIBTPU_INIT_ARGS` from inside the process.

## Evidence
- [private notes: qwen-flash-v6e] ("Preserve public HLO acquisition negative"), [private commit] ("Preserve cache-disabled public HLO
  outcome"); [private notes: qwen-flash-v6e]
- [private notes: mxu-numerics] L391 (cache disabled: "a cache hit would skip the dump"), L23
  (`matches_committed_replay`: dump flags did not change results), L26-31 and L62-67 (dump flags) (h3 §C item 15)
- `notes/playbook-src/qwen.md` A7 and dead ends; `notes/k4-qwen.md` §2b item 11; `notes/h3-mxu-misc.md` §C item 15;
  `notes/LESSONS.md` 6.15
- Related: [003](003-compile-cache-dir-key-hygiene.md), [020](020-debug-observer-changes-executable.md)
