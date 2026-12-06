---
id: INC-xla-2026-06-17-serving-live-compile-launch-id-halt
title: Multi-host serving halts with "different launch id" because programs compile live after warmup
date: 2026-06-17 / 2026-06-19
project: deepseek-v4, qwen3.8-27b
tags: [symptom:hang, symptom:recompile, symptom:crash, layer:compiler, layer:runtime, layer:serving, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference, layer:collectives]
status: fixed
---

# Multi-host serving halts with "different launch id" because programs compile live after warmup

## Context
DeepSeek-V4-Flash on a v4-64 (8 hosts x 4 chips), vLLM LKG `a30addc7` + tpu-inference fork,
jax/jaxlib 0.10.1, libtpu 0.0.41, Ray executor. 5-shot loglikelihood scoring with prompt_logprobs, hybrid head-TP mesh
and pure-DP mesh. 2026-06-17 to 06-19.

## Symptom
Mid-serving, worker-3 loses a collective launch group and the run halts:
```
different launch id   (also seen as "unexpected peer")
```
Probabilistic: an n=20 run passes, n=100 halts. One host (worker-3) was a consistently slow compiler, ~21 s behind the
others, while the pod reported READY/HEALTHY. First guesses: a divisibility bug, non-degenerate seq_lens, host binary
skew, a bad worker.

## Root cause
Serving-region programs compiled HLO -> executable LIVE during serving, host-locally and staggered across hosts; the
slow host arrived with a launch id the group had moved past. Programs found compiling live:
`jit_convert_element_type` from an eager `logits.astype(f32)` (dominant, 12-16 per round), `jit_compute_logits_func`,
`jit__select_from_array_fn`, sample, rng split, an idempotent fp32->fp32 cast, a per-call `jax.jit(lambda)` reshard
of prompt logprobs, and `unpack_arrays` `jnp.split`.
Why precompile did not cover them:
- Every eager op on a device array is its own small program, compiled per new shape.
- The precompile ran on DUMMY inputs whose XLA-chosen layout differs from the real forward output: a lowering-cache
  HIT but a backend-compile MISS.
- A `copy_to_host_async`'d buffer has a memory kind/layout a precompile cannot reproduce.
- In pure-DP, select/sample were precompiled only for `num_reqs % attn_data_size == 0`; the serving batch never matched.
Confirmed by an `ExecutableCompileObserver` hooked at `jax._src.compiler.backend_compile_and_load` (traceback mode names
each call site), on a COLD `VLLM_XLA_CACHE_PATH`, which reproduced the live-compile class on a 4-chip sub-cube.

## How it was attacked
- What worked: per-host "Executable fingerprint" log forensics; the backend-compile observer counting compiles per
  serving step (not per whole log); cold-cache sub-cube repro; traceback mode to name racers; fixing them one by one.
- Dead ends:
  - "divisibility" and "non-degenerate seq_lens" hypotheses: falsified against source (the forward is jitted on avals
    and shardings only).
  - Precompiling the prompt-logprobs gather with matching sharding: still halted; fingerprints differed (c13c5b13
    precompiled vs 3e417347 at runtime).
  - `JAX_SHARE_BINARY_BETWEEN_HOSTS=1`: insufficient alone; h2 notes it made halts worse (fatal core halt).
  - A chained precompile declared "KEYSTONE COMPLETE" after one n=20 pass: overclaim, retracted after n=100 halted.
  - Precompiling the reshard on dummy fields at large buckets: reproducible SIGSEGV at init, reverted.
  - `VLLM_XLA_CHECK_RECOMPILATION` / ForbidCompile: hooks the lowering cache, blind to layout-driven backend compiles.
  - A whole-log compile histogram: mixed init compiles (`jit__allocate` 343x) with serving compiles.
  - Recycling worker-3: ruled out by the owner.

## Fix
Head-TP + `enforce_eager=False` so the backbone precompiles; feed the REAL forward output to
`_precompile_gather_logprobs` (fork commit); route the eager casts through one cached `_to_float32_fn` used by both
serving and precompile ([fork commit]); precompile `unpack_arrays` split ([fork commit]); fold the prompt-logprobs all-gather
inside the already precompiled gather program with `with_sharding_constraint(P())` ([fork commit]). Observer: [fork commit].
Serving backend compiles went 9 -> 5 -> 2 -> 1 -> 0 [measured, sub-cube]; "race closed by construction".

## Cost
About 3 days and ~15+ pod runs; each 32-chip cold warmup took 13-38 min [reported]. Second occurrence (Qwen3.8-27B,
single host, 2026-10): runtime compiles landed in TTFT, one c64 benchmark had p99 TTFT 6.5 s, so benchmarks now warm up
first [reported].

## Generalizable rule
On multi-host TPU serving, any backend compile after READY is a potential hang. Count backend compiles (not
lowering-cache misses) per serving step, enumerate the whole serving program set, AOT-compile it on real producer
outputs, and allow host code only to call precompiled executables and `device_get` replicated outputs.

## Evidence
- [private notes: tpu-inference fork]
- [private notes: deepseek-v4-port]
- `ergo-private/notes/playbook-src/deepseek.md` §14, §15; `notes/k3-deepseek.md` §3 items 1-4, §5;
  `notes/k4-qwen.md` §1d item 7, §3 item 4; `notes/h2-moe-qwen.md` §1.2; `notes/LESSONS.md` 3.3, 3.4, 8.35, 8.36
- Related: [002](002-persistent-cache-zero-hits-on-followers.md), [009](009-involuntary-spmd-remat-logits-multihost-halt.md),
  [024](024-lowering-records-miss-production-programs.md)

## Second report of the same event (formerly mh-005)

This event was filed twice in the working notes, once as mh-005 (Multi-host serving halts with "different launch id" on one slow host (live compiles after warmup)). The second report is kept below, unedited apart from heading levels and links.

### Context
DeepSeek-V4-Flash, 5-shot loglikelihood on 32 chips (v4-64, 8 hosts), vLLM LKG `a30addc7` + tpu-inference fork,
jax 0.10.1, libtpu 0.0.41, Ray executor. Hybrid mesh (head-TP, model>1) and pure-DP. 2026-06-17..19.

### Symptom
The run halts mid-serving; worker-3 loses a collective launch group: `different launch id`. Probabilistic: n=20
passes, n=100/200 halts. It is not a timeout, so raising timeouts does nothing. The pod reported READY/HEALTHY.
First guesses (all wrong): "divisibility", a head-TP numerics bug, "non-degenerate seq_lens matter".

### Root cause
Serving-time programs (compute_logits, select, sample, rng split, fp32 casts, the prompt-logprobs reshard,
`unpack_arrays` `jnp.split`, per-call `jax.jit(lambda y: y, out_shardings=...)`) were compiled LIVE during serving.
Their XLA input layout differed from the dummy-input precompile: a lowering-cache hit but a backend-compile miss. Each
host compiled on its own; worker-3 was a consistently slow compiler (~21 s stagger) and arrived with a launch id the
group had moved past. Confirmed by per-host "Executable fingerprint" logs (c13c5b13 precompiled vs 3e417347 at runtime)
and by a hook on `jax._src.compiler.backend_compile_and_load` that named every racer.

### How it was attacked
- What worked:
  1. Per-host executable-fingerprint forensics; the last `impure_hlo_parallel_compile is DISABLED. jit_<name>` line per
     host names the racing program.
  2. `ExecutableCompileObserver` on `backend_compile_and_load` (gate `DSV4_OBSERVE_COMPILES`, modes count/raise/
     traceback). `VLLM_XLA_CHECK_RECOMPILATION` (ForbidCompile) hooks only the lowering cache and was blind to this.
  3. A cold `VLLM_XLA_CACHE_PATH` reproduced the live-compile class on the 4-chip sub-cube.
- Dead ends:
  - Precompiling the prompt-logprobs gather with matching sharding: still halted (fingerprints differed).
  - `JAX_SHARE_BINARY_BETWEEN_HOSTS=1`: insufficient; LESSONS records it made halts worse. glm-tpu had made it a
    launcher default on 2026-07-07 after one clean run and retracted it the same day (the real cause there was a
    kernel OOB, see Related).
  - "KEYSTONE COMPLETE" declared on one n=20 pass; retracted after n=100 halted ([private commit]).
  - Precompiling the reshard on dummy fields at large buckets: reproducible SIGSEGV at init, reverted.
  - Recycling worker-3: ruled out by the owner ("FIX don't PATCH").

### Fix
Head-TP with `enforce_eager=False` so the backbone precompiles; feed the REAL forward output to
`_precompile_gather_logprobs`; precompile the fp32 cast and the `unpack_arrays` split; fold the prompt-logprobs
all-gather inside the jitted gather (`with_sharding_constraint(P())`). Serving compiles 9 -> 5 -> 2 -> 1 -> 0; an n=200
Base table (chunked single-sequence recipe) ran with 0 serving compiles and 0 halts [reported]. Fork commits.

### Cost
About 3 days and 15+ pod runs; each 32-chip cold warmup took 13-38 min [reported].

### Generalizable rule
On multi-host TPU any backend compile after warmup is a potential halt. Count backend compiles (not lowering-cache
misses) per serving step, make any compile after READY a loud error, precompile with real layouts, log per-host compile
time, and require 3 consecutive clean runs at target n before calling a probabilistic halt fixed.

### Evidence
- [private notes: deepseek-v4-port] §5 and L392-396; private commits
- [private notes: deepseek-v4-port] §7, A.3, Appendix B (n=200 table, 0 halts)
- [private notes: tpu-inference fork] (observer)
- `glm-tpu @ 5af5f256` (JAX_SHARE_BINARY default), `@ 43cff961` (docs/06 RCA)
- `ergo-private/notes/playbook-src/deepseek.md` #14; `notes/k3-deepseek.md` §1, §5; `notes/h2-moe-qwen.md` §1.2; `notes/LESSONS.md` §3 items 3-4, 35-36
- Related: [006](../multihost-launch-runtime/006-forced-remat-launch-group-desync.md), [002](002-persistent-cache-zero-hits-on-followers.md),
  [020](../multihost-launch-runtime/020-interleaved-worker-all-output-misattributed-hosts.md); kernel OOB halt at kv_len 512 (glm-tpu, filed under kernels-pallas-mosaic)
