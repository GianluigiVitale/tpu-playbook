---
id: INC-xla-2026-10-25-narrow-minor-dim-relayout-copies
title: Arrays with a minor dimension below 128 lanes get whole-array relayout copies (KV-sized temps, per-step copies)
date: 2026-10-25 (deepseek-v4.1) ; 2026-10-03 (qwen rope table) / 2026-10-26 (v4.1 fixed); qwen fix applied, gain unmeasured
project: deepseek-v4.1, qwen3.8-27b
tags: [symptom:oom-hbm, symptom:slow, layer:compiler, hw:v4, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: fixed
---

# Arrays with a minor dimension below 128 lanes get whole-array relayout copies (KV-sized temps, per-step copies)

## Context
- DeepSeek-V4.1 bring-up on 4 v4 chips (P1/P2 lanes), vLLM runner with a mini config whose head_dim is 64, jax 0.11.2,
  libtpu 0.0.48, 2026-10-25/26.
- Qwen3.8-27B decode profiling on a v4-8 host, vllm-tpu 0.30.0, 2026-10-03: rope table `bf16[1M,64]`.

## Symptom
- DSV4.1 P1: prefill `CompileTimeHbmOom` (15.37 GiB x2) at gmu 0.5 and 53.79 GB of decode temporaries; the runner gates
  passed only with `DSV4_NUM_GPU_BLOCKS=256 DSV4_GMU=0.05`. Decode at default gmu: compile OOM 38.43G.
- Qwen: the decode trace shows a per-step copy of the rotary table `bf16[1048576,64]`, 0.253 ms/step [measured].

## Root cause
- DSV4.1 (two causes, both confirmed by probes): (2a) KV 2x over-allocation: the packed MLA layout aligns head_dim 64 to
  128, so the TPU page was 2x the planner page. (2b) Decode temporaries scaled with KV: a flat reshape of every cache per
  step plus a gather from a cache with minor dim < 128 relayouts the whole array (`probe_donate2.log`: head_dim 64 ->
  temp 15.37 GiB; head_dim 128/512 -> temp 0; scatter always in place, alias 100%).
- Qwen: narrow (64-wide) minor dimension; XLA chose a transposed layout for the table, as described in
  tpu-inference `envs.py` for `ROPE_CACHE_ROW_MAJOR`.

## How it was attacked
- What worked: a donation/layout probe sweeping head_dim (64 vs 128/512); profile breakdown of per-step copies
  (Qwen: "copy / layout" 2.05 ms of a 21.87 ms b1 step, 1.39 ms in the kept S3 config).
- Dead ends: running gates with a tiny gmu / block override (a workaround, not a fix).

## Fix
- DSV4.1 ([fork commit]): caches are plain `[blocks, states, width]` arrays; `(page, offset)` scatter/gather on
  the donated 3-D array; width padded to 128 lanes; `physical_kv_scale()` sums TPU bytes over distinct physical slots and
  init raises if arrays exceed the budget. Decode at default gmu: compile OOM 38.43G -> PASS; mini at gmu 0.5 61.48 GiB
  allocated vs 61.49 budget (was 2 x 61.5) [measured].
- Qwen: `ROPE_CACHE_ROW_MAJOR=1` sets row-major layout at load (2x HBM for that buffer, ~256 MiB), added to the
  compile-cache hash. PERF.md §4 labels it an "untested recommendation" (expected gain ~0.25 ms/step, ~1.3% at b1
  [estimate]); it was later included in the W8A16 server settings (STATUS 2026-10-04) but its gain was never measured
  alone. The b1 21.9 -> 18.65 ms gain (S3) came from other knobs (`MIN_TOKEN_BUCKET=16`, f32 mamba conv state, prefix
  off), not from this flag.

## Cost
DSV4.1: P1 gates blocked until P2 [reported]. Qwen: 0.253 ms/step copy [measured]; fix gain ~0.25 ms/step [estimate].

## Generalizable rule
Keep the minor (lane) dimension of large or per-step-touched arrays a multiple of 128; avoid flat reshapes of caches in
the step. When temps scale with KV size, sweep the minor dim in a probe and read `memory_analysis()` before trusting a
gmu/block workaround.

## Evidence
- [private notes: deepseek-v4-port] L14-23 (2a/2b causes and fix); [private notes: deepseek-v4-port] L13-15
- [private notes: Qwen3.8-27B] §1 (S3), §2 (step table), §4; `docs/STATUS.md`
  2026-10-04 W8A16 entry; [private commit]
- `notes/playbook-src/deepseek.md` §31; `notes/h2-moe-qwen.md` §2 table ("Narrow table layout copy")
- Related: [011](011-xla-kv-cache-copy-compile-time-oom.md), [013](013-lax-scan-stacked-weight-slice-copies.md),
  [027](027-copy-census-misattributed-layout-fix-missed.md) (attribute each copy before designing a layout fix)
