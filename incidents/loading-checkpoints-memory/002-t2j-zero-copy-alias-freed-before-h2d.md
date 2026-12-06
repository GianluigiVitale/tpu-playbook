---
id: INC-load-2026-07-18-t2j-zero-copy-alias-freed-before-h2d
title: Per-host, per-launch NaN/Inf or garbage in loaded weights (~56 % of launches); DSV4 builds crashed silently in the dequant phase (~60 %)
date: 2026-06-19 (DSV4 flaky crash first seen) / 2026-07-18 (t2j alias fixed in the fork)
project: glm-5.x, deepseek-v4
tags: [symptom:nan, symptom:crash, symptom:silent-failure, layer:loader, layer:runtime, hw:v4-64, stack:tpu-inference, stack:jax, stack:vllm]
status: fixed
---

# Per-host, per-launch NaN/Inf or garbage in loaded weights; DSV4 builds crashed silently in the dequant phase

## Context
vLLM + tpu-inference fork, torchax path (torch CPU tensors converted to JAX with `t2j`), jax 0.10.1 / libtpu 0.0.41,
v4-64 (8 hosts). Two occurrences of the same class:
- DeepSeek-V4-Flash Base, 32 chips, Ray, Run:ai streamer load with on-device FP8 dequant (deepseek-v4-port, 2026-06-19/20).
- GLM-5.2-FP8, same load stack, during the engine-lottery hunt ([001](001-fused-fp8-indexer-weight-zeroed-at-load.md)), 2026-07-18.

## Symptom
- DSV4: silent worker death after `moe_weights.py:255 w13_weight_w3 shape after padding (256,4096,2048)`, then
  `connection error code 2/EOF`; no flushed error, no dmesg OOM; the cluster drops to 28/32 chips; ~60 % of builds,
  6/6 fine earlier [reported]. Suspected at the time: HBM fault / SIGSEGV at an HBM-marginal fit.
- GLM: per-host NaN/Inf corruption of loaded weights in contiguous granules at init, 9/16 launches (56 %) [reported].

## Root cause
`t2j` handed JAX a zero-copy view of torch storage (`t.view(uint8).numpy()` / `tensor.numpy()`). `jnp.asarray` keeps
that host buffer as the source of the asynchronous H2D DMA until the transfer completes, but the loader then freed it
(`_free_cpu_storage` / `resize_(0)`; streaming-loader slab reuse or munmap are the same hazard). Page reused -> silent
garbage; page unmapped -> SIGSEGV. Found by reading code (owner's "corpus-first" re-read, 2026-07-18 05:30), not by an
experiment. The unification with the DSV4 crash is by mechanism and matching rates (~60 % vs 56 %); the DSV4 crash
itself was never root-caused on its own [reported].
Run:ai streamer concurrency was exonerated (32 vs 8: 3/8 vs 6/8 corrupt).

## How it was attacked
- What worked: code reading of the t2j branches; a must-fail-first alias test (3 boundary-alias failures on pristine ->
  10/10 with the fix); adversarial review of the validation.
- Dead ends: DSV4 retry loop and `DSV4_SHARD_ATTN=1` (frees ~8 GiB/chip) made loads more reliable but did not explain
  the crash; the crash confounded other A/B tests (one session wrongly blamed an unrelated change).
  GLM: the first validation pooled instrument-mismatched arms and swung from "did not work" to "gate path open"; review
  showed matched-only 1/3 vs 9/16 (p=0.46, n.s.). The t2j race was real but NOT the primary cause of the GLM corruption.

## Fix
Eager private host copy in both t2j branches, 4 direct-import bypass reroutes, alias-free handoff test
(fork commit, 2026-07-18). Four sibling alias sites were found off the GLM path. Post-load guards added alongside:
`GLM_LOAD_NAN_CHECK` ([fork commit]), pre-t2j CPU scan `GLM_CPU_LOAD_NAN_CHECK` ([fork commit]).

## Cost
GLM: ~1 day incl. 16 A/B inits, 9 validation draws, 3 adversarial reviews [reported]. DSV4: repeated relaunches over
2026-06-19/20, size unknown.

## Generalizable rule
Never free or reuse a torch/numpy host buffer handed to JAX until the device array is ready (`block_until_ready`) or a
private copy was made. Before blaming your change for a crash, record the base rate of flaky crashes on the unchanged
build, and never pool runs made with different instrument settings when judging a fix.

## Evidence
- [private notes: tpu-inference fork] (fix)
- `glm-tpu @ 68c97edc` (root-cause candidate log); `glm-tpu/docs/17-engine-lottery-postmortem.md @ 05981732^` §2.7, §3 Phase C
- [private notes: deepseek-v4-port] LATEST-5 (~line 415); [private notes: deepseek-v4-port] landmines (DSV4 crash)
- `ergo-private/notes/playbook-src/glm.md` §2, `playbook-src/deepseek.md` §19, `playbook-src/qwen.md` D1
- Related: [001](001-fused-fp8-indexer-weight-zeroed-at-load.md), [003](003-resize-on-non-resizable-storage-crash.md),
  `proven-paths/fail-closed-load-integrity.md`
