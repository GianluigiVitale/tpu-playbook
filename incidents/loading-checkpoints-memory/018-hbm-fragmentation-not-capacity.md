---
id: INC-load-2026-07-09-hbm-fragmentation-not-capacity
title: 128K context OOMs with 5.54 GiB free ("largest contiguous region is 2.09G due to fragmentation"); 96K passes or fails by luck
date: 2026-07-09 / 2026-07-09 (worked around by shrinking buffers; dense 128K gate later 77/77)
project: glm-5.x
tags: [symptom:oom-hbm, symptom:crash, layer:compiler, layer:runtime, layer:serving, hw:v4-64, stack:libtpu, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# 128K context OOMs with 5.54 GiB free: HBM fragmentation, not capacity

## Context
GLM-5.2-FP8 on v4-64, vLLM + tpu-inference fork, dense MLA bf16 KV, dcp=1, batch 1, 128K passkey fit-checks, 2026-07-09.
The KICKOFF premise was "128K needs DCP / fp8 KV for capacity".

## Symptom
```
Attempting to allocate 2.15G. There are 5.54G free. The largest contiguous region is 2.09G due to fragmentation.
```
(gmu 0.92, auto-sized KV pool of 1,796,703 tokens.) With a right-sized pool the failing buffer was ~161-169M against
118M largest contiguous; at 96K success depended on luck (largest contiguous varied ~114-157M); 64K at dcp=1 hit
`CompileTimeHbmOom (E1000)` with the auto-sized 69,362-token pool (2026-07-08 17:40), then passed 6/6 on
2026-07-09 12:25 with a capped 140-block pool and the libtpu flags below [reported].

## Root cause
Not capacity: the auto pool proved 128K of MLA latent costs ~150 MiB/chip, not the 6.2-11.9 GiB assumed. The wall was
contiguity. The oversized auto KV pool carved the arena, and a ~161M copy remained because XLA buffer assignment declined
a may-alias (physical layout) at the outer executable; inner-jit `donate_argnums` materializes nothing (only the outermost
donation counts) and `out_shardings` pins sharding, not layout. Confirmed by four on-pod fit checks, a flag sweep, and a
CPU agent's faithful HLO repro showing both aliasing fixes inert by construction.

## How it was attacked
- What worked: reading "largest contiguous region" in the OOM text; a sweep of pool size / chunk / flags with the largest
  free block logged. `LIBTPU_INIT_ARGS="--xla_latency_hiding_scheduler_rerun=5 --xla_tpu_rwb_fusion=false"` raised the
  largest contiguous block 118M -> 147.76M (still 13.5M short) [reported].
- Dead ends: `gpu_memory_utilization` (inert for fragmentation once `num_gpu_blocks_override` is set; 0.77 gave more total
  free but less contiguous than 0.80); flight recorder off (slightly worse); disabling the latency-hiding scheduler
  (147.76M -> 105M, worse); two aliasing fixes (L1 sharding pin, L2 donation chain, `GLM_MLA_ALIAS_KV`), inert on metal.

## Fix
Shrink the buffers instead of hunting copies: cap the KV pool (`num_gpu_blocks_override`), then fp8 KV, DCP and block
size changes. With DCP fixed, the dense 128K gate went 77/77 [reported]. The libtpu flags above were kept as a lever in
the vLLM era (untested on the later greenfield engine).

## Cost
~1 day [reported].

## Generalizable rule
On a TPU OOM read "largest contiguous region" first. If fragmentation is the wall, allocate persistent pools first and
right-size them, keep per-step programs small, and log `memory_stats()['largest_free_block_bytes']` after load. Only the
outermost jit's donation counts.

## Evidence
- `glm-tpu/docs/RESEARCH_LOG.md @ a7293fd9^` 2026-07-08 17:40; 2026-07-09 09:20, 11:15, 12:25, 12:50, 13:15
- `glm-tpu @ 8dfca612, fd6af78f, c8a15b4b` (2026-07-09)
- `ergo-private/notes/playbook-src/glm.md` §12; `ergo-private/notes/h1-glm-family.md` §23; `notes/LESSONS.md` §4 item 10
- Related: [serving-api-engine/013](../serving-api-engine/013-cache-fits-but-serving-program-ooms.md) (DSV4
  `RuntimeProgramAllocationFailure` and GLM 8-conversation compile OOM, same fragmentation class),
  [020](020-xla-copies-undonated-or-shared-state-compile-oom.md), [021](021-auto-sized-kv-pool-fills-chip.md)
