---
id: INC-ker-2026-06-20-context-sized-vmem-operand
title: Long-context warmup compile fails with "Used 18.62M of 16.00M vmem": a decode kernel loaded a context-sized operand untiled
date: 2026-06-20 / 2026-06-20
project: deepseek-v4
tags: [symptom:crash, layer:kernel, hw:v4-64, hw:v4-8, stack:pallas, stack:mosaic, stack:tpu-inference, stack:vllm]
status: fixed
---

# VMEM wall from a context-sized untiled operand in a Pallas decode kernel

## Context
DeepSeek-V4-Flash on the v4-64 pod (32 chips) via vLLM + tpu-inference fork, jax 0.10.1,
libtpu 0.0.41. Owner-written Pallas kernel `dsv4_paged_decode`, compressed-attention path. The long-context ceiling had
been ~12K tokens (RESEARCH_LOG LATEST-8).

## Symptom
```
RESOURCE_EXHAUSTED: Used 18.62M of 16.00M vmem
```
at warmup compile for max_len >= 16640. Looked like a hard model/hardware ceiling.

## Root cause
`comp_kv [R, max_win, 512]` was loaded untiled (`BlockSpec((1, max_win, head_dim))`), and
`max_win = max_ctx // compress_ratio` grows with the configured context, so VMEM per step grew with max_len.
Confirmed on one chip: `parity/dsv4_comp_tiling_vmem_test.py` with the exact operand `comp_kv bf16[2,4352,512]`
reproduced `Used 16.86M of 16.00M` untiled; tiled (comp_block 512 and 1024) built and ran with identical output.

## How it was attacked
- What worked: cheap capacity proof on the v4 sub-cube (VMEM per core is identical to the pod), then the kernel change
  behind a default-off flag, standalone parity vs the XLA reference, in-engine chunk parity, a 16-agent adversarial
  review, and only then the pod.
- Dead ends: none recorded for this step. Implementation hit a Mosaic SIGABRT (see 011).

## Fix
`_dsv4_decode_compressed_tiled_kernel` behind `DSV4_DECODE_COMP_BLOCK=512` (default off = byte-identical): the grid
gains a dim over `ceil(max_win/comp_block)` tiles flash-accumulated into the same (m, l, acc) scratch. Results
[reported]: standalone parity 28/28 (tiled vs XLA fp32 ~3e-8, bf16 ~7e-5); in-engine tiled vs untiled bit-identical;
max_len 33024 warmup with 0 VMEM OOM; retrieval 72/72 at 1K/2K/4K. Fork commit.

## Cost
One task-day (LATEST-8 to LATEST-9) [estimate].

## Generalizable rule
Any Pallas operand whose size scales with context (compressed windows, KV, indexer tables) must be tiled on a leading
grid axis so per-step VMEM is independent of max context. Compile at the maximum context, and reproduce VMEM walls on
one chip with the exact operand shape.

## Evidence
- [private notes: tpu-inference fork] (commit body)
- [private notes: deepseek-v4-port] "2026-06-20 (LATEST-9)";
  [private notes: deepseek-v4-port]
- `ergo-private/notes/playbook-src/deepseek.md` §18; `notes/k3-deepseek.md` §2 table; `notes/k4-qwen.md` §3.6
- Related: [011 Mosaic SIGABRT](011-mosaic-sigabrt-layout-check-relayout-in-kernel.md),
  [007 VMEM OOM](007-vmem-oom-v5-v6-sized-kernel-tiles-on-v4.md), [case study deepseek-v4](../../case-studies/deepseek-v4.md)
