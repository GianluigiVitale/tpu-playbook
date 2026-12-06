---
id: INC-coll-2026-06-17-faster-kernels-no-end-to-end-gain-when-collective-bound
title: A Pallas decode-attention kernel 1.4-4.3x faster at the core gave exactly 1.000x end to end
date: 2026-06-17 / 2026-08-06
project: deepseek-v4, glm-5.x
tags: [symptom:slow, layer:kernel, layer:collectives, hw:v4-64, stack:pallas, stack:vllm, stack:tpu-inference, stack:jax]
status: wont-fix
---

# Faster kernels, no end-to-end gain while the step is collective-bound

## Context
1. DeepSeek-V4-Flash on v4-64 (32 chips), vLLM/tpu-inference fork, single-sequence decode, 2026-06-17.
2. GLM-5.2 greenfield native engine on v4-64, fused raw-FP8 Pallas candidates on a real PP8 layer, 2026-08-06.

## Symptom
1. The Pallas decode kernel was 1.4-4.3x faster at the core; end-to-end decode 1.000x (~61.2 ms/step, flat in context) [measured].
2. GLM fused routed raw-FP8 layer: 1.3-1.5 % wall win; fully fused routed+shared: 0.8-1.5 % regression; both rejected
   although exactness passed [measured].

## Root cause
Single-sequence decode on 32 chips is comm/MoE-bound; attention or the fused piece is a small slice of the step (GLM
eight-layer prefill trace: attention kernel 1.8 of 200.8 ms [measured]).

## How it was attacked
- What worked: an end-to-end A/B with step time by slope, `step_s = (T(N2)-T(N1))/(N2-N1)`, min of 3
  (`bench/dsv4_decode_throughput.py`). Key catch: the compressed-decode recompute is sized by max_ctx, not the current
  context, so a tiny prompt is representative.
- Dead ends: the kernel microbenchmark as a predictor of end-to-end speed.

## Fix
None needed; recorded as honest nulls and effort moved to the MoE / collective path.

## Cost
unknown (kernel development time before the A/B).

## Generalizable rule
Profile the end-to-end step and know each component's share before optimizing a kernel; a kernel microbenchmark win
says nothing about the step when collectives dominate.

## Evidence
- [private notes: deepseek-v4-port] ("clean 32-chip decode throughput A/B — Pallas kernel = 1.000x end-to-end"); `docs/RESEARCH_LOG.md` 2026-06-17 "PR-A increment iv"
- [private notes: glm-5.x] DB rows 439-440 (`greenfield_real_layer_pp8_pallas_20260806T*`)
- `ergo-private/notes/playbook-src/deepseek.md` §21; `ergo-private/notes/k1-glm-main.md` §A2, §B3; `ergo-private/notes/LESSONS.md` §5b
- Related: [006](006-sparse-attention-lost-to-dense-at-256k-decode.md), [001](001-tp32-decode-bound-by-tiny-global-combines.md)

## Second report of the same event (formerly ker-020)

This event was filed twice in the working notes, once as ker-020 (Kernel win, no end-to-end gain). The second report is kept below, unedited apart from heading levels and links.

### Context
DeepSeek-V4-Flash on the v4-64 pod (32 chips), vLLM + tpu-inference fork, jax 0.10.1 / libtpu 0.0.41. The owner wrote a
DSV4 dense/compressed decode Pallas kernel (validated bit-for-bit vs the XLA decode) to speed up decode. 2026-06-17.

### Symptom
Kernel-level 1.4-4.3x faster than the XLA path (microbench); end-to-end decode 61.2 ms/step (16.3 tok/s single-seq)
with the kernel ON and OFF at max_ctx 2048, flat across ctx {32, 64, 128}: 1.000x [measured].

### Root cause
Single-sequence decode on 32 chips is communication/MoE bound (~61.2 ms/step); attention is a small slice of the step.

### How it was attacked
- What worked: `bench/dsv4_decode_throughput.py` measures step_s = (T(N2) - T(N1)) / (N2 - N1), min of 3, cancelling
  prefill and compile. The compressed decode recompute is sized by max_ctx, not current context, so a tiny prompt is
  representative.
- Dead ends: the kernel as a throughput lever.

### Fix
None; recorded as an honest null. The commit names the throughput lever as the MoE/comm path plus the per-step XLA
compressed recompute (kernel-independent), making the blocked compressed recompute the next task. The kernel was kept
as correct/bit-faithful and "the right primitive for long context" (it is the kernel later tiled in incident 010).

### Cost
The kernel work (days, unknown exactly) bought no throughput [estimate].

### Generalizable rule
Profile the end-to-end step and its breakdown before optimizing a kernel; a microbenchmark win says nothing about a
step bound by collectives or host overhead. Bound tokens/s by (collectives per step) x (latency) first.

### Evidence
- [private notes: deepseek-v4-port] 2026-06-17 "PR-A increment iv"
- `ergo-private/notes/playbook-src/deepseek.md` §21 and dead ends; `notes/LESSONS.md` dead ends ("Faster attention
  kernel ... 1.000x"); `notes/h2-moe-qwen.md` §2 table
- Related: [case study deepseek-v4](../../case-studies/deepseek-v4.md)
