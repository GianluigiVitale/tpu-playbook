---
id: DE-stock-tpu-inference-attention-on-v4
title: Serving on TPU v4 with stock vLLM-TPU / tpu-inference attention (RPA v3) and its default tiles
date: 2026-10 (mxu-numerics, Qwen3.8-27B)
projects: [mxu-numerics, qwen3.8-27b, amazon-ergo]
tags: [layer:kernel, layer:serving, hw:v4, stack:vllm, stack:tpu-inference, stack:pallas]
verdict: dead-on-this-hw without a v4 tile overlay
---

# Stock RPA v3 attention on v4

## The idea
Run vLLM-TPU unchanged on the v4 pod, as on v5e/v6e.

## What was tried
tpu-inference 0.30.0 (Qwen3.8-27B) and the vLLM-TPU lock used by mxu-numerics, on v4 workers.

## Why it failed
`NotImplementedError: Unsupported tpu_version=4`: `get_default_block_sizes` only knows v5/v6, whose tiles overflow v4's
16 MiB VMEM per TensorCore (vs 128 MiB on v5e/v6e); the VMEM estimator under-counts by 6-8 MiB. Still the case in
upstream v0.34.0 (2026-11-24) and on main `3aeb626f93a8` (2026-12-02): `get_default_block_sizes()` in
`ragged_paged_attention/v3/kernel.py` (line 1496 on that main) handles only `case 5 | 6` and `case 7 | 8`. No tuned quantized-matmul block tables exist for v4/v5 either.
mxu-numerics concluded "vLLM does not run on v4" and served only on v5e/v6e.

## Cost
mxu-numerics: v4 used only for probes and CPU work; Qwen: one overlay patch. [reported]

## Revisit only if
Upstream adds a v4 case. Working path: an overlay adding `case 4` with tiles chosen by a micro-sweep on metal (decode
(1,1024,1,1024) ~493 GB/s; mixed (256,1024,128,512) 345 us vs 448 us), overridable with `RPA_V3_*_BLOCK_SIZES`
([proven](../proven-paths/anchored-overlay-on-stock-vllm-tpu.md)), or your own window/global attention kernel. Keep declared
VMEM <= ~8 MiB.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incident B2 ([private notes: Qwen3.8-27B])
- `ergo-private/notes/playbook-src/mxu.md` incident 7; `ergo-private/notes/playbook-src/ops-infra.md` incident 40
- `ergo-private/notes/u2-other-repos.md` §3, §8 table; `ergo-private/notes/u4-vllm-tpu-state.md` §4.1
- `ergo-private/notes/LESSONS.md` §2 item 13
