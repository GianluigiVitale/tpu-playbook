---
id: INC-ker-2026-10-03-rpa-v3-no-v4-case
title: "NotImplementedError: Unsupported tpu_version=4": tpu-inference ragged paged attention v3 has no v4 block sizes, so vLLM-TPU does not serve on v4
date: 2026-10-03 / 2026-10-03 (qwen overlay); open upstream
project: qwen3.8-27b, mxu-numerics
tags: [symptom:crash, layer:kernel, layer:serving, hw:v4, hw:v4-64, stack:pallas, stack:tpu-inference, stack:vllm]
status: mitigated
---

# RPA v3 raises NotImplementedError on v4

## Context
tpu-inference ragged paged attention v3 (`kernels/ragged_paged_attention/v3/kernel.py`), the attention kernel of
vLLM-TPU. Seen by Qwen3.8-27B (vllm-tpu 0.30.0, jax 0.11.0, libtpu 0.0.44, 2026-10-03) and by the mxu-numerics study
(vllm-tpu 0.31.0 lock, 2026-10-08). The DeepSeek and GLM ports used forked MLA kernels and did not hit it.

## Symptom
```
NotImplementedError: Unsupported tpu_version=4.
```
Raised whenever block sizes are None, which is always the case through `layers/common/attention_interface.py`.
A third-party claim that "RPA v3 runs on v4" was proven wrong on metal [reported].

## Root cause
`get_default_block_sizes()` handles only `case 5 | 6` and `case 7 | 8`. The v5/v6 tiles would also overflow v4 VMEM
(decode bkv up to 16k needs 32 MiB) and the kernel's VMEM estimator under-counts by 6-8 MiB [reported]. The old
`v3/tuned_block_sizes.py` has a `case 4` fallback, but `kernel.py` no longer imports it (dead code) (source read, u4).

## How it was attacked
- What worked (qwen): first-light probe on one v4-8 host recorded each failure stage; a micro-sweep of tiles on metal
  (`tests/microtests/test_rpa_v3_v4.py`).
- mxu cluster: did not port; served on v5e/v6e only and used v4 for pure-JAX probes and Pallas kernels.

## Fix
Overlay `rpa-v4-block-sizes` adds `case 4` with measured tiles: decode (1,1024,1,1024) at ~493 GB/s and 16k context;
mixed (256,1024,128,512) at 345 us vs 448 us for the Gemma-era tiles [reported]. Override via env
`RPA_V3_DECODE_BLOCK_SIZES`, `RPA_V3_MIXED_BLOCK_SIZES`. Upstream status: unknown.

## Cost
Part of the first-light day for qwen (2026-10-03). For mxu it removed v4 from all serving experiments.

## Generalizable rule
Before planning serving on v4, grep the attention kernel for its supported `tpu_version` cases; upstream tuned tables
exist for v5/v6/v7, not v4. Add a v4 case with tiles measured by a micro-sweep on metal, roughly half the v5/v6 values.

## Evidence
- [private notes: Qwen3.8-27B] failure table row 1; `docs/ANALYSIS.md` T3;
  `q38/patch_tpu_inference.py` header
- [private notes: mxu-numerics] line 143 (since `f4f6b67`, 2026-10-08)
- `ergo-private/notes/u4-vllm-tpu-state.md` §4.1; `notes/playbook-src/qwen.md` §B2 and dead ends; `notes/playbook-src/mxu.md` §7;
  `notes/playbook-src/ops-infra.md` §40
- Related: [007](007-vmem-oom-v5-v6-sized-kernel-tiles-on-v4.md), [008](008-vmem-estimators-under-count-scoped-vmem-on-v4.md),
  [proven path: anchored overlay](../../proven-paths/anchored-overlay-on-stock-vllm-tpu.md)
