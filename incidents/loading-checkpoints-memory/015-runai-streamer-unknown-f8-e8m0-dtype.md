---
id: INC-load-2026-06-15-runai-streamer-unknown-f8-e8m0-dtype
title: Switching the load to the Run:ai streamer fails on every scale tensor with KeyError 'F8_E8M0'
date: 2026-06-15 / 2026-06-15
project: deepseek-v4
tags: [symptom:crash, layer:loader, layer:storage, hw:v4-64, stack:vllm, stack:tpu-inference]
status: fixed
---

# Switching the load to the Run:ai streamer fails on every scale tensor with KeyError 'F8_E8M0'

## Context
DeepSeek-V4-Flash native FP8/FP4 checkpoint (159 GB), 32-chip v4-64 load, vLLM LKG `a30addc7` + tpu-inference fork,
jax 0.10.1. Moving off gcsfuse ([013](013-gcsfuse-model-load-unusably-slow.md)) to vLLM
`load_format="runai_streamer"` (concurrency 32, memory_limit 32 GiB) streaming straight from `gs://`.

## Symptom
```
KeyError: 'F8_E8M0'
```
for the block scales; all 34,167 block-scale tensors use `float8_e8m0fnu` [reported].

## Root cause
The streamer's safetensors dtype map predates `float8_e8m0fnu`, so the safetensors dtype string `F8_E8M0` had no entry.

## How it was attacked
- What worked: add the mapping, then verify streamed tensors byte-for-byte against local reads (46 sampled tensors
  byte-identical) [reported].
- Dead ends: none.

## Fix
Map `F8_E8M0` -> `torch.float8_e8m0fnu` in `_maybe_patch_for_deepseek_v4` (fork commits, 2026-06-15).
Load time ~3.5 min (211-218 s per host), 12.3 GiB/s aggregate vs ~94 MB/s single stream [reported].
Caveat: on GLM the same streamer-from-GCS path later delivered corrupt-but-finite weights on some launches
([001](001-fused-fp8-indexer-weight-zeroed-at-load.md)); the Qwen3.8-27B v4 analysis therefore advises loading from local
`/dev/shm` and checking a per-tensor SHA manifest on v4.

## Cost
Part of the ~3 h-per-attempt load saga of 2026-06-14/15 [reported].

## Generalizable rule
Before switching loaders, check the loader's dtype map covers every exotic dtype in the checkpoint headers (e8m0, e4m3,
packed U8), and byte-compare a sample of streamed tensors against a local read. Speed of a new load path is not proof of
correct bytes.

## Evidence
- [private notes: tpu-inference fork] ("Map F8_E8M0 for runai_streamer")
- [private notes: deepseek-v4-port] 2026-06-14 (night) §3, 2026-06-15
- `ergo-private/notes/playbook-src/deepseek.md` §10, `playbook-src/qwen.md` D5; `notes/k3-deepseek.md` §2(b)
- [private notes: Qwen3.8-27B] §8 item 4
- Related: [001](001-fused-fp8-indexer-weight-zeroed-at-load.md), [006](006-load-integrity-guards-misfired.md)
