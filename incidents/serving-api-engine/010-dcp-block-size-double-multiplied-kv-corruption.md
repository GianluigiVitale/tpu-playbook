---
id: INC-serve-2026-07-08-dcp-block-size-double-multiplied-kv-corruption
title: With decode context parallelism (dcp=2) needle answers were None beyond 1024 tokens; KV block size was multiplied by dcp twice
date: 2026-07-08 / 2026-07-09
project: glm-5.x
tags: [symptom:wrong-output, symptom:silent-failure, layer:serving, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference]
status: fixed
---

# DCP>1 silent KV corruption: block size multiplied by the DCP factor twice

## Context
GLM-5.2-FP8 on the v4-64 pod (32 chips), vLLM LKG `a30addc7` + tpu-inference fork, decode
context parallelism (DCP) for 128K/256K context. The same defect sits in the shared fork used for DeepSeek-V4.

## Symptom
At dcp=2 the needle answer was `pred=None`. Prompts up to one page passed; corruption started exactly at L=1025. There was
never a shape error or crash.

## Root cause
`get_kv_cache_spec` pre-multiplied `block_size` by dcp (a "TODO hack" from upstream PR #2398), and vLLM's engine core
multiplied by `dcp_world_size` again. Every block-table entry >= 1 pointed at an unallocated or stale page. It was invisible
to CPU harnesses that build their own block tables. Shipped in releases v0.20.0 through v0.24.0 [reported]. Confirmed by a
live prediction: "a 1-page prompt is correct at dcp=2" held, and "DCP=2 fails single-chunk too".

## How it was attacked
- What worked: separating structural from numerical causes with live predictions (<= 1 page passes; fails at 1025).
- Dead ends (about 1.5 days): kv_packing (refuted on CPU); multi-chunk prefill write; persistence loss ("CONFIRMED" by a
  cache dump later shown incomplete); scatter mislowering; "upstream of scatter"; pageloop write fix (inert); no-donate
  (inert).

## Fix
Two-sided granularity fix, fork commit (2026-07-09). Upstream #3129 had landed the same fix about 3 h earlier. After the
fix [reported]: 4K DCP=2 needle correct, 16K multi-chunk passed, dense 128K gate 77/77.

## Cost
About 1.5 days and about 10 pod cycles [reported].

## Generalizable rule
Add a loud engine-vs-device geometry assert (tokens per block-table entry) and test against the engine-built block table,
not a harness-built one. Grep every place block_size is scaled. Check upstream's recent merges before a multi-day hunt.

## Evidence
- [private notes: tpu-inference fork]
- `glm-tpu @ 114c9950` (root cause), `@ d72f45f2` (fixed), `@ 16c3fafc` (upstream #3129 3 h earlier);
  `glm-tpu` `git show 05981732^:docs/upstream/dcp-block-granularity-report.md` and
  `git show 05981732^:docs/upstream/two-bugs-summary.md` (both retired from HEAD in `05981732`)
- `ergo-private/notes/playbook-src/glm.md` §4; `ergo-private/notes/playbook-src/qwen.md` §D3
- Related: [011](011-kv-block-size-unit-mismatch-admission.md) (another block-size unit mismatch)
