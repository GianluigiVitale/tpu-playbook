---
id: PP-serving-validation-matrix
title: A serving validation matrix (concurrency, prefix cache, MTP, structured output, long context, API) with one config per worker
projects: [qwen3.8-27b, deepseek-v4.1]
tags: [layer:serving, layer:evaluation, hw:v4-64, stack:vllm]
last-verified: 2026-10-03 on v4-8 hosts (Qwen3.8-27B); 2026-10-26 (DeepSeek-V4.1)
---

# Serving validation matrix

## When to use
After single-request correctness passes. Concurrency bugs are invisible to single-prompt tests: they corrupt only under
load (shared state slots, mis-ordered per-request tensors, cross-request leaks).

## Recipe
- Matrix: default, prefix caching on, fast knobs, 256 sequences, MTP, API (incl. structured output), long context; one
  config per worker, all in parallel ([private notes: Qwen3.8-27B]; merged results
  `results/2026-10-03-validation-merged/`).
- Tests to include: two concurrent requests get distinct state slots; permuting request ids does not change any per-request
  side tensor; B streams admitted and removed mid-way each equal their own solo decode; `prompt_logprobs` + spec decode.
- Benchmarks take a flock, refuse if `/metrics` shows running requests, and warm up first (runtime compiles otherwise land
  in TTFT: one c64 run had p99 TTFT 6.5 s). Delete results that overlapped another benchmark.

## Numbers / catches
| finding | label | date | evidence |
|---|---|---|---|
| Prefix caching shared ONE GDN state slot across requests (uni executor) | reported | 2026-10 | `ergo-private/notes/playbook-src/qwen.md` incident B5 |
| Structured-output bitmask rows applied in `sorted(req_id)` order: HTTP 500 at >= 2 concurrent JSON requests | reported | 2026-10 | same, incident B9 |
| DeepSeek-V4.1 concurrent requests leaked content between requests | reported | 2026-10-26 | `ergo-private/notes/playbook-src/deepseek.md` incident 36 |
| Whole matrix finishes in one session | reported | 2026-10-03 | `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 4 |

## Pitfalls
- bf16 serving is not batch-invariant: compare with near-tie excuses, not exact tokens.
- One engine crash under concurrency remained unexplained (Qwen B19): keep a soak test in the matrix.

## Evidence
- `ergo-private/notes/k4-qwen.md` §1d items 2-3, 7, §4b (test-suite pattern)
- `ergo-private/notes/k3-deepseek.md` §1.6
