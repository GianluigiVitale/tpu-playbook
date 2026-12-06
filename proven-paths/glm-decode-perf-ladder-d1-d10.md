---
id: PP-glm-decode-perf-ladder-d1-d10
title: GLM native-engine perf ladder on v4-64 - grouped routed experts (D1), resident bf16 non-routed tables (D8), page-scored DSA (D10), packed host loop (D4), prefill row pooling
projects: [glm-5.x]
tags: [layer:kernel, layer:collectives, layer:serving, hw:v4-64, stack:jax, stack:pallas]
last-verified: 2026-09-20 on YOUR_TPU_NAME (GLM-5.2/5.3 FP8, jax 0.10.1, libtpu 0.0.41)
---

# GLM decode perf ladder (D1-D10)

## When to use
Template for a perf campaign on a frozen, correct native engine: each lever measured on the full 32-chip step, with
token identity checked after each. Levers that changed tokens or were slower are in dead-ends.

## Recipe and numbers
| lever | result | label | evidence |
|---|---|---|---|
| D1 grouped routed experts (one grouped Pallas grid over owned slots; per layer 10 collectives + 27 launches + 8 conds -> 2 collectives; frozen design table says 4 launches / 0 conds, release code 2 kernel launches) | -13.6 ms (-11.3 %), ~2x the isolated-layer estimate | reported | `REFERENCE_LOWHANGING_FRUIT_20260919.md` §6 (D1 row, line ~167; step result line ~374); release code per `ergo-private/notes/u1-glm-tpu-methodology.md` |
| D8 resident pre-decoded bf16 for every non-routed weight | 120.3 -> 72.1 ms with D1; bitwise exact (`bf16(f32(bits)*scale)` was what the kernel computed) | reported | `REFERENCE_LOWHANGING_FRUIT_20260919.md` |
| D10 page-scored DSA | part of the combined ordinary path below | reported | `RESULTS_AND_DECISIONS.md` |
| D4 packed host loop ([on-device loop](on-device-decode-loop.md)) | +5.44 % (13.32 -> 14.04 tok/s) | reported | `D4_P4_PROGRESS_20260919.md` |
| Combined ordinary path (D1+D8+D10+D4) | ~14.3 wall tok/s (6-case suite 14.3175); prefill 138.85 tok/s (2.2x DB610's 62.76) | reported | `RESULTS_AND_DECISIONS.md` |
| Grid sized by owned-slot count via scalar prefetch (vs iterating unowned slots) | 0.444 vs 0.819 ms | reported | `REFERENCE_LOWHANGING_FRUIT_20260919.md` |
| Tiles | 256x256 best (0.356 ms); 512x512 same; 2048x512 2x worse | reported | same |
| Prefill MoE row pooling: same 1,024 rows as 8xB128 / 2xB512 / 1xB1024 | balanced 55.7 / 19.7 / 14.4 ms (3.87x); concentrated on one owner 55.7 / 53.0 / 53.2 (no gain); temp 30.3 -> 115.3 -> 431 MB | reported | `D4_P4_PROGRESS_20260919.md` |
| Complete B512 prefill | 174.1 vs 123.3 prompt tok/s (+41 %) at capacity 2,560 | reported | same |
| Earlier vLLM-path MoE compute-row narrowing | 390.9 -> 280.6 ms/token | reported | `docs/20-low-throughput-deep-research-brief.md`; RESEARCH_LOG 2026-08-05 10:45 |

All docs above: [private notes: glm-5.x] (research archive of 2026-09-22, frozen perf docs and history), hardware
v4-64, dated 2026-09-19/20, except the vLLM-path row (2026-08-05, [private notes: glm-5.x]).

## Pitfalls
- Row pooling was not bitwise vs B128 on TPU (max abs 0.016-0.031) although CPU32 was bitwise; the microbench used a bf16
  route sum while full prefill used fp32: microbench the exact arithmetic config of the integrated path.
- Synthetic-weight speedups lied twice ([dead end](../dead-ends/synthetic-weight-speed-numbers.md)): the grouped kernel
  left empty-owner output slots unwritten (non-zero garbage on TPU, invisible in interpret mode). Test an all-empty expert
  group on TPU and assert exact zeros.
- Thinking-model evals at ~14 tok/s are expensive: one GPQA item ran >39,000 tokens without an answer.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (D1/D8/D10/D4 row, MoE compute-row narrowing); incidents 32, 33
- `ergo-private/notes/k1-glm-main.md` §B; `ergo-private/notes/h1-glm-family.md` §A items 5-7, 12
