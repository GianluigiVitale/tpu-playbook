---
id: DE-rejected-pallas-tile-and-grid-levers
title: Pallas tile / grid levers that lost on v4 (unowned-slot grids, huge tiles, wide output panels, gmm_fp4 decode_cache, flag/tile tweaks at fixture scale)
date: 2026-09-19 (GLM); 2026-10-25 (DeepSeek-V4.1); 2026-10 (GLM study)
projects: [glm-5.x, deepseek-v4.1]
tags: [layer:kernel, hw:v4, hw:v5e, stack:pallas, stack:mosaic, stack:xla]
verdict: dead at the measured shapes
---

# Rejected Pallas tile and grid levers

## What was tried and results
| lever | result | label | evidence |
|---|---|---|---|
| Iterate all (incl. unowned) slots in a 128x128 Pallas grid instead of conds | 0.819 vs 0.444 ms (worse than the conds it replaced) | reported | `REFERENCE_LOWHANGING_FRUIT_20260919.md` |
| 2048x512 tiles | 2x worse (90 vs 47 us per projection); 256x256 best (0.356 ms) | reported | same |
| Wider N512 output panels | gate no gain; down projection +25 % (balanced) / +10 % (concentrated) | reported | `D4_P4_PROGRESS_20260919.md` |
| Bounded owner attention buffers | median -44 % but p99 1.9 -> 3.3 ms (30 samples) | reported | same |
| gmm_fp4 `decode_cache` | slower everywhere | reported | [private notes: deepseek-v4-port] |
| Large 128x32 transposes in an attention kernel | 24.45 MiB VMEM -> v4 tile cap 64x16 keyed on `device_kind == "TPU v4"` | reported | `ergo-private/notes/k3-deepseek.md` §3 item 13 |
| `xla_llvm_disable_expensive_passes`, latency-hiding scheduler off, 256->128 tiles (fixture scale, v5e) | step ratio 0.971-1.029 vs pristine spread 0.979-1.020: neutral | measured (by the study) | `ergo-private/notes/k2-glm-research.md` §2 (log entries) |

GLM docs: [private notes: glm-5.x] (research archive of 2026-09-22, frozen perf history).

## Why it failed
Grid work on unowned slots is not free; very large tiles hurt v4's 16 MiB VMEM pipelining; tail latency can regress
while medians improve.

## Revisit only if
Different shapes or hardware (v5e/v6e have 128 MiB VMEM). Size grids by owned-slot count via scalar prefetch; keep a
per-m tile table; report p99 as well as median; use a perf A/B rule like max(5 %, 2x pristine spread) plus recurrence.

## Evidence
- `ergo-private/notes/h1-glm-family.md` §A item 6; `ergo-private/notes/k1-glm-main.md` §B item 4
- `ergo-private/notes/LESSONS.md` §5b
