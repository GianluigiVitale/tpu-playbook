---
id: INC-ker-2026-10-26-megacore-single-parallel-step
title: A Pallas kernel ran 2x slower on v4 when its only "parallel" grid axis had one step (one TensorCore idle)
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:slow, layer:kernel, hw:v4, stack:pallas, stack:mosaic]
status: fixed
---

# Megacore idles when the parallel grid axis has a single step

## Context
DeepSeek-V4.1 `gmm_fp4` grouped expert matmul tuning on one v4 chip (megacore: 2 TensorCores per chip), jax 0.11.2 /
libtpu 0.0.48, 2026-10-26.

## Symptom
tn = 2304 (N/tn = 1 for the up shape, N = 2304) was 2x slower than smaller tn [reported, `exp_megacore.log`].

## Root cause
On v4 megacore, only grid axes marked "parallel" in `dimension_semantics` are split across the two TensorCores. With
N/tn = 1 there is nothing to split, so one core idles.

## How it was attacked
- What worked: a dedicated megacore experiment within the P1 tile sweep.
- Dead ends: unknown.

## Fix
Choose tn so N/tn is even and >= 2; best configs: up tk 1024 / tn 1152, down tk 2304 / tn 512 [reported].

## Cost
Unknown; found during the sweep.

## Generalizable rule
On v4 (and v5p) megacore, give every Pallas kernel at least one "parallel" grid axis with an even step count >= 2, and
run single-host v4 microbenchmarks with megacore ON (as in production) or the numbers do not transfer.

## Evidence
- [private notes: deepseek-v4-port] "Megacore" bullet (private commit)
- `ergo-private/notes/LESSONS.md` §2 item 9; `notes/u4-vllm-tpu-state.md` §4.3 (`get_num_cores()` handles megacore);
  `notes/h3-mxu-misc.md` §A.6 (megacore on/off changes outputs)
- Related: [hardware v4](../../hardware/tpu-v4.md)
