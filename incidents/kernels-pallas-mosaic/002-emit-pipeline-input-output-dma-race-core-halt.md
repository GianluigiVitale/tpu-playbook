---
id: INC-ker-2026-10-03-emit-pipeline-dma-war-race
title: Core halt (E0200) after 3+ pipeline steps from a DMA write-after-read race on a double-buffered INPUT_OUTPUT VMEM window (GDN v3)
date: 2026-10-03 / 2026-10-03
project: qwen3.8-27b
tags: [symptom:crash, layer:kernel, hw:v4, hw:v4-64, stack:pallas, stack:mosaic, stack:tpu-inference, stack:vllm]
status: fixed
---

# Core halt from a DMA write-after-read race on a double-buffered INPUT_OUTPUT window

## Context
Qwen3.8-27B (48 GDN + 16 gated-attention layers) on one TPU v4 chip (worker 0 of the v4-64,
`TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1`). tpu-inference v0.30.0 (`c3fc720e`), vllm-tpu 0.30.0, jax/jaxlib 0.11.0,
libtpu 0.0.44. Kernel: GDN v3 `fused_conv1d_gdn`, BATCHED (decode / spec-verify) `pallas_call`; per-TP=4-shard shapes
(4 QK heads, 12 V heads, head dim 128, conv dim 2560, fp32 recurrent state 786 KiB per sequence).

## Symptom
```
jax.errors.JaxRuntimeError: INTERNAL: E0200: RuntimeUnexpectedCoreHalt
```
libtpu logs `fatal_error` on every DMA queue. Halts at decode tile 4 with 3-40 tiles, tile 2 with 3+ tiles, and SPEC
mode (`num_spec_tokens=3`); tile 1 never halts; some large batches (176-512 decodes) pass. After a halt the process
cannot use the TPU again; a new process can. Bounds checks (`disable_bounds_checks=False`,
`--xla_mosaic_on_device_checks=bounds`) catch nothing. A web estimate had called tile 2 "safe" and tile 4 "safe at
12.4 MiB": it compiled but halted.

## Root cause
`memory_ref.create_allocs` makes the conv and recurrent states `input_output` refs with `buffer_count=2`: one VMEM
window per slot is both DMA-in target and DMA-out source. In `pltpu.emit_pipeline`, step i issues `copy_in(i+1)` into
slot (i+1)%2 == (i-1)%2, whose `copy_out(i-1)` is only waited at the end of step i. From the 3rd step on an HBM->VMEM
DMA can write a window a VMEM->HBM DMA is still reading. Whether it crashes depends on timing and buffer placement
(fresh XLA buffer halts; donated in-place buffer passed the same call). Mechanism confirmed by bisection; the hardware
fault mode is inferred.

## How it was attacked
- What worked: minimal standalone repro (`tests/microtests/repro_gdn_v3_war_halt.py`); variant kernels generated as
  renamed side-by-side packages with one diff each (`norec`, `noconv`, `nocomp`, `waitper`, `syncout`, `buf1`); every
  case in its own process with `timeout 400`, one result line per process. Removing only the recurrent-state DMAs
  removed the halt; waiting for write-back before the next copy-in removed it.
- Dead ends: turning off compute, conv DMAs, PER_SEQ mode or metadata padding (halt persisted); upstream PR #3453 (does
  not fix it); bounds checks (blind). Interim mitigation: force tile 1.

## Fix
Overlay `gdn-split-state-windows`: separate input and output windows (outputs aliased to inputs), one extra window pair
of VMEM. Default decode tile restored (`Q38_GDN_DECODE_TILE`; auto 1 for buckets <= 32, 4 above). Sweep 76/77 PASS
(the one failure also fails on stock), upstream test 14/14, speed equal at tile 1 and 1.04-1.06x at larger batches
[measured]. Alternatives were 20-35 % slower [reported]. Write-up: `docs/upstream/gdn-v3-v4-halt.md`.

## Cost
About half a day [reported]. Each halt killed the server: restart plus ~12 min recompile.

## Generalizable rule
A halt that appears only after N >= 3 pipeline steps and only with more than one tile points to a double-buffer DMA race
on an INPUT_OUTPUT window. Never alias in and out through one double-buffered window in `emit_pipeline`; bisect by
disabling DMAs one at a time in a standalone repro, one process per case.

## Evidence
- [private notes: Qwen3.8-27B] (fix + harness), [private commit] (write-up), [private commit] (merge)
- [private notes: Qwen3.8-27B]
- `ergo-private/notes/playbook-src/qwen.md` §B4; `notes/k4-qwen.md` §1d.1; `notes/h2-moe-qwen.md` §3.1;
  `notes/LESSONS.md` §2 item 5
- Related: [001 OOB core halt](001-oob-read-ahead-core-halt-at-kv-block-boundary.md),
  [proven path: anchored overlay](../../proven-paths/anchored-overlay-on-stock-vllm-tpu.md),
  [case study](../../case-studies/qwen3.8-27b.md)
