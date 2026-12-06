---
id: INC-ker-2026-08-06-no-dynamic-scalar-vmem-load
title: Mosaic on v4 cannot do a dynamically indexed scalar load from VMEM (per-block FP8 scale lookup)
date: 2026-08-06 / 2026-08-06
project: glm-5.x
tags: [symptom:crash, layer:kernel, hw:v4-64, stack:pallas, stack:mosaic]
status: fixed
---

# No dynamically indexed scalar VMEM load in Mosaic on v4

## Context
GLM-5.2 greenfield native JAX/Pallas engine, FP8 block matmul (`glm_tpu/greenfield/kernels/pallas/fp8_matmul.py`),
2026-08-06, jax 0.10.1 / libtpu 0.0.41. Each 128x128 weight block has one f32 inverse scale; the first version kept the
whole compact `[N-block, K-block]` scale table as one VMEM block (`pl.BlockSpec(scale.shape, ...)`) and read
`scale_ref[output_index, contraction_index]` with program ids.

## Symptom
Exact error text: unknown (not recorded in the commit). The commit says Mosaic "cannot issue a dynamically indexed
scalar VMEM load from the compact scale table: its two tiled dimensions require 8x128-aligned vector access".

## Root cause
A scalar load at a runtime (program-id) index from a tiled VMEM ref is not supported by Mosaic on v4; VMEM access is
8x128-tile vectors. TPU block shapes must also be 8x128-aligned unless a dimension spans the whole array.

## How it was attacked
- What worked: restage the table so each program loads one aligned tile and selects in registers.
- Dead ends: unknown.

## Fix
Transpose and pad the scale table (a few KiB; GLM up projection 24 KiB vs 12 MiB of FP8 weights), load one aligned
`(8, 128)` tile per program via the BlockSpec index map, select the scalar in registers ([private notes: glm-5.x]).
The released grouped kernel does the selection as a masked sum (`_scale_entry`: iota masks, `jnp.sum(where(...))`).
The LESSONS note gives SMEM scalar prefetch as the other option.

## Cost
Unknown; small.

## Generalizable rule
Do not index VMEM refs with runtime scalars in Pallas on v4. Put per-block scalars in SMEM (scalar prefetch), or load an
aligned 8x128 tile and select with a mask in registers.

## Evidence
- [private notes: glm-5.x] (diff and comment in `fp8_matmul.py`)
- `glm-tpu @ a41356a4:glm_tpu/kernels/fp8_grouped_matmul/kernel.py` `_scale_entry` docstring
- `ergo-private/notes/u1-glm-tpu-methodology.md` §6; `notes/LESSONS.md` §2 item 6
- Related: [005 E2001](005-mosaic-e2001-fp8-int8-matmul-rhs-rejected-on-v4.md)
