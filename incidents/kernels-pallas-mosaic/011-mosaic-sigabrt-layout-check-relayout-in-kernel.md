---
id: INC-ker-2026-06-20-mosaic-sigabrt-relayout
title: Hard SIGABRT "layout.h:268 Check failed: rem==0 (1024 vs 0)" from an in-kernel [1,k]->[k,1] relayout (Mosaic layout constraints on v4)
date: 2026-06-20 / 2026-06-20
project: deepseek-v4
tags: [symptom:crash, layer:kernel, layer:compiler, hw:v4-8, stack:pallas, stack:mosaic]
status: fixed
---

# Mosaic SIGABRT from an in-kernel relayout

## Context
Writing the tiled compressed-window path of `dsv4_paged_decode` (incident 010) on the v4 sub-cube, jax 0.10.1,
libtpu 0.0.41, 2026-06-20.

## Symptom
```
layout.h:268 Check failed: rem==0 (1024 vs 0)
```
A process abort (SIGABRT), not a Python exception: no traceback pointing at the kernel line.

## Root cause
The first draft built a value mask with `kvc = where(valid_w.reshape(comp_block, 1), ...)`. That reshape is a
`[1,k] -> [k,1]` relayout inside the kernel, which Mosaic rejects with the layout assert (the kernel docstring already
warned about it). Confirmed by a 3-config micro-repro (`/tmp/microtile.py`) showing the BlockSpec tiling itself was
fine, so the crash was elsewhere, then by removing the reshape.
Two further layout constraints were recorded in the same work: Mosaic cannot stride/BlockSpec-tile the second-minor
dim of a 3D array (the commit says so; the RESEARCH_LOG lists it among the SIGABRT constraints while saying the
micro-repro cleared the tiling: which of the two drafts crashed on it is unclear), and the tile must be a multiple of
128 (the minor-dim lane tile of `comp_bias`).

## How it was attacked
- What worked: a micro-repro with only the BlockSpec tiling (passed), which moved suspicion to the in-kernel ops; reading
  the kernel's own docstring warning.
- Dead ends: assuming the BlockSpec tiling was the problem.

## Fix
Host-pad `max_win` up to `n_comp_blocks * comp_block` (comp_kv with 0 so padded values contribute 0 and no `0*Inf` NaN;
comp_bias with `_MASK_VALUE`), keep only a lane-broadcast score mask `where(w_abs < max_win, s, _MASK_VALUE)`,
host-reshape `comp_kv` to 4D `[R, n_comp_blocks, comp_block, head_dim]` so the tiled axis is a leading block axis,
comp_block a multiple of 128. Fork commit.

## Cost
Unknown (within the same task-day as 010).

## Generalizable rule
In Pallas on TPU, do not reshape a row vector into a column (or any sublane/lane swap) inside the kernel: do masks as
lane-broadcasts and pad on the host. Tile only leading axes (reshape to add a block axis), keep lane-dim tiles multiples
of 128. Expect Mosaic layout violations as an abort with a `layout.h` check, and bisect them with micro-repros.

## Evidence
- [private notes: tpu-inference fork] ("Mosaic specifics")
- [private notes: deepseek-v4-port] "2026-06-20 (LATEST-9)" "MOSAIC CONSTRAINTS"; [private notes: deepseek-v4-port]
  "Mosaic specifics"; [private notes: deepseek-v4-port] line ~642
- `ergo-private/notes/k3-deepseek.md` §3 item 13
- Related: [010](010-vmem-wall-from-context-sized-untiled-operand.md)
