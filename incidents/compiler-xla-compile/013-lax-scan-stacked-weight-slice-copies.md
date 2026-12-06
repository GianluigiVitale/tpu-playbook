---
id: INC-xla-2026-10-22-lax-scan-stacked-weight-slice-copies
title: lax.scan over stacked layer weights copies each layer's weights every call (~3.7 ms/call of pure data movement)
date: 2026-10-22 / open (measured; fix pattern recorded, not applied in that harness)
project: mxu-numerics
tags: [symptom:slow, layer:compiler, hw:v6e, stack:jax, stack:xla, stack:pallas]
status: open
---

# lax.scan over stacked layer weights copies each layer's weights every call (~3.7 ms/call of pure data movement)

## Context
mxu-numerics XProf harness (a study worktree), Llama-3.1-8B forward in pure JAX/Pallas rungs, two spot v6e pods, group T=1024, jax 0.11.0 / libtpu 0.0.44, xprof 2.23.1. Forward "copies" audit, 2026-10-21/22.

## Symptom
XProf `hlo_stats`: ~3.73-3.77 ms per call of pure data-movement fusions in every rung, including the all-XLA rung,
HBM-bound at ~1.36 TB/s [measured, identical in both runs].

## Root cause
The `lax.scan` `xs` slice of the stacked `[Lg=4, S=4, D, N]` weights (`dynamic_index_in_dim/squeeze`,
`dynamic-slice_bitcast_fusion.*`) and per-shard `w[...][s]` slices materialize each layer's weights as a copy. A
scan-sliced weight feeding a Pallas custom call cannot fuse the slice. Confirmed by classifying every "copies" op: all
are slice/dynamic-slice/bitcast/reshape/broadcast/copy/concatenate fusions, none holds a dot or reduce. The pinned rung
L4b adds ~2.1 ms more from `jnp.stack` of 8 QK^T tiles (concatenate, 1.1 ms) and their relayout copies.

## How it was attacked
- What worked: XProf hlo_stats classification of copy fusions per rung.
- Dead ends: none recorded.

## Fix
Not applied in the harness. Recorded pattern: pass the WHOLE stacked array to the kernel and select the layer with a
scalar-prefetched layer index / BlockSpec `index_map`, or unroll; gate "copy bytes per step ~ 0" with an hlo_stats check.

## Cost
~3.7 ms per forward call on v6e [measured]; on a weight-bandwidth-bound decode this is a large fraction [estimate].

## Generalizable rule
Scanning over stacked weights is not free on TPU: each step can copy the layer's weights. Profile copy fusions; for
Pallas consumers pass the stacked array and index the layer inside the kernel.

## Evidence
- [private notes: mxu-numerics] "Forward 'copies' audit" (L77-85); last change `@ 2f7f3d5` (2026-10-22)
- `notes/h3-mxu-misc.md` item B.8; `notes/LESSONS.md` 5a.8
- Related: [012](012-narrow-minor-dim-relayout-copies.md), [017](017-unrolled-layer-program-compile-blowup.md)
