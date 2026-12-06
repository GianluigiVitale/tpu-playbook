---
id: DE-hot-expert-replicas-at-b16-after-placement
title: Hot-expert replicas (8 copies) on top of a balanced expert placement, decode b16, v4-64
date: 2026-12-04
projects: [amazon-ergo]
tags: [layer:moe, layer:collective, hw:v4-64, stack:jax]
verdict: no-go (gain below noise floor, b1 regresses)
---

# Hot-expert replicas after placement

## The idea
After a load-balancing expert placement (rs1: b16 52.43 -> 50.80 ms, -3.1 %), add 8 replicated hot experts per
layer (rs1r8) and pick the less-loaded holder in-graph, to shave the remaining straggler wait (sim: -2.5 ms vs identity).

## What was tried
Pre-registered A/B on held-out prompts (rsC-20261204-003126 vs rsB-20261203-215727), same ladder config.

## Why it failed
b16 50.28 / 50.63 ms vs 50.72 / 50.89 ms with placement alone: -0.35 ms, below the 0.5 ms floor. b1 21.10 / 20.99
vs 20.88 / 20.85 ms: +0.18 ms (the in-graph holder choice runs on every chip, on the straggler's critical path,
and the placement simulator does not model it). The simulator's -0.9 ms extra over placement did not materialize.

## Cost
One 19-min pod run + ~1 day implementation (owner_row_psum batch-invariance gate passed first).

## Revisit only if
The holder choice moves into an SMEM scalar prologue (upstream moe_lowtok pattern) and an xprof shows the
decode_slots glue is the residual; or batch sizes well above 16.

## Evidence
ergo-private/notes/r1-tpu-results.md rows rsB, rsC; notes/hot-expert-rep-handover.md go rule.
