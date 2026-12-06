---
id: DE-hierarchical-collectives-dcn-floor
title: Hierarchical psum / reduce-scatter + all-gather to beat the DCN collective floor, and 50 tok/s per request on 6 DCN-joined slices
date: 2026-10-26
projects: [deepseek-v4.1]
tags: [layer:collectives, layer:network, hw:v4-64, stack:jax]
verdict: dead-on-this-hw (DCN topology); needs an ICI slice
---

# Hierarchical collectives on DCN, and the 50 tok/s target

## The idea
DeepSeek-V4.1 ran on 6 one-host v4-8 slices joined over DCN. Splitting the MoE psum into intra-host + inter-host stages
(or RS+AG), or using f32/bf16 payload tricks, should cut the 1.3-1.5 ms per DCN psum and reach the owner's >= 50 tok/s.

## What was tried
`ref-h2/coll_chain.py` microbenchmarks of hierarchical psum and rs_ag; also explicit-add Sinkhorn and the upstream Pallas
mHC kernel as decode wins.

## Why it failed
- Each step has exactly 40 DCN MoE psums at 1.3-1.5 ms each, latency-bound: hierarchical and rs_ag gave no gain; f32
  costs the same as bf16.
- Explicit-add Sinkhorn / upstream Pallas mHC: same ITL, tokens differ (4/8).
- Ceiling: ~12.5 tok/s per request on DCN (~35 with MTP at 2.83 tokens/verify). Reached 6.5 tok/s at b1 after host
  fixes; 112 tok/s aggregate at b64.

## Cost
Part of P4 perf, ~1 day. [reported]

## Revisit only if
The model runs on one ICI slice (all 32 chips of the v4-64: 4-chip ICI psum ~13 us in the V4.1 report; measured small-payload collectives ~31-47 us on
one axis, ~63-88 us over all 32 chips in a cold first run (warm: ~13-38 / ~53-56 us), `ergo-private/notes/m1-collectives-measured.md`;
[mesh mapping](../proven-paths/mesh-mapping-feature-axis-intra-host.md)) with async decode and on-device sampling.
First compute (collectives per step) x (latency) as the tok/s bound.

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 42; "Dead ends" (hierarchical, 50 tok/s, Pallas mHC)
- [private notes: deepseek-v4-port]
