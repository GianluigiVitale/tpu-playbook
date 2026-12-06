---
id: INC-coll-2026-12-02-collective-latency-estimate-3x-optimistic
title: Planning assumed 13 us per collective; measured ICI collectives on v4-64 cost ~13-56 us warm, and first runs read ~2x high (~31-88 us)
date: 2026-12-02 / 2026-12-02
project: amazon-ergo
tags: [symptom:slow, layer:collectives, layer:sharding, hw:v4-64, stack:jax, stack:libtpu]
status: fixed
---

# Planning assumed 13 us per collective; measured ICI collectives on v4-64 cost ~13-56 us warm, ~31-88 us cold

## Context
Ergo port planning on `YOUR_TPU_NAME` (topology 2x4x4, 8 hosts x 4 chips), jax 0.11.2, libtpu 0.0.48.1. The decode budget
used ~13 us per collective, a number taken from the DSV4.1 4-chip ICI psum (see [002](002-dcn-psum-latency-floor-caps-decode.md)).

## Symptom
Not a failed run: the estimate was checked before building. `ergo-private/scratch/collbench.py` (fori_loop of 50 dependent collectives
inside one `jit(shard_map)`) measured psum 38-45 us on one axis and 63-87 us over all 32 chips at 4 KiB, i.e. ~3x the
assumption [measured]. Decode at small batch is collective-latency-bound: each collective-per-layer costs ~64 x 35 us
~= 2.2 ms/token [estimate].

## Root cause
The 13 us figure was a 4-chip, single-host ICI psum; cross-host axes and all-32 groups cost more. Mesh mapping also
matters: the default device order (lexsort by x,y,z; feature axis = z) put the feature axis across 4 hosts. First-run
single-axis numbers were also ~2x higher than a second (warm) run.

## How it was attacked
- What worked: M1 microbench of psum and all_gather at 4 KiB / 64 KiB / 1 MiB for meshes e8f4 and e32; M1b compared three
  device-to-mesh mappings.
- Findings [measured]: with the default (feature = z) mapping, cold run, one 32-way psum (63 us) was cheaper than
  expert-psum + feature-psum in sequence (~84 us); with the adopted intra-host mapping the two in sequence cost
  36.1 us vs 55.5 us for one all-32 psum (warm), so the conclusion reverses; 32-way
  all_gather costs 853 us/MiB; feature axis on the 4 chips of one host gives feature psum 13.1 us and expert psum 23.0 us
  at 4 KiB (vs 15.2 / 38.4 us with feature = z).
- Dead ends: none recorded.

## Fix
Default mesh mapping: feature axis = the 4 chips of one host (2x2 in x, y%2), expert axis = (y//2, z) across the 8 hosts;
each host owns one contiguous expert group (host-local weight reads). Budget uses measured numbers. Perf phase (2026-12-03/04): production b1 decode 18.53 ms/step vs the
20-22 ms estimate; in-program psum ~70 us vs ~46 us in the micro-bench (the difference is wait, see
[DE-xla-level-psum-variants-ici-v4-64](../../dead-ends/xla-level-psum-variants-ici-v4-64.md)).

## Cost
None beyond the microbench (~minutes of pod time) [estimate]. Avoided planning on a 3x-optimistic floor.

## Generalizable rule
Measure collective latency per axis, per payload, per device mapping on the exact slice before budgeting decode; never
reuse a number from another topology. Run the microbench twice and use the warm run. Put the high-traffic axis inside one host.

## Evidence
- `ergo-private/notes/m1-collectives-measured.md` (M1, M1b tables and DECISION)
- `ergo-private/notes/LESSONS.md` §5a item 5
- Related: [001](001-tp32-decode-bound-by-tiny-global-combines.md), [008](008-hundreds-of-tiny-same-axis-psums-per-token.md), `case-studies/amazon-ergo.md`
