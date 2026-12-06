---
id: INC-num-2026-10-11-test-topology-differs-from-production-bits
title: Single-host or reduced-layout test runs were not output-identical to production (megacore off on a v4 worker; 8x1 vs 8x4 mesh changed the 2nd decode token)
date: 2026-10-11 (mxu-numerics megacore replay) / 2026-10-22 (correction recorded); glm Lowerprint study Oct 2026 (exact day unknown)
project: mxu-numerics, glm-5.x
tags: [symptom:parity-mismatch, layer:runtime, layer:sharding, hw:v4, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:libtpu]
status: mitigated
---

# The test topology must match production to compare bits

## Context
- mxu-numerics: single-host microbenchmarks on one worker of the v4-64 pod using the single-host override env.
- glm-tpu harness study (Lowerprint, private study worktrees): reduced layouts `8x1`/`4x1` vs production `8x4` on v5e/v6e
  and CPU.

## Symptom
- v4 single-host override without `TPU_ACCELERATOR_TYPE=v4-8`: per-TensorCore devices (megacore OFF, 8 devices/host).
  Megacore on vs off: equal at M=256 but differs at M=1 and at M=8 for K=4096/14336 (396,690 of 4,980,736 at M=8)
  [measured there]. An earlier summary claiming "output-identical" was wrong.
- glm: on CPU, `8x1`/`4x1` gave the same first token as `8x4` but different state digests from the first prefill block
  and a different 2nd decode token [reported in k2].

## Root cause
Megacore on/off and feature-axis size change how reductions are split and summed (float summation order), so outputs
differ by layout. A feature axis of size 1 also hides whole fault classes (sharding specs, collective axis).

## How it was attacked
- What worked: same-input replay megacore on vs off
  ([private notes: mxu-numerics]); comparisons restricted to one
  `comparison_key` (layout, mode, device kind, pins); a `2x4` layout added to expose feature-axis faults.
- Dead ends: `--xla_tpu_debug_megacore_fusion_run_on_single_core=true` left the order maps unchanged
  ([private notes: mxu-numerics] §2).

## Fix
Single-host override env `TPU_SKIP_MDS_QUERY=1 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0` plus `TPU_ACCELERATOR_TYPE=v4-8` (megacore on, 4 devices) to match
production; assert device counts before measuring; record topology in the receipt.

## Cost
A wrong statement in a paper appendix, corrected in verification [reported].

## Generalizable rule
Bitwise or token comparisons are only valid within one topology key (megacore mode, mesh layout, device kind, padded
shape). Microbenchmark and test on the production topology, and include a layout where every sharded axis is > 1.

## Evidence
- [private notes: mxu-numerics] 2026-10-22 entry (L71-73); [private notes: mxu-numerics] L65-71
- harness study [private notes: glm-5.x] "Layouts", log entries (paths as cited in k2)
- `ergo-private/notes/h3-mxu-misc.md` A.6; `ergo-private/notes/k2-glm-research.md` §3; [private notes: shared-pod infra] §2(b); `ergo-private/notes/LESSONS.md` §1 item 8
- Related: [015](015-m-below-8-takes-different-dot-path.md), [../multihost-launch-runtime/001-single-host-on-slice-init-hang.md](../multihost-launch-runtime/001-single-host-on-slice-init-hang.md),
  [../collectives-sharding-perf/013-narrowed-collective-axis-invisible-on-cpu.md](../collectives-sharding-perf/013-narrowed-collective-axis-invisible-on-cpu.md)
