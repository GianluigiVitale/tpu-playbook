---
id: INC-num-2026-12-04-placement-dependent-compile-numerics
title: A kernel bundle bitwise equal to the old path under identity placement and at b1 diverged at b16 under another expert placement; adding probe outputs made the divergence vanish
date: 2026-12-04 / 2026-12-04 (mitigated: production certified against the CPU oracle)
project: amazon-ergo
tags: [symptom:parity-mismatch, symptom:false-alarm, layer:compiler, layer:kernel, layer:evaluation, hw:v4-64, stack:xla, stack:pallas, stack:jax]
status: mitigated
---

# Placement-dependent compile numerics; the probe hid the divergence

## Context
Ergo 1.1T on v4-64 (jax 0.11.2, libtpu 0.0.48.1). The decode glue bundle (4 flags,
[proven path](../../proven-paths/decode-glue-bundle-qdq-rowgather-onesort-slots.md)) was adopted on
glue3np-20261204-015533: variant_parity bitwise at b1 and b16 under identity expert placement. Production also runs
the rs1 expert placement (a load-balancing slot permutation, adopted the same night).

## Symptom
- svp-20261204-061009 (spec-path parity, rs1): every spec row bitwise, b1 plain decode bitwise, but plain decode at
  **b16 not bitwise** vs the old path: greedy 8/16 lanes, sampled 12/16 lanes (first diffs tokens 3-30).
- CPU (Pallas interpret, 32 fake devices) bitwise everywhere, including rs1's own slot tables at the production
  routing geometry. Lowered StableHLO: the bundle-minus-old op delta is the same for identity and rs1; rs1 adds only
  integer ops.

## Root cause
A TPU compile effect (fusion / kernel binary) of the plain `decode_b16` programs under rs1; exact location
undetermined. What was shown:
- Bisect (gate:variant_parity, b16, rs1): bsid identity all-off PASS; bsmx (input-kernel off) and bsrg (row-gather
  off) FAIL with the identical lane set; bsps (plan-slots off) PASS. Production (both on) is the odd program.
- gate:mxfp8_probe (mxp2-20261204-101912 rs1, mxpid2-20261204-103810 identity): both qdq paths exact vs a numpy MXFP8
  reference (0 mismatches, 3 arms, 31 steps); the plain programs reproduced the divergence, but **inside the probe
  programs (extra checksum outputs) all arms were equal**: the probe changes compilation and hides the effect.
- The only checksum that differed across arms (`c:yp`, the full per-chip down-GEMM output) differed in the identity
  control too: it includes dead/padded slot rows whose content is undefined and masked downstream. First read as
  "first divergence"; withdrawn after the control.
- HLO: the two single-flag-off variants share identical Mosaic bodies for slot/up/down kernels; production's differ.

## How it was attacked
- Worked: one-flag-off bisect with an identity control arm; probe run with an identity control; CPU audit that every
  placement-dependent value is an integer.
- Dead ends: reading the probe's first differing tensor without a control (it was undefined padding); probe-based
  localisation (non-transparent, see [observing-the-production-program](../../dead-ends/observing-the-production-program.md)).

## Fix
Pre-registered (before the run) switch of the acceptance criterion: certify production (rs1 + bundle + rope_roll)
plain decode against the sharded CPU fp32 oracle on held-out prompts at b1/b16 instead of bitwise vs the old path.
hop-20261204-110505: merged oracle decode_parity PASS -> bundle stays default at b>1. A FAIL would have reverted
b>1 buckets to the old path. Spec launches kept the bundle pinned off until a spec-only parity passed; it did (svo/svos-20261204, greedy + sampled
bitwise), and the bundle is now the spec default too.

## Cost
~5 h of pod runs (run ids svp 06:10 to hop 11:05: bisect x4, probe x3 incl. an admission refusal, oracle shards) [estimate].

## Generalizable rule
Bitwise-vs-old-path equivalence of a kernel swap can depend on placement and batch bucket; when it does, certify
against an independent oracle instead of chasing bits. Always run a control arm (identity / all-off) before reading a
probe, never read a checksum over buffers with dead or padded rows, and confirm the divergence still occurs inside the
probe program before localising with it.

## Evidence
- `ergo-private/notes/r1-tpu-results.md` rows svp, bisect (bsid/bsmx/bsps/bsrg), mxfp8 probe, hop
- `ergo-private/notes/mxfp8-rs1-handover.md` (decision tree, result, CORRECTION, pre-registered certification);
  `notes/spec-path-parity-handover.md` "Bundle vs rs1"
- `ergo-private` (private history 9aa5156) (bisect), d7d67c4 (probe + prereg), aa66f0c (correction), d77cd83 (hop PASS)
- Related: [ker-022](../kernels-pallas-mosaic/022-standalone-equal-kernel-differs-in-model.md),
  [sharded CPU oracle](../../proven-paths/sharded-cpu-oracle-merge-from-run-tree.md),
  [load-027](../loading-checkpoints-memory/027-probe-program-refused-by-activation-admission-reserve.md),
  [num-023](023-tpu-judge-failed-identically-across-flag-variants.md) (same day: TPU-judged bucket parity failed
  identically on three variants -> CPU-oracle certification)
