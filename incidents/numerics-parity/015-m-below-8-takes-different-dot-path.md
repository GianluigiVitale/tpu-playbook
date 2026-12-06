---
id: INC-num-2026-06-03-m-below-8-takes-different-dot-path
title: The same row gives different bits at M=1 than at M>=8 (dot strength reduction), so a batch-order probe at M=1 claimed an effect serving never sees
date: 2026-06-03 (mxu-numerics probe claim) / 2026-10-12 (mechanism measured); claim withdrawn (ERRATA E7)
project: mxu-numerics
tags: [symptom:parity-mismatch, symptom:drift, layer:compiler, layer:evaluation, hw:v4, hw:v5e, hw:v6e, stack:xla, stack:jax, stack:vllm]
status: mitigated
---

# M < 8 rows take a different compiled dot path

## Context
mxu-numerics batch-order probe `probe_batch_order.py` on v5e (`f27563d`, June 2026) and later row-tile studies on v4/v5e/v6e
(jax 0.11.0, libtpu 0.0.44).

## Symptom
- June: the paper called "batch changes MXU order, the same lever as cross-generation" "probe-confirmed" (`f27563d`);
  the v5e probe's survive/lost map differed M=1 vs M>=8 in 36/270 cells and 0/270 between any M>=8 pair [reported].
- October: outputs of a row at M=1 differ from the same row computed at M>=8.

## Root cause
XLA dot strength reduction lowers M<8 (especially M=1) differently. Row-tile invariance otherwise holds: 0 of 463M
outputs per generation (v4, v5e, v6e) differ across M=8..2048 (246 cells; bf16, f32, fused epilogue) [measured there]. The probe's order differed only
between M=1 and M>=8, but tpu-inference pads linear-layer inputs to M>=16, so M=1 never runs in serving.

Cross-generation at M=1 (same inputs, 19 seed x K blocks, K = 4..14336): v5e = v6e on every output (0 of 4,980,736),
but v4 differs from both on 0.07 % of outputs at K=4 (17,241 / 262,144) up to 0.89 % at K=14336 (232,733 / 262,144);
at M>=8 v4 = v5e on 0 of 9,961,472 [measured there]. This failed the pre-registered "v4 = v5e at M=1"; the v4 devices
were per-core (megacore off).

## How it was attacked
- What worked: dumping the serving HLO of the vLLM engine (`scripts/hlo_dump_vllm.sh` -> `vllm_shape_audit_*.json`) to
  read the executed shapes; pre-registering a probe on those shapes (MECH-06, `0e8c0e4`).
- Dead ends: extrapolating the M=1 microbenchmark to serving. On v6e `--xla_tpu_enable_dot_strength_reduction=false`
  restored invariance (SP-08). On v4 it was later measured too: with the flag the M=1 order map equals the M=8 map
  (`M1_vs_reference_M8.equal = true`, 0 differing cells), while the block and group maps are unchanged [measured there];
  its speed cost is unmeasured.

## Fix
Claim withdrawn (ERRATA E7). Rule: pad decode rows to >= 8 and fix the padded shape in all parity/token tests.

## Cost
A withdrawn paper claim [reported].

## Generalizable rule
Batch-1 decode, batch-N decode and prefill of the same token can differ in bits; fix padded shapes in parity tests, pad
decode to >= 8 rows, and read the executed shapes from the serving HLO before extrapolating any microbenchmark.

## Evidence
- [private notes: mxu-numerics] E7
- [private notes: mxu-numerics] L326, L610, L842; [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/mxu.md` §20; `ergo-private/notes/h3-mxu-misc.md` A.3; `ergo-private/notes/LESSONS.md` §1 item 7
- [private notes: mxu-numerics]
  (`MoneFourDiffPctKFour`, `MoneFourDiffPctKMax`, `MoneFiveSixDiff = 0`); [private notes: mxu-numerics]
  (`settings.xla_tpu_enable_dot_strength_reduction_false.vs_baseline.batch.M1_vs_reference_M8`);
  [private notes: mxu-numerics reproduction evaluation] §1 item 3, §4 P-6
- Related: [016](016-test-topology-differs-from-production-bits.md), [coll-010](../collectives-sharding-perf/010-decode-token-bucket-padding-taxes-collectives.md)
