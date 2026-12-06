---
id: INC-xla-2026-10-12-long-seq-fusion-scoped-vmem-oom
title: E1001 CompileTimeScopedVmemOom at long sequence buckets from XLA fusing attention intermediates
date: 2026-10-12 / 2026-10-12
project: mxu-numerics
tags: [symptom:crash, layer:compiler, hw:v5e, stack:jax, stack:xla]
status: fixed
---

# E1001 CompileTimeScopedVmemOom at long sequence buckets from XLA fusing attention intermediates

## Context
mxu-numerics XGEN-ABL ablation rungs: pure-JAX Llama-3.1-8B forward with custom attention, v5e (`v5eh`), jax 0.11.0 /
libtpu 0.0.44. 2026-10-12. (Tag note: VMEM is on-chip scoped memory; the vocabulary has no `oom-vmem` tag.)

## Symptom
Plan row 307 (long_context, T=6147, padded Tp=8192) failed:
```
RESOURCE_EXHAUSTED: E1001: CompileTimeScopedVmemOom
```
XGEN-PIN's rungs (which differ from the ablation rungs only inside attention) compiled fine up to 24,576 on the same
host. Whether the same ablation programs compiled on v6e is not recorded in Amendment 3 (the "fits on v6e, not on v5e"
reading in playbook-src is unverified).

## Root cause
XLA fused across sequence-length-sized attention tensors (scores -> softmax -> probabilities). The log does not name
the fusion. Confirmed by the fix (breaking the fusion removed the OOM).

## How it was attacked
- What worked: `lax.optimization_barrier` on the big intermediates, only above a shape threshold.
- Dead ends: none recorded. Afterwards the v5e stages were split over the two admitted v5e hosts (Amendment 4,
  `6606b5b`); the preemption that playbook-src gives as the reason is not in that commit (unverified).

## Fix
`lax.optimization_barrier` on the scaled scores, the softmax numerators and the bf16 probabilities, only for Tp >= 8192
(`7a7a7c4`). Lowered text verified identical below the threshold (CPU test vs the pre-fix collector); split programs
bitwise equal on CPU; long rows recomputed on all generations; every row records its code revision.

## Cost
Long-context rows recomputed on all generations [reported].

## Generalizable rule
For `CompileTimeScopedVmemOom` at long T, block fusion with `optimization_barrier`s around big intermediates, gated by
shape so shorter programs stay byte-identical, and prove the unchanged programs lower identically.

## Evidence
- [private notes: mxu-numerics] L195-200 (per h3); [private notes: mxu-numerics] Amendment 3
- [private notes: mxu-numerics] (XGEN-ABL update)
- `notes/playbook-src/mxu.md` §27; `notes/playbook-src/ops-infra.md` §25; `notes/h3-mxu-misc.md` item A.7;
  `notes/LESSONS.md` 2.12
- Related: [015](015-sparse-prefill-chunk-compile-hbm-oom.md), `../kernels-pallas-mosaic/` (Pallas VMEM walls)
