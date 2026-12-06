---
id: INC-ker-2026-07-07-interpret-mode-vs-tpu
title: Pallas interpret mode on CPU is not a TPU stand-in: it hides unwritten windows and native bitcasts, and cannot run production shapes
date: 2026-07-07 / recurring (last seen 2026-12-03)
project: glm-5.x, amazon-ergo, other
tags: [symptom:silent-failure, symptom:wrong-output, symptom:oom-host, symptom:segfault, layer:kernel, layer:evaluation, hw:cpu, hw:v4-64, stack:pallas, stack:mosaic, stack:jax]
status: mitigated
---

# Pallas interpret mode diverges from TPU

## Context
Ports test Pallas kernels on CPU with `interpret=True` (GLM cpu32 suite, DeepSeek parity harnesses, tpu-inference
tests). Occurrences of the gap between interpret mode and the real Mosaic/TPU path:
1. GLM 2026-07-07: MLA v2 `pack_new_kv` OOB read (incident 001).
2. GLM 2026-07-08: MLA v2 DCP decode with kv_packing > 1; the interpret branch of `load_bkv` asserted `kv_packing == 1`.
3. GLM 2026-07-19: `GLM_DSA_DECODE_INTERPRET=1` arm on the pod to test whether the Mosaic `dsa_sparse_decode` kernel
   caused a corruption.
4. GLM 2026-09-19: grouped routed-expert forced empty grid row (incident 003).
5. GLM 2026-09-20: public fused EP MoE adapted to EP32, CPU DMA interpretation.
6. harness-eval study on tpu-inference @1721f43f (date unverified; k2 dossier log entry): bitwise CPU forward of the engine.
7. ergo-tpu-v4-64 2026-12-03 (v4-64): a Pallas local-ring decode kernel passed its CPU interpret tests.

## Symptom
1. Positive case: interpret raised `IndexError` on the exact OOB the TPU halted on (bounds checks were off on TPU).
2. Zero test coverage for the packed read at kv_packing > 1 until the assert was removed.
3. Engine-core init died after ~2 h (Ray actor died, OOM-killer/SIGSEGV class): the interpreter unrolled the decode
   kernel into an enormous XLA graph at top-2048 x 640 production shape. Hypothesis left untested.
4. All 21 CPU kernel tests (including all-empty ownership) passed; on TPU 16,384 nonzero f32 per host.
5. "Full CPU DMA interpretation could not complete."
6. "Bitwise CPU forward unusable (Pallas interpret raises)."
7. E0200 RuntimeUnexpectedCoreHalt on its first TPU call: interpret mode does not trap an out-of-range DMA. The kernel
   was parked pending a single-host repro.

## Root cause
Interpret mode runs JAX's Python reference model of the kernel, not Mosaic: it does not run native `tpu.bitcast` /
`tpu.memref_bitcast`, does not model what an unwritten VMEM output window writes back, enforces Python indexing bounds
(which the TPU with `disable_bounds_checks=True` does not), and expands the kernel into XLA ops, which does not scale to
production shapes. Each case was confirmed on hardware or by the interpreter failure itself (see incidents 001, 003 and
the GLM RESEARCH_LOG entries).

## How it was attacked
- What worked: using interpret mode for what it is good at: OOB sweeps at block boundaries (raises `IndexError`), small
  semantic tests vs NumPy ground truth; and running TPU-side gates for the rest (identity per tile config, all-empty
  group, DMA/aliasing, all codes of a dtype decode).
- Dead ends: interpret mode as an on-pod discriminator at production shape (3); treating a passing CPU interpret suite
  as proof of TPU correctness (4).

## Fix
Procedure, not code: METHODOLOGY gate G4 runs the interpret-mode OOB sweep on CPU first, then on TPU (one chip per
process, megacore on) the identity, all-codes, empty-group and kv_len-boundary checks. For (2) the interpret branch
was made to execute the packed read, proven byte-equal to the real bitcast round trip under the interpreter for
kv_packing in {2,4,8,32}; the native lowering remains TPU-only.

## Cost
(3) ~2 h of pod time for an inconclusive arm [reported]; (4) a real-weight run plus invalidated speed figures.

## Generalizable rule
Use Pallas interpret mode for boundary/OOB sweeps and small semantic checks only. Anything involving bitcasts, DMA
ordering, aliasing, unwritten outputs, VMEM limits or production shapes must be gated on TPU. Keep kernels' interpret
paths covering every production parameter (no `assert kv_packing == 1` shortcuts).

## Evidence
- `ergo-private/notes/k4-qwen.md` §3.1 (IndexError replay); fork [private notes: tpu-inference fork]
- GLM RESEARCH_LOG ([private notes: glm-5.x]): "2026-07-08 (later) DCP kv_packing>1
  SUSPECT REFUTED on CPU"; "2026-07-19 15:30 Interpret arm: NOT VIABLE"
- [private notes: glm-5.x] (21 CPU tests pass; TPU probe fails)
- [private notes: glm-5.x] "Public fused EP MoE"
- `ergo-private/notes/r1-tpu-results.md` row "KV1 A/B (Pallas local-ring decode)" (kv1-20261203-120109)
- `ergo-private/notes/k2-glm-research.md` (log entry); `notes/METHODOLOGY.md` G2/G4; `notes/playbook-src/glm.md` dead ends
- Related: [001](001-oob-read-ahead-core-halt-at-kv-block-boundary.md), [003](003-empty-grid-row-output-window-not-zero.md),
  [006](006-mosaic-arith-cmpi-on-8bit-values-v4.md)
