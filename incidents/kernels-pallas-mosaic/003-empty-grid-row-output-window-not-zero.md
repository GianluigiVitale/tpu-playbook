---
id: INC-ker-2026-09-19-empty-grid-row-unwritten-output
title: Zero tokens after the first one: a forced empty grid row never wrote its output window, and the aliased zero buffer was not zero on TPU
date: 2026-09-19 / 2026-09-19
project: glm-5.x
tags: [symptom:wrong-output, symptom:silent-failure, layer:kernel, hw:v4-64, stack:pallas, stack:mosaic, stack:jax]
status: fixed
---

# Forced empty grid row left its output window unwritten (grouped routed-expert kernel)

## Context
GLM-5.2 FP8 greenfield native JAX/Pallas engine on the v4-64 pod (WS32 mesh expert=8 x feature=4), jax 0.10.1,
libtpu 0.0.41. Kernel: D1 grouped routed-expert FP8 projection (`glm_tpu/kernels/fp8_grouped_matmul/kernel.py`).
The grid is `(max(owned_count, 1), N/tn, K/tk)`: an owner with no routes gets one forced dummy row. The output is a
zero-initialised HBM buffer passed in through `input_output_aliases` and the kernel does not read its input ref.
Real-weight challenger validation against the DB610 reference trail, 2026-09-19.

## Symptom
Only token 0 (the prefill output) matched; all 28 following decode tokens were id 0. Every finite/metadata health
check passed. Layerwise diagnostic: at layer 3 (first sparse MoE) the update reached 5.4519e35 from a normalized input
peaking at 2.3125; squaring overflowed the fp32 RMSNorm -> zero vector -> tied zero logits -> token 0.
First suspicion: a compiler boundary in the complete graph.

## Root cause
The forced dummy grid row stored output only for live rows, so its VMEM output window was written back to HBM
unwritten. An aliased zero-initialised HBM buffer does not make an unwritten window zero on TPU. Confirmed by a paired
primitive probe at real gate geometry on all 32 chips: the original kernel gave 16,384 nonzero f32 values per host in
empty outputs (two-table gate/up), up to 976 nonzero and occasionally 2-4 non-finite values (bf16 one-table); the
fixed kernel gave exact zeros everywhere, live outputs bitwise equal [measured].
CPU could not see it: all 21 routed-kernel CPU tests (interpret mode, including all-empty ownership) passed.

## How it was attacked
- What worked: layerwise first-step diagnostic (per-layer nonzero count, max|x|, RMS) localized it to the first sparse
  MoE; static review of the grid produced the empty-row hypothesis; a paired TPU probe (original vs explicit store)
  confirmed it.
- Dead ends: splitting execution at layer boundaries (same wrong token: not a whole-graph compiler boundary);
  finite-only health checks (passed a 5e35 activation).

## Fix
`RoutedProjectionConfig(write_empty_slot=True)`: store the zero accumulator at the last K tile for every grid row,
`pl.when((live | write_empty_slot) & (ki == k_tiles - 1))`; now the default and asserted True. Earlier grouped-decode
speed figures were marked as affected (`ab82d0f5`). A residual 17/29 token mismatch was a separate numerics path (D5
decode LSE merge), not this bug.

## Cost
Unknown wall-clock (same day). The earlier synthetic-weight grouped-MoE "speedup" had been measured with this bug
present and had to be invalidated [reported].

## Generalizable rule
Every output block of a Pallas kernel must be written on every grid path, including forced/dummy rows; never rely on an
aliased zero-initialised buffer. Gate kernels on TPU with an all-empty group and assert exact zeros; CPU interpret mode
cannot catch this.

## Evidence
- [private notes: glm-5.x] (TPU confirmation), `@ ab82d0f5` (figures marked affected), `@ 44f4b3e5` (real-weight
  validation); [private notes: glm-5.x] §"TPU confirms the empty-owner bug"
- `glm-tpu @ a41356a4:glm_tpu/kernels/fp8_grouped_matmul/kernel.py` (`write_empty_slot`, line ~237)
- `ergo-private/notes/playbook-src/glm.md` §33; `notes/h1-glm-family.md` §A.12, §B.13; `notes/u1-glm-tpu-methodology.md`
  §6; `notes/LESSONS.md` §2 item 1
- Related: [017 interpret mode vs TPU](017-pallas-interpret-mode-differs-from-tpu.md),
  [case study glm-5.x](../../case-studies/glm-5.x.md)
