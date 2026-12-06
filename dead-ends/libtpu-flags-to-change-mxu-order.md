---
id: DE-libtpu-flags-to-change-mxu-order
title: Using libtpu / XLA flags to make one TPU generation reproduce another's matmul accumulation order
date: 2026-10 (MECH-14)
projects: [mxu-numerics]
tags: [layer:compiler, layer:model-math, hw:v4, hw:v6e, hw:v5e, stack:libtpu, stack:xla]
verdict: dead
---

# libtpu flags to change the MXU order

## The idea
v6e folds K in 256-lane chunks, v4/v5e in sequential 128-lane passes. If a flag changes how XLA tiles the dot, v6e could
produce v5e bits without custom kernels.

## What was tried
MECH-14 sweep of `LIBTPU_INIT_ARGS`, including `xla_tpu_enable_dot_strength_reduction=false` and the megacore
single-core flag (`scripts/run_mech14_flags.sh`, [private notes: mxu-numerics] in a study worktree).

Measured sweep on v4 ([private notes: mxu-numerics], one flag per process, jax 0.11.0 / libtpu 0.0.44, per-core devices)
[measured there]:

| flag | accepted | block / group / batch (M>=8) maps | M=1 map |
|---|---|---|---|
| `--xla_tpu_accumulate_into_mrb=true` / `=false` | yes | unchanged | unchanged |
| `--xla_jf_accumulation_reassociation=false` | yes | unchanged | unchanged |
| `--xla_tpu_use_associative_reordering=false` | yes | unchanged | unchanged |
| `--xla_tpu_enable_dot_strength_reduction=false` | yes | unchanged | **changed: M=1 now equals M=8** |
| unknown-flag control | rejected ("Unknown command line flag") | - | - |

The unknown-flag control proves the "rejected" detector works; "accepted" does not mean "acted". The same five flags
were swept on v5e and v6e with the same reading ([private notes: mxu-numerics]).

## Why it failed
No flag changed the M >= 8 order ("insensitive"). The order is below what those flags control. Flags can still change
numerics locally: `xla_tpu_enable_dot_strength_reduction=false` made M=1 rows match M>=8 on v6e and on v4 (table above), and the
megacore single-core flag changes v4 results at M=1/M=8; neither reproduces another generation's order
(`ergo-private/notes/h3-mxu-misc.md` §A item 3; `k5-mxu.md` §2 item 7).

## Cost
One sweep. [reported]

## Revisit only if
A libtpu release exposes accumulation-order controls. Working path: order-pinned Pallas matmuls and fixed row sums
([proven](../proven-paths/pinned-order-deterministic-serving.md)), at 1.45-1.73x decode-step cost (v6e 1.45x, v5e 1.54x, v4 1.73x).

## Evidence
- `ergo-private/notes/playbook-src/mxu.md` "Dead ends" (libtpu flags)
- [private notes: mxu-numerics]
  (`settings.<flag>.changes_vs_baseline`, `settings.ctl_unknown_flag.acceptance = rejected`), runner
  `scripts/run_mech14_flags.sh`, analysis [private notes: mxu-numerics]; [private notes: mxu-numerics reproduction evaluation] §2.5, §4 P-10(a)
- Related: [../incidents/numerics-parity/015](../incidents/numerics-parity/015-m-below-8-takes-different-dot-path.md)
