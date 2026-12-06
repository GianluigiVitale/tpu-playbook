---
id: INC-load-2026-12-04-probe-refused-by-activation-reserve
title: A diagnostic probe program was refused by memory admission (temp 2.24 GB > 1.5 GB activation reserve); the run was INVALID
date: 2026-12-04 / 2026-12-04
project: amazon-ergo
tags: [symptom:oom-hbm, symptom:crash, layer:runtime, layer:evaluation, hw:v4-64, stack:jax, stack:xla]
status: fixed
---

# Probe program refused by the activation admission reserve

## Context
ergo-tpu-v4-64 admits every compiled program by its `memory_analysis()` temp size against
`runtime.activation_reserve_bytes` (default 1.5e9, `ergo_tpu/config.py:221`; check in `ergo_tpu/runtime/compile.py:197`)
so live compiles cannot OOM the resident weights + KV. gate:mxfp8_probe live-compiles extra `decode_b16` programs
that return per-layer checksums plus the full xf / qdq tensors of every step.

## Symptom
mxp-20261204-094807:
```
memory admission: temp <tmp> B > activation reserve 1500000000 B      (temp ~2.24 GB)
```
Gate status INVALID (an admission refusal of a probe compile is INVALID by the gate's own rule, never read).

## Root cause
Probe programs carry extra outputs and live buffers, so their temp size exceeds what production programs need; the
reserve is sized for production.

## How it was attacked
- What worked: the refusal message gave the probe's temp size (~2.24 GB against the 1.5e9 reserve); a rerun with a
  larger per-run reserve completed, and so did its identity control.
- Dead ends: none recorded.

## Fix
Re-run with `runtime.activation_reserve_bytes` = 2.6e9 (mxp2-20261204-101912 and the identity control
mxpid2-20261204-103810 both completed). The reserve is a per-run runtime knob, so production keeps 1.5e9. Alternative in the runbook: drop arms (`"plain": false` or `"probe_other": false`).

## Cost
One refused probe run (run ids 09:48 -> 10:19 to the successful rerun) [estimate].

## Generalizable rule
Diagnostic / probe programs need their own, larger admission reserve; size it from the probe's `memory_analysis()`
before launch rather than reusing the production reserve, and keep the refusal fail-closed (INVALID, not a crash).

## Evidence
- `ergo-private/notes/r1-tpu-results.md` row "mxfp8 probe" (first attempt refused: temp 2.24 GB > 1.5 GB;
  reruns at activation_reserve 2.6e9); `notes/mxfp8-rs1-handover.md` "Launch"
- `ergo-tpu-v4-64/ergo_tpu/runtime/compile.py:197-198`, `ergo_tpu/config.py:221` @ d77cd83
- Related: [num-022](../numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md)
