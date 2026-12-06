---
id: INC-xla-2026-08-29-debug-observer-changes-executable
title: Debug callbacks and tensor taps changed XLA fusion, so the instrumented run was not the run being debugged
date: 2026-08 (glm Gate D, day unknown); 2026-08-29 (qwen-flash-v6e); 2026-10-11/12 (mxu-numerics) / 2026-08-29 (rules adopted)
project: glm-5.x, qwen-flash-v6e, mxu-numerics
tags: [symptom:parity-mismatch, symptom:wrong-output, layer:compiler, layer:evaluation, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:pallas]
status: mitigated
---

# Debug callbacks and tensor taps changed XLA fusion, so the instrumented run was not the run being debugged

## Context
- GLM-5.x greenfield Gate D diagnostics on v4-64 (DB541, DB551), JAX 0.10.1, Aug 2026.
- qwen-flash-v6e Gated Residual localization on v6e-8 (all-nine boundary callbacks, single-callback v2), 2026-08-29.
- mxu-numerics ORDER-ISO / XGEN-PIN harnesses (pure-JAX Llama-3.1-8B, hashed vs plain executables), v4/v5e/v6e, jax 0.11.0,
  2026-10-11/12.

## Symptom
- GLM: a captured tensor looked plausible, but the production result changed when it was captured.
- qwen-flash-v6e: multi-callback captures changed outputs.
- mxu-numerics [measured]: hashing an intermediate changed logits at 8,438 positions (gate G1b); adding probe kernels changed
  them at 152,928 (N1). Changing only the row tile of XLA's in-model dots (256 -> 512) changed 5.23% of positions on v6e
  while standalone dots were tile-invariant (0/463M).

## Root cause
Returning or materializing an internal tensor, or adding `jax.debug.callback`/ordered callbacks, acts as a fusion barrier
and changes fusion and reduction association; an accepted hidden callback changed the executable class (GLM DB551).
Confirmed by comparing instrumented vs uninstrumented outputs.

## How it was attacked
- What worked: single-callback designs, capture of only the smallest missing value, pre-hooks that return nothing,
  same-input offline replay of captured inputs, HLO dumps.
- Dead ends: multi-callback captures (qwen [private commit], single-callback negative [private commit]); a hidden callback to capture
  state (GLM, permanently rejected); a perturbing layer-1 RMS observer (retired, GLM `6f96ba5f`).

## Fix
Rule in both projects: an observation is accepted only if the observed run keeps exact raw output (tokens, full
distribution/log-probs, DSA/QSA state) vs the uninstrumented run; otherwise reuse sealed bytes or replay offline
(qwen `docs/observability-playbook.md` §7; GLM GATE_D_LESSONS "Observer-effect rules"). mxu: keep plain and
instrumented executables separate; gate XO (plain == hashed on the hashed rows).

## Cost
unknown (part of multi-week parity campaigns) [reported as recurring].

Numbers to remember (mxu-numerics, Llama-3.1-8B, 177,916 positions): a second consumer of one intermediate (a hash) moved
8,438 positions; adding probe kernels on the side moved 152,928 (86 %), although the reference computation itself was unchanged. The N1 count
equals the X6 `C2raw` vs `C2` count in [ker-014](../kernels-pallas-mosaic/014-xla-elides-bf16-rounding-of-pallas-output.md),
so treat any count near that value as "the program changed", not as a numerics finding.

## Generalizable rule
On TPU, debug taps are not free: verify the instrumented run is bit-identical to the uninstrumented one (and ideally the
executable fingerprint is unchanged) before trusting the tapped value; prefer host-side observation outside jit.

## Evidence
- [private notes: qwen-flash-v6e] §7
- [private notes: glm-5.x] (2026-08-29); `docs/greenfield/GATE_D_LESSONS.md` "Observer-effect rules" (at `1101451b^`)
- [private notes: mxu-numerics] (checked 2026-12-02):
  [private notes: mxu-numerics] `gates.G1b_probe_path.positions_logits_differ = 8438`
  (G1 plain repeat: 0/10,240) and `gates.G4_row_tile_control` (9,302 positions = 5.23 %, 31 flips);
  [private notes: mxu-numerics] `null_order.N1_probe_path.positions_logits_differ =
  152928` (gate N1 defined in [private notes: mxu-numerics] L209); [private notes: mxu-numerics]
  (standalone row tiles, 0 differences); [private notes: mxu-numerics reproduction evaluation] §2.3, §2.4, §4 P-3, P-4
- `notes/playbook-src/glm.md` §28 and dead ends; `notes/playbook-src/qwen.md` A6; `notes/h2-moe-qwen.md` §3 item 5
- Related: [006](006-hlo-dump-missing-backbone-cache-on.md), [007](007-excess-precision-drops-astype-rounding.md)
