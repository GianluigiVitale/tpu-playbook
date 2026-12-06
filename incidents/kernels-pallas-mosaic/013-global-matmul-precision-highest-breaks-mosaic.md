---
id: INC-ker-2026-10-26-precision-highest-bad-lhs-type
title: Mosaic fails with "Bad lhs type" when JAX default matmul precision is set to highest globally
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:crash, layer:kernel, hw:v4, stack:pallas, stack:mosaic, stack:jax]
status: fixed
---

# Global matmul precision "highest" breaks Mosaic kernels

## Context
DeepSeek-V4.1-Flash P2 bring-up on 24 v4 chips (w0-w5), jax 0.11.2 / libtpu 0.0.48, 2026-10-26. fp32 parity runs set
the global default matmul precision to `highest`; the `gmm_fp4` expert kernel runs inside the same process.

## Symptom
```
Bad lhs type
```
(full error text unknown) from Mosaic when the kernel is compiled under a global `highest` default.

## Root cause
The global precision default leaks into the dots inside the Pallas kernel body. The `gmm_fp4` dots are bf16 x bf16
-> f32 by construction, and under a global `highest` Mosaic rejected these bf16 dots ("Bad lhs type") (fork commit, `_moe_body_bf16_dots` docstring). Exact Mosaic rule not established beyond that. A third-party occurrence:
MaxText #5273, where Mosaic failed with "Bad lhs type" until every `lax.dot` in a GDN kernel set
`preferred_element_type=jnp.float32` [reported via a Qwen research report]. The k3 dossier generalizes this as "Mosaic
on v4 rejects a bf16 operand with an f32 (HIGHEST) contract".

## How it was attacked
- What worked: pin the precision inside the kernel calls.
- Dead ends: unknown.

## Fix
The `gmm_fp4` backend wraps the kernel body in `jax.default_matmul_precision("default")` (`_moe_body_bf16_dots`, fork commit), so a process-wide `highest` (used for fp32 parity references) no longer reaches Mosaic.

## Cost
Unknown; small.

## Generalizable rule
Never rely on process-wide `jax_default_matmul_precision` around Pallas kernels: pin `precision` and
`preferred_element_type` on every dot inside the kernel body, and set `highest` only on the XLA reference path.

## Evidence
- [private notes: deepseek-v4-port] line ~20 (private commit)
- [private notes: tpu-inference fork] (commit body + `_moe_body_bf16_dots`, 2026-10-26)
- [private notes: Qwen3.8-27B] line ~111 (MaxText #5273)
- `ergo-private/notes/k3-deepseek.md` §3 item 12
- Related: [014 bf16 rounding elided](014-xla-elides-bf16-rounding-of-pallas-output.md)
