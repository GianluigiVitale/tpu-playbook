---
id: PP-precompile-everything-no-live-compiles
title: Multi-host serving calls only precompiled programs (zero live compiles after READY), with a live-compile detector
projects: [deepseek-v4, deepseek-v4.1, glm-5.x]
tags: [layer:compiler, layer:serving, layer:runtime, hw:v4-64, stack:jax, stack:xla, stack:tpu-inference]
last-verified: 2026-07-05 on v4-64 (DeepSeek-V4-Flash, vLLM + tpu-inference fork, jax 0.10.1)
---

# Precompile everything; zero live compiles in multi-host serving

## When to use
Any SPMD engine on several hosts. A live compile during serving lands at different times on different hosts (one v4
host compiled ~21 s slower than the others), and the hosts then launch different programs: the run halts with
"different launch id" (probabilistic: n=20 passed, n=100/200 halted). Raising timeouts does nothing.

## Recipe
1. Live-compile detector: hook `jax._src.compiler.backend_compile_and_load` or the `jax.monitoring` event
   `/jax/core/compile/backend_compile_duration`; any compile after READY is an alarm.
2. Precompile every bucket with the REAL forward output as input (XLA picks layouts from the real producer); a
   dummy-input precompile does not match ([dead end](../dead-ends/dummy-input-precompile.md)).
3. Never build a fresh program per call (e.g. `jax.jit(lambda y: y, out_shardings=tgt)(y)` for a reshard); fold the
   reshard into an already precompiled program with `with_sharding_constraint`.
4. Check precompile coverage: in pure DP, select/sample were precompiled only for `num_reqs % attn_data_size == 0`, so the
   real batch (4 < 32) always compiled live.
5. Keep eager ops out of the serving path (fork incident: eager ops -> per-host compiles -> desync halt).
6. Measure per-host compile time: a pod can report HEALTHY while one host is a consistently slow compiler.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Live serving compiles | 9 -> 5 -> 2 -> 1 -> 0 | reported | v4-64, 2026-06/07 | [private notes: deepseek-v4-port] §7 (`origin/main`) |
| Base eval table after the fix | n=200 with 0 halts | reported | same | same |
| Compile stagger causing the halt | ~21 s on one host | reported | same | [private notes: deepseek-v4-port]; techreport §7; `ergo-private/notes/k3-deepseek.md` §3 item 3 |

## Pitfalls
- The race was misdiagnosed three times ("divisibility", "non-degenerate seq_lens", a "genuine wall"); a whole-log
  compile histogram mixed INIT compiles (jit__allocate 343x) with SERVING compiles.
- `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` alone did not fix it ([dead end](../dead-ends/share-binary-between-hosts-as-halt-fix.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incidents 14, 15
- `ergo-private/notes/h2-moe-qwen.md` §1.2; `ergo-private/notes/k3-deepseek.md` §3 items 1-4
- [private notes: deepseek-v4-port] L392-396
