---
id: PP-on-device-decode-loop
title: Keep the decode loop and sampling on device (uniform bank, one small readback per step or per chunk)
projects: [glm-5.x, deepseek-v4.1]
tags: [layer:serving, layer:sampler, layer:runtime, hw:v4-64, stack:jax]
last-verified: 2026-09-19 on v4-64 (GLM-5.2 FP8 native engine, jax 0.10.1)
---

# On-device decode loop

## When to use
Whenever host work per token is comparable to the device step. DeepSeek-V4.1 on vLLM had ~68 ms of host work per token
against 78-80 ms of device time (prep/dispatch ~28 ms, sampling/sync ~40 ms).

## Recipe
- GLM D4 "compact on-device request loop": the request's sampling uniforms (SHA-256-derived 24-bit fp32 uniforms) are
  placed on device once per request (a "uniform bank"); each step indexes it by `position - prompt_len + 1`. The step
  returns one int32 vector (token, all-owner health, next position, context length) read once. Timing and state
  admission merged into one fleet vote (votes/token 3 -> 2). Out-of-range index or non-finite uniform -> health false.
- All hosts then sample identically with zero per-token host traffic; sampling is deterministic per request.
- Upstream template for a multi-step loop: tpu-inference `continue_decode`
  ([private notes: qwen-flash-v6e]): `lax.while_loop`, EOS checked every
  N steps, per-step rng keys as an array, routed experts recorded per step.
- Key samples on (request seed, absolute position) with `fold_in`, never on batch layout (a torch_xla sampler that drew
  one array per chunk changed samples when a retry had fewer rows).
- Device sampler for big vocab (kaggle glm53-flash, v5e): `approx_max_k` candidates with the exact argmax forced in,
  top-p by 24-step bisection instead of a sort (XLA sort ~2 ms/token on v5e).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| D4 on synthetic weights | 14.109 -> 14.714 tok/s (+4.29 %, 2.9 ms/token); per-token uniform `device_put` 100 -> 0 | reported | v4-64, 2026-09-19 | `D4_P4_PROGRESS_20260919.md` ([private notes: glm-5.x], research archive of 2026-09-22) |
| D4 on real weights | 13.32 -> 14.05 tok/s (+5.44 %); executable temp +512 bytes | reported | same | same |
| V4.1 host overhead (motivation) | 151 ms step = 28 ms host exec + 120 ms sample/wait vs 78-80 ms device | reported | 24 v4 chips, 2026-10-26 | [private notes: deepseek-v4-port] §5 |

## Pitfalls
- The profiler inflates the inter-step gap (0.73 -> 4.24 ms at b1): derive host overhead as TPOT minus device step.
- Host thread oversubscription can dominate: a numba pool of 240 threads took 13 ms/call (50 ms/step); capped at 16:
  1.1-1.6 ms.

## Evidence
- `ergo-private/notes/k1-glm-main.md` §B item 1; `ergo-private/notes/k4-qwen.md` §4a, §4b
- `ergo-private/notes/LESSONS.md` §5a item 1; `ergo-private/notes/h2-moe-qwen.md` §2
