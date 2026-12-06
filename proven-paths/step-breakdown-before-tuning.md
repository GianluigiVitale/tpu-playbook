---
id: PP-step-breakdown-before-tuning
title: Break the step down by category (weights, collectives, copies, small fusions, host) in device time before choosing what to optimize
projects: [qwen3.8-27b, glm-5.x, deepseek-v4, deepseek-v4.1, mxu-numerics]
tags: [layer:compiler, layer:collectives, hw:v4-64, hw:v6e, stack:xla, stack:jax]
last-verified: 2026-10-04 on v4-8 (Qwen3.8-27B, vllm-tpu 0.30.0); 2026-09-19 on v4-64 (GLM)
---

# Step breakdown before tuning

## When to use
Before any perf work. Kernel microbenchmark wins regularly vanish end to end (DeepSeek Pallas decode 1.4-4.3x at the
core, 1.000x end to end).

## Recipe
- Capture an XPlane trace of a few warm steps; classify ops by category from HLO (weight-streaming dots, collectives
  incl. waits, copies/layout, small fusions, custom calls, gathers, sort, control). Parsers:
  `glm-tpu scripts/analysis/parse_xplane.py` (agrees with xprof `hlo_stats` within 1 %), `Qwen3.8-27B
  tests/perf/{profile_decode.py,xplane_summary.py}`, `ergo-private/notes/ref-h2/perf_step.py`.
- Compare to the roofline: v4 bf16 weight streaming via XLA reaches ~1.12-1.16 TB/s.
- Microbenchmark by "slope": run the body n=1 and n=17 times inside one program; cost = difference / 16 (removes the
  ~0.35 ms dispatch floor). DeepSeek decode: step_s = (T(N2)-T(N1))/(N2-N1), min of 3.
- Report kernel numbers in device time: host `sync` timing carries ~138 us per call (v6e) and hid a 2.83x device cost
  as 1.10x.
- Never read host overhead off a trace (profiler inflates the inter-step gap 0.73 -> 4.24 ms); use TPOT - device step.
- Budget op count: ~11k small fusions = 22 ms (V4.1); ~6,700 ops ~5 ms (Qwen).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Qwen b1 step anatomy | 18.65 ms = 11.18 weight streaming (12.93 GB at 1.12-1.16 TB/s) + 2.23 all-reduce (128/step) + 1.39 copies + 1.35 small fusions + 0.66 logits/sampler | reported | v4-8, 2026-10-04 | [private notes: Qwen3.8-27B] §2 |
| Wins found from it | b1 21.9 -> 18.65 ms (+17 %), 52.9-54.5 tok/s, c64 ~1,979 tok/s (`MIN_TOKEN_BUCKET=16`, `--mamba-cache-dtype float32`; `ROPE_CACHE_ROW_MAJOR=1` was adopted too but its gain was never measured alone, see [xla-012](../incidents/compiler-xla-compile/012-narrow-minor-dim-relayout-copies.md)) | reported | same | same |
| GLM 8-layer prefill step | 200.8 ms = collectives 64.0 + custom calls 48.5 + gathers/slices 44.2 + fused compute 22.8 + sorting 12.3 + data movement 6.2 + control 2.2; attention kernel itself 1.8 ms | reported | v4-64, 2026-09-19 | `D4_P4_PROGRESS_20260919.md` ([private notes: glm-5.x], research archive of 2026-09-22) |

## Pitfalls
- Per-step copies hide in "data movement": a narrow table (rope `bf16[1M,64]`) relaid out every step (0.25 ms); a
  whole-pool f32 cast per call (1.5 ms); `lax.scan` over stacked weights copying each layer's weights (~3.7 ms/call on v6e).
- Median-only wins can hide tail regressions (bounded owner buffers: median -44 %, p99 1.9 -> 3.3 ms).
- The JAX profiler server shuts down when its handle is garbage-collected (GLM incident 22).
- Step time is not interpretable on shared hosts under load (a pristine run 5.4x slower at load 352).

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 5; `ergo-private/notes/k4-qwen.md` §1c
- `ergo-private/notes/h1-glm-family.md` §A item 1; `ergo-private/notes/k1-glm-main.md` §B items 3-4
- `ergo-private/notes/h3-mxu-misc.md` §B items 8-9; `ergo-private/notes/k2-glm-research.md` §3
