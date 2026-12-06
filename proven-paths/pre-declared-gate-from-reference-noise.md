---
id: PP-pre-declared-gate-from-reference-noise
title: Two independent oracles plus a quality gate whose bar is the reference's own measured noise, committed before the first TPU run
projects: [deepseek-v4.1, glm-5.x, qwen3.8-27b]
tags: [layer:evaluation, layer:model-math, hw:v4-64, stack:jax]
last-verified: 2026-10-26 on 24 v4 chips (DeepSeek-V4.1-Flash), tpu-inference v0.32.0, jax 0.11.2, libtpu 0.0.48
---

# Pre-declared quality gate from the reference's own noise

## When to use
Before judging any config (dtype, act-quant, kernel swap) on a quantized model whose "correct" output is itself noisy
(fp8/fp4 reference vs fp32). Avoids moving goalposts, which cost GLM weeks (four changes of correctness authority).

## Recipe
1. Get two independent oracles to agree first (V4.1: the checkpoint's own `inference/model.py` and HF; 2.7e-6 in fp32).
2. Measure the reference's noise: fp8-vs-fp32 logit differences (V4.1 p99 pair 3.07 logit).
3. Commit `GATE.md` and `gate.py` before the first TPU run; every config is judged against the same bar.
4. Keep real-weight teacher-forced dumps in the bucket with sha256 (realdump/realdump3) and a chunked scorer for long T.
5. Judges fail closed: rc 1 on FAIL, rc 2 INVALID on 0 comparisons or wrong prompts (audit items 17-19, 34).
6. Same idea in other projects: Qwen declared acceptance tests T-CORR/BATCH/MTP/LONG/PREFIX/SOAK/QUANT/PERF up front;
   GLM pre-registered abort and INFRA-vs-verdict classifiers in its gate orchestrators ([private notes: glm-5.x]).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Oracle agreement (official code vs HF) | 2.7e-6 fp32 | reported | CPU, 2026-10-25 | [private notes: deepseek-v4-port] |
| Reference noise | p99 pair 3.07 logit (fp8 vs fp32) | reported | CPU, 2026-10-25 | [private notes: deepseek-v4-port], REPORT_noise |
| Gate Q1 with ACT_QUANT=all | PASS 616-623 / 636-641 | reported | 24 v4 chips, 2026-10-26 | [private notes: deepseek-v4-port] |
| Gate Q1 without act quant | FAIL (d = 3.13) | reported | same | same |
| MXFP8 act fake-quant cost | +1.5-2.3 % of MoE time; MoE error 8x lower vs official | reported | same | `ergo-private/notes/ref-h2/dsv41_noise_REPORT.md` §2 |

## Pitfalls
- Gates and judges that pass with zero comparisons (`ALL_EQUAL` printed with 0 compared; PASS at 787 of 992).
- A gate computed from a subsample of the first n rows only hit the easy regime (false "100 % bit-exact", real ~98.7 %).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` "Proven paths" (official-code oracle, pre-declared quality gate); incidents 37, 39
- `ergo-private/notes/k1-glm-main.md` §A3 (owner pivots); `ergo-private/notes/k5-mxu.md` §3 item 6
