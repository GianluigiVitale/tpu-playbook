---
id: INC-serve-2026-05-30-batched-serving-not-batch-invariant
title: Greedy outputs changed with batch composition (and between identical quantized runs); batched serving is not batch-invariant
date: 2026-05-30 / open
project: mxu-numerics, deepseek-v4.1, qwen3.8-27b
tags: [symptom:drift, symptom:parity-mismatch, layer:serving, layer:model-math, hw:v5e, hw:v6e, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: mitigated
---

# Batched serving is not batch-invariant

## Context
Four projects, same root cause:
- study-a Phase 0 (v6e, BF16, 520 AdvBench prompts, vllm-tpu 0.20.0), 2026-05-30.
- mxu-numerics: v5e and v6e, vllm 0.20.0 (June 2026); SERV-01 on v6e-8 TP=4, vllm-tpu 0.31.0, 2257 prompts,
  identical engine config (2048 x 128 blocks, max_model_len 32768, prefix caching on, seed 42, greedy), 2026-10-10.
- DeepSeek-V4.1 on 24 v4 chips, tpu-inference v0.32.0 fork, 2026-10-26.
- Qwen3.8-27B on v4-8 hosts, vllm-tpu 0.30.0, 2026-10-03.

## Symptom
- study-a: greedy decode bitwise deterministic at batch 1 (64/64) but 29.6% exact match run-to-run under continuous
  batching; divergence around token 70; 8.1% of LlamaGuard verdicts flipped between identical runs.
- mxu (June): run-to-run 0%; changing batch composition BF16 22% / FP8 53%; seed BF16 11% / FP8 0% (`a6b0d34`).
- mxu (Oct, v6e): BF16 R1 (mns 64) vs R3 (mns 8) 1624/2257 differ (batch floor, `80ffcdd`); BF16 same config one outcome
  (0/2257 across 3 instances); FP8 R5(A) vs R5(v6eh) 1853/2257 differ; INT8 R7 vs R7p on the
  SAME instance 2046/2257 differ; each outcome reproduces exactly when it recurs; scheduler preemption count changes with
  the outcome (6 vs 10). On v5e a single outcome.
- DSV4.1: bucket T=16 -> T=2 moved near-tie tokens; bitwise isolation 14-19/56 in bf16 vs 56/56 in fp32.
- Qwen: non-spec batch 8 vs batch 1 flipped 4/8 rows; at 262k/64 one flip at token 245 with gap exactly 0.25 (2 bf16 ulps).
- First guess in mxu: "FP8 is reproducible" (wrong) and hardware differences.

- Outcome classes, not noise (artifact ledger, v6e SERV-01, three runs per quantized config) [measured there]:

  | format | outcome A | outcome B | preemptions A / B |
  |---|---|---|---|
  | FP8 | 1 run | 2 runs, byte-identical | 3 / 4 |
  | INT8 | 1 run | 2 runs, byte-identical | 10 / 6 |

  Twins in different classes differed on up to 2,046 / 2,257 prompts; twins in the same class on 0. The scheduler
  preemption count is the only logged quantity that separates the classes.

## Root cause
Batch composition changes matmul shapes and reduction order; with bf16 logits near-ties flip, and quantized (FP8/INT8)
matmul kernels are not batch-invariant. Timing-dependent batch composition (scheduler preemptions, KV pool sized from free
HBM) makes run-to-run outcomes differ under load. Supported, not proven, for the quantized two-outcome case: at
`max_num_seqs=1` both formats are reproducible (0/260, twice each, cold and warm compile). Qwen: HF fp32 confirmed a genuine
near-tie at the flip (gap 0.328 nats).

## How it was attacked
- What worked: decomposing drift into run-to-run, batch, seed, backend and precision floors; the decisive cheap test
  mns=1 twice each; looking up the fp32 reference top-2 gap at every flip.
- Dead ends: cold vs warm compile (ruled out: A's R7 cold == v6eh's R7p warm); normalized engine logs identical apart from
  timings.

## Fix
No fix to the kernels by default. Mitigations:
- Log scheduler preemptions, recomputes, cache evictions and chunk splits per run, and bucket twin comparisons by them;
  explain an r1 != r2 by those events before suspecting hardware (one program on one chip was bitwise repeatable in
  every gate of the same study, incl. 0/2,257 BF16 serving twins).
- Report against a measured twin floor (same config, same instance repeat) per precision and per generation; log scheduler
  preemptions; pin `num_gpu_blocks_override` identically; seed only at engine level.
- Gate request isolation in fp32; judge bf16 by a pre-declared margin bar where every divergence must be a near-tie (Qwen:
  flip OK only if batch-1 top-2 gap <= 0.25 nats).
- DSV4.1: `DSV41_TP_REDUCE=fixed` (f32 fixed-order shard reduction, fork commit) gives partial invariance at +18-21%
  step time; isolation still 14-19/56 in bf16 [reported].
- Proven alternative in mxu: deterministic, batch-invariant serving inside vLLM-TPU by import-time monkeypatch (full pin
  "P3"): 256/256 greedy 512-token outputs identical v5e vs v6e and on same-instance repeats; throughput vs stock 0.927 on
  v6e, 1.495 on v5e [reported] ([private notes: mxu-numerics]; k5 §2 item 1).

## Cost
mxu: a wrong published claim ("FP8 is reproducible") had to be corrected (`4ef34fd`) [reported].

## Generalizable rule
Never assume greedy == deterministic under batching. Before comparing configs, precisions or hardware, measure the
same-config twin floor for each precision; decide early whether bitwise batch invariance is a requirement, because it
decides which kernels you can use. Define correctness as "agrees with the fp32 reference except at measured near-ties".

## Evidence
- [private notes: mxu-numerics] (June decomposition), `@ 12bdd61`, `@ 4365cae`, `@ 80ffcdd` (Oct v6e outcomes);
  [private notes: mxu-numerics] 2026-10-10 addenda
- [private notes: mxu-numerics]
  (`ServVsixFpEightOutcome{A,B}Runs` 1/2, `ServVsixFpEightPreempt{A,B}` 3/4, `ServVsixIntEightOutcome{A,B}Runs` 1/2,
  `ServVsixIntEightPreempt{A,B}` 10/6; source [private notes: mxu-numerics]),
  [private notes: mxu-numerics] L223 ("SERV-01: the v6e quantized floor, run by run"); [private notes: mxu-numerics reproduction evaluation]
  §2.4, §4 P-5
- [private notes: study-a] §4
- [private notes: deepseek-v4-port] lines 35, 54; fork [private notes: tpu-inference fork]
- [private notes: Qwen3.8-27B]
- `ergo-private/notes/playbook-src/mxu.md` §14, §15; `ergo-private/notes/playbook-src/ops-infra.md` §31;
  `ergo-private/notes/playbook-src/deepseek.md` §43; `ergo-private/notes/playbook-src/qwen.md` §B13;
  `ergo-private/notes/k5-mxu.md` §2 item 1
- Related: [001](001-cross-request-leak-unpaged-prefill.md) (isolation gate), [018](018-sampler-rng-depends-on-batch-rows.md),
  [020](020-engine-defaults-silently-changed.md) (backend change also moves outputs)
