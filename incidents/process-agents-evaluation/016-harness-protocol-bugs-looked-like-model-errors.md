---
id: INC-proc-2026-06-16-harness-bugs-looked-like-model-errors
title: Benchmark, reference-harness and synthetic-input bugs looked like model or engine errors
date: 2026-06-16 (first seen, DSV4) / open as a class
project: deepseek-v4, glm-5.x, mxu-numerics, other (side project)
tags: [symptom:wrong-output, symptom:parity-mismatch, layer:evaluation, hw:v4-64, hw:v6e, hw:cpu, stack:vllm, stack:tpu-inference, stack:jax, stack:pallas]
status: fixed
---

# Benchmark, reference-harness and synthetic-input bugs looked like model or engine errors

## Context
Accuracy benchmarks, parity references and speed baselines for ports on v4-64 (DSV4, GLM) and an MXU-order experiment
on v6e. In each case the harness, not the model, was wrong.

## Symptom
| Where, when | Looked like | Was |
|---|---|---|
| DSV4 HumanEval, 2026-06 | 19/20 | An unclosed code fence fed to exec as a SyntaxError; 20/20 after slicing after the opening fence ([private commit]). |
| DSV4 MATH | Undercount | String normalization; a SIGALRM-bounded sympy check gave 80 to 82 ([private commit]). |
| DSV4 mmlu_pro / supergpqa | Option-text perplexity recommended "with high confidence" by a research verifier | Measured dual convention: DeepSeek scores by LETTER, 75.0 vs 43 option-text ([private commit]). |
| DSV4 agieval / cluewsc | Gaps vs published | EN-MC subset compared with the full suite (relabelled, [private commit]); `--shots 5` recorded but run 0-shot. |
| DSV4 `summary.json` | Aggregates | Drifted from per-benchmark files after a repatch; now derived every time ([private commit]). |
| GLM sub-cube parity, 2026-07-07 | Multi-page bug for T > 128 | The HF reference ran top-128 sparse DSA: `make_mini_config` bound `index_topk` at import time (`340d3f17`). |
| GLM GSM8K / AIME, July 2026 | Wrong answers | Token-cap truncations: GSM8K 6/32 misses at the 1024 cap; AIME-2026 at 16K: 19/30, all 11 misses truncated, 0 completed-wrong (`566479f0`). |
| GLM perf, 2026-09-19 | Headline 72.1 ms, 64.3 ms, 15.57-15.60 tok/s | The synthetic-weight generator folded both mesh axes, so nominal replicas held different values; receipts downgraded to exploratory (`45dbf17f`). |
| mxu-numerics ORDER-ISO, 2026-10-11 (v6e) | H1 "pinned order changes the next token" met | Pallas arms never rounded logits to bf16 (0 exact ties in 177,916 positions), so they broke every tie: flip 50 % vs 23 % null. Reading withdrawn. |
| side project | Low scores | DeepSeek thinking-by-default ate 900-token budgets ([private commit]). |
| DSV4 long-context CPU reference | Rank flips at L16k | The official reference was not reproducible across thread counts (margin 0.35 vs 1.72). |

## Root cause
Extraction, normalization, surface form, token caps, oracle config and arm dtype were not checked before the model was
blamed. Confirmed per row by the fix restoring the expected number or by a matched-rounding rerun (XGEN-PIN: 16,550 =
16,550 agreement unchanged).

## How it was attacked
- What worked: audit the oracle config as written to disk (a cliff at a round number usually means a config value);
  split misses into truncated vs completed-wrong; measure ambiguous protocol choices on the pod instead of trusting a
  recommendation; check exact-tie rates before interpreting flip rates.
- Dead ends: hunting for a multi-page kernel bug (GLM), and the high-confidence option-text recommendation (DSV4).

## Fix
Listed per row. Also: a written-artifact assert `cfg["index_topk"] >= T`; raised caps (`--max-new 2048`, 32K
truncation retry) with completed-item accuracy reported separately; synthetic generator folds only partitioned axes;
pinned thread counts for CPU references.

## Cost
Unknown per item. GLM speed figures had to be withdrawn as baselines [reported].

## Generalizable rule
When a score or parity is off, first check the harness: extraction, normalization, surface form, truncation, the
oracle's config as written, thread counts, and matched dtype/rounding across arms. Make aggregates derived, never
hand-kept, and never quote synthetic-weight timings as serving baselines.

## Evidence
- [private notes: deepseek-v4-port] LATEST-12/13
- `glm-tpu` @ `340d3f17`, `566479f0`, `45dbf17f`; `git -C glm-tpu show archive/research-20260922:docs/perf/frozen-20260920/RESULTS_AND_DECISIONS.md`
- [private notes: mxu-numerics] 2026-10-11 night Item 3 and 2026-10-12 XGEN-PIN entry; [private notes: mxu-numerics]
- [private notes: side project]
- `ergo-private/notes/playbook-src/deepseek.md` §27; `playbook-src/glm.md` §9, §32, §45; `playbook-src/mxu.md` §30; `playbook-src/ops-infra.md` §41; `ergo-private/notes/k3-deepseek.md` §3 items 14, 19
- Related: [011](011-comparator-analysis-bugs-flipped-claims.md), [019](019-source-read-claims-treated-as-facts.md), [../numerics-parity/](../numerics-parity/)
