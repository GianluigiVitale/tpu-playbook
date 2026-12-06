---
id: INC-proc-2026-06-02-analysis-code-bugs-flipped-claims
title: Bugs in ad-hoc comparators and analysis scripts produced, inflated or flipped headline claims
date: 2026-06-02 (first seen, mxu-numerics) / open as a class
project: glm-5.x, mxu-numerics, deepseek-v4.1, other (side project)
tags: [symptom:wrong-output, symptom:silent-failure, layer:evaluation, hw:v4-64, hw:v5e, hw:v6e, hw:cpu, stack:jax]
status: fixed
---

# Bugs in ad-hoc comparators and analysis scripts produced, inflated or flipped headline claims

## Context
Verification and analysis code written quickly (often by agents) to compare runs or compute headline numbers. Nobody
had tested it the way engine code is tested.

## Symptom
| Where, when | Claim | Bug |
|---|---|---|
| GLM DCP rung 2, 2026-07-10 | "selections BITWISE identical on metal" (840/840) | `next(k for k in keys if "ind" in k)` matched `step_index`, not `topk_indices`. The proper differ tool was right: 798/840 pairs differed; the real defect was a score-blind indexer layer. |
| mxu-numerics, June 2026 | "3.75x" | 657 both-direction flips divided by 175 coherent direction-specific flips; same population gives 334/175 = 1.91x (ERRATA E4). |
| mxu-numerics, June 2026 | Unsafe-to-safe flip classification | Classified on the new text `Tb` instead of the old `Ta` (E6). |
| mxu-numerics simulator, 2026-06-02 | "100 % bit-exact for K <= 4" | Scored "the first n rows", which held only the easy unit regime; real figure about 98.7 % (`b232d16`). |
| mxu-numerics, June 2026 | First subnormal probe | Used 2^133, which overflows bf16 to NaN. |
| mxu-numerics, 2026-10-11 | Per-regime table | `unit` and `spread12` labels swapped: `list(manifest['regimes'])` came from a `sort_keys` JSON, so alphabetical order (`4db8b15`). |
| DSV4.1 lane reports, Oct 2026 | Load-bearing numbers | One tensor counted twice (`moe` and `moe_experts` were the same dump); a bench "NaN" claim with 0 NaN rows in its JSON. |
| side project judge | 0/260 correct | The judge read `v.get('correct')`, which is always None ([private commit]). |

## Root cause
Comparator and analysis code had no A-vs-A or A-vs-B control and no test, and it was allowed to override a tested
tool. Confirmed each time by re-running with the tested tool or with independent code.

## How it was attacked
- What worked: the existing differ tool (GLM); an adversarial verifier on each headline number; an independent audit
  (mxu-numerics, October 2026); adversarial lane reviews that tag claims CONTRADICTED (DSV4.1).
- Dead ends: none recorded.

## Fix
GLM claim retracted (`5dffd285`). mxu-numerics: stratified subsampling across regimes (`gt_score.score()`), blocks named by
their stored `regime_index`, ERRATA entries, everything re-run on the October stack; probe 2^-127 x 2^127.

## Cost
A retracted "bitwise identical" claim (GLM); retracted ratios in a paper draft (mxu-numerics) [reported]. Hours: unknown.

## Generalizable rule
A verification script is an instrument: give every comparator an A-vs-A (must be equal) and an A-vs-B (must differ)
control before its verdict counts, keep numerator and denominator in the same population, stratify subsamples, never
infer an index from dict or JSON key order, and have independent code re-derive each headline number.

## Evidence
- `glm-tpu` @ `f8ad2367` (claim), `5dffd285` (retraction), `67045d28`
- [private notes: mxu-numerics] E4, E5, E6; [private notes: mxu-numerics] 2026-06-02 (PM-2)
- [private notes: deepseek-v4-port] (and p0..p4 REVIEW.md); `ergo-private/notes/k3-deepseek.md` §1.2
- [private notes: side project]
- `ergo-private/notes/playbook-src/glm.md` §10; `playbook-src/mxu.md` §18, §19; `playbook-src/ops-infra.md` §41; `ergo-private/notes/k5-mxu.md` §3 items 6, 7
- Related: [012](012-skip-if-exists-fake-replication.md), [013](013-scored-against-wrong-generation-model.md), [018](018-self-review-inflation.md)
