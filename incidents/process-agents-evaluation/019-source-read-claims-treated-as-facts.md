---
id: INC-proc-2026-05-28-unverified-source-read-claims
title: Claims taken from reading specs, docs or source (not from runs) were wrong and drove plans
date: 2026-05-28 (first seen, side project) / open as a class
project: deepseek-v4, qwen3.8-27b, mxu-numerics, other (side project, study-a)
tags: [symptom:wrong-output, symptom:slow, layer:agent-workflow, layer:evaluation, hw:v4, hw:v5e, hw:v6e, stack:vllm, stack:tpu-inference]
status: mitigated
---

# Claims taken from reading specs, docs or source (not from runs) were wrong and drove plans

## Context
Planning and research phases, mostly done by agents reading vendor pages, upstream source, READMEs or AGENTS.md
files. The claims were then used as facts for sweeps, designs and protocol choices.

## Symptom
| Where, when | Claim | Reality |
|---|---|---|
| a design doc, 2026-05 | v6e "920 TOPS INT8 / 460 BF16"; MAC = 1 op | That was the v5p spec (v6e ~918 BF16 / ~1,836 INT8); BF16 numbers relabelled INT8; MAC = 2 ops; v5e has 16 GB HBM; a cost table summed to 113 %. |
| study-a matrix, 2026-05-30 | `MODEL_IMPL_TYPE=jetpack` is a vLLM-TPU backend | Not a backend: it raises `Unsupported MODEL_IMPL_TYPE: jetpack`; valid values are `flax_nnx`, `vllm`, `auto` (origin: likely a JetStream / NVIDIA JetPack confusion, unverified). 45 cells paused + 30 skipped (75 ledger rows). |
| DSV4 kickoff, 2026-06-13 | Nobody has ported DSV4; build in JAX from scratch on a v4-8 | It already existed in tpu-inference via vLLM/torchax (as a partly stubbed path); found by a line-cited audit. |
| DSV4, 2026-06-20 | A research verifier: score mmlu_pro by option-text perplexity, "HIGH confidence" | Measured: letter scoring reproduces the card, 75.0 vs 43. |
| mxu-numerics plan, 2026-10-08 | vLLM-TPU attention block sizes are tuned per generation | RPA v3 defaults use the same formulas on v5e/v6e; the real confound is quantized-matmul tuned tables (319 entries v6, 169 v7, none v5). |
| Qwen 27B v4, 2026-10-03 | 8 contradictions between research notes, e.g. "RPA v3 runs on v4", "tpu-inference >= 0.29 fixes MTP", "GDN tile 4 needs 12.4 MiB, use tile 2" | All 8 resolved by measurement or source: four research claims marked wrong, the GDN tile estimate overruled (tiles 2 and 4 both halt; tile 1 used), RPA v4 tiles replaced by measured values, a predicted storage crash not observed. |
| deepseek-v4-port (v5e / v6e ports) | Untracked `AGENTS.md` names branches `v5e-port` / `v6e-port` | No such branches on GitHub, so no v5e/v6e results exist. |

## Root cause
Facts from reading were not labelled as unverified and were used before a run confirmed them. Confirmed by the audits,
measurements and refusals listed above.

## How it was attacked
- What worked: claim labels (METAL / SRC / CPU / CLAIM / EST) with a contradictions table (Qwen ANALYSIS §1.6); a
  Phase 0 microbenchmark gate for every load-bearing, unsourced hardware number (side project); measuring ambiguous
  protocol choices on the pod (DSV4); checking axis values against framework source.
- Dead ends: the sweeps and plans built on the claims (75 study-a ledger rows).

## Fix
Per project: specs corrected ([private notes: side project]), axis dropped ([private notes: study-a]),
DSV4 course change ([private notes: deepseek-v4-port]), ERRATA E8 (mxu-numerics), contradictions table (Qwen).

## Cost
DSV4: weeks of duplicate work avoided by the audit [estimate, from source]. study-a: 75 ledger rows [reported].
Others: unknown.

## Generalizable rule
Label every fact by source (measured / source-read / third-party claim / estimate) and do not build sweeps, designs or
protocols on unmeasured claims; keep a contradictions table, and microbenchmark any load-bearing hardware number first.

## Evidence
- [private notes: side project]
- [private notes: study-a] §4, §5; [private notes: study-a]
- [private notes: deepseek-v4-port]
- [private notes: mxu-numerics] E8; [private notes: mxu-numerics] §2.3
- [private notes: Qwen3.8-27B] §1.6 (as cited in `ergo-private/notes/k4-qwen.md` §1a)
- `ergo-private/notes/u2-other-repos.md` §0 ([private notes: deepseek-v4-port] row)
- `ergo-private/notes/playbook-src/ops-infra.md` §21, §39; `playbook-src/deepseek.md` §3, §27; `playbook-src/mxu.md` §21
- Related: [016](016-harness-protocol-bugs-looked-like-model-errors.md), [025](025-stale-docs-misled-agents.md), [../../hardware/](../../hardware/)
