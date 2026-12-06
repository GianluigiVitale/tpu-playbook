---
id: INC-proc-2026-08-29-evidence-bureaucracy-stall
title: Per-probe evidence paperwork outgrew the model code, and the full model never ran in 7 days
date: 2026-08-29 / 2026-09-04 (owner paused the project; dropped in the successor)
project: qwen-flash-v6e (same class flagged in glm-5.x Gate D)
tags: [symptom:slow, layer:agent-workflow, layer:evaluation, hw:v6e, stack:vllm, stack:tpu-inference, stack:jax]
status: wont-fix
---

# Per-probe evidence paperwork outgrew the model code, and the full model never ran in 7 days

## Context
qwen-flash-v6e: Qwen3.8-Flash-Next-FP8 (185 GB MoE with QSA sparse attention, PLE, Gated Residual) on spot v6e-8
`YOUR_V6E_INSTANCE`, through vLLM + tpu-inference (TorchAX path). tpu-inference `de4362d` + 9 local patches, vLLM LKG
`d626108`, JAX `0.11.0.dev20260618`, libtpu 0.0.45, Transformers 5.16.1. 2026-08-28 to 2026-09-04.

## Symptom
- 337 commits (122 on 08-29 and 111 on 08-30), 470 scripts, 367 CPU tests, about 100 JSON "declarations".
  `HANDOFF.md` reached 629 KB; its last entries are about "127-leaf watchpoint" type-sensitive JSON validators.
- The last 3 days (09-01 to 09-04) produced only test and evidence plumbing (`docs: record...`, `test: bind boundary
  workers...`).
- No full checkpoint load, no real prompt, no throughput number. The best result was a 4-layer, 512-hidden fixture at
  max |dlogprob| 0.005 against the official BF16 CPU run.
- What it looked like: rigour.

## Root cause
The contract in GOAL/AGENTS/PLAN required, for every TPU run, a predeclared JSON protocol, a lock file, an adversarial
review, an immutable hash-bound "terminal" and a curator, plus external reviewers before and after each run. It also
required exact parity before any full-model smoke run (see [003](003-bitexact-parity-below-floor.md)). Iteration
speed collapsed and probe infrastructure outnumbered model code. Confirmed by the owner's postmortem in the successor
project, whose reuse table marks "Zero-tolerance bf16 parity, the evidence bureaucracy ... DROP".
The same class is flagged for GLM's Gate D admission/capsule/sealer machinery (`h1-glm-family.md` §D).

## How it was attacked
- What worked: the owner paused the project ([private commit]). The successor (Qwen3.8-27B, TPU v4) dropped the paperwork:
  first light about 1 h after bootstrap, HF fp32 oracle 9/9 about 2 h later, a validated 7-replica fleet in about
  2 days (12,921 tok/s at c448) [reported]. Its evidence was JSON receipts plus logs, status labels
  METAL/SRC/CPU/CLAIM/EST, and acceptance tests with numeric pass rules written up front.
- Dead ends: five Gated Residual "boundary variants" (all bit-identical, family closed in [private commit]), HLO acquisition
  v1 to v4, semantic HLO parsers v1 to v3, a layer-0 bracket.

## Fix
None in qwen-flash-v6e. A procedure change in later projects: evidence stays light, and a model-level result comes first.

## Cost
About 7 days of a v6e-8 plus agent time, of which about 4 days went to sub-ULP drift and 3 days to test plumbing
[reported].

## Generalizable rule
Get the full model to serve one real prompt against an fp32 reference first, and keep evidence to receipts (JSON, log,
commit). When validator or probe infrastructure outnumbers model code, or a day passes with no model-level result,
cut the process.

## Evidence
- [private notes: qwen-flash-v6e] (pause), [private commit] (variant family closed); [private notes: qwen-flash-v6e]
- [private notes: Qwen3.8-27B] §5 and `docs/ANALYSIS.md` §2 (clone location: `ergo-private/notes/playbook-src/qwen.md` header)
- `ergo-private/notes/playbook-src/qwen.md` A1; `ergo-private/notes/k4-qwen.md` §1a, §2a; `ergo-private/notes/u2-other-repos.md` §1.5; `ergo-private/notes/METHODOLOGY.md` §1.1
- Related: [003](003-bitexact-parity-below-floor.md), [../../case-studies/qwen-flash-v6e.md](../../case-studies/qwen-flash-v6e.md), [../../case-studies/qwen3.8-27b.md](../../case-studies/qwen3.8-27b.md)
