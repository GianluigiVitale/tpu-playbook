---
id: INC-num-2026-08-29-topk-tie-order-differs-jax-tpu-vs-torch-cpu
title: Sparse-attention block selections "differed" from the PyTorch reference; the scores were exact ties and top_k tie order is implementation-defined
date: 2026-08-29 / 2026-08-29 (opt-in PyTorch-set-compat selector; native stayed default)
project: qwen-flash-v6e
tags: [symptom:parity-mismatch, layer:model-math, layer:evaluation, hw:v6e, hw:cpu, stack:jax, stack:tpu-inference]
status: mitigated
---

# top-k tie semantics differ between JAX TPU and PyTorch CPU

## Context
qwen-flash-v6e (Qwen3.8-Flash-Next-FP8, QSA exact top-512 microblock selection) on v6e-8, TorchAX path of tpu-inference
`de4362d` + local patches, JAX 0.11.0.dev20260618, libtpu 0.0.45, PyTorch 2.10 CPU reference; "constant14" fixture.

## Symptom
Selected block orders `[2,3]`, `[3,2]`, `[4,3]` in PyTorch vs `[2,0]`, `[3,0]`, `[4,0]` in JAX. 12 cutoff margins were
exactly zero. Looked like an indexer/selection bug.

## Root cause
On exactly tied scores (all-zero), PyTorch CPU `topk` (libstdc++ introselect partial sort) and JAX TPU `top_k` (lowest
index first) choose different indices. Both selections are mathematically correct. Confirmed with a pre-top-k score
probe (tied entries exactly zero on TPU) and by replaying the same vectors on both frameworks
(`scripts/verify_qsa_topk_tie_semantics.py`).

## How it was attacked
- What worked: dump the pre-top-k scores, compute the cutoff margin (k-th minus (k+1)-th), replay on both frameworks.
- What was built: a 422-line `qwen_flash/topk_compat.py` (`pytorch_2_10_set_compat`, opt-in, `native` default) mirroring
  PyTorch 2.10's libstdc++ partial-sort/introselect tie choice; it matched 73,864 CPU + 8,520 TPU cases and restored
  every official block set on constant14 ([private commit], HANDOFF) [reported]. In hindsight (k4 dossier) replicating the
  oracle's tie choice was the wrong goal [estimate].

## Fix
In the project: the opt-in compat selector above, run via `configs/runner-topk-set-compat-*.json`
(`topk_mode: pytorch_2_10_set_compat`): the four known cases passed ([private commit]), but the fresh pre-declared
confirmation failed exact sets (e.g. query 11 expected `[4,5]`, observed `[3,5]`) while greedy/numerical gates passed
([private commit]) [reported]. `native` stayed the default.
Recommended instead (k4 [estimate]): compare top-k as sets with tie-awareness and excuse set differences only where the
cutoff margin is 0 (or within a measured epsilon); do not replicate the oracle's tie order.

## Cost
~1 day including follow-ups [reported].

## Generalizable rule
Across frameworks compare top-k sets, never ordered indices, and record the cutoff margin for every selection (router
top-k, sparse blocks) so a mismatch can be classified as tie or real before anyone debugs it. Never let CPU-chosen
indices seed or relax runtime selection.

## Evidence
- [private notes: qwen-flash-v6e] constant14 section (~L338-395)
- `ergo-private/notes/playbook-src/qwen.md` A4; `ergo-private/notes/k4-qwen.md` §2b items 3-4; `ergo-private/notes/k1-glm-main.md` §A4 (lowest-index canonical ties); `ergo-private/notes/u6-critic.md` §B10 item 1
- Related: [002](002-near-tie-flips-misjudged.md), [003](003-matmul-precision-default-is-bf16-highest-not-portable.md)
