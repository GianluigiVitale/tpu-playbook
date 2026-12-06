# Case study: Qwen3.8-Flash-Next-FP8 on a v6e-8, paused

Status: **paused by the owner on 2026-09-04** after 7 days. The full checkpoint was never loaded,
no real prompt was served, no performance number exists. Kept as the reference **anti-pattern**, plus a set of
localization techniques and upstream-PR facts worth reusing. Written 2026-12-02.

Source keys:
- `PS` = `ergo-private/notes/playbook-src/qwen.md` (section A = this project, A1-A19; section C = upstream; proven
  path 11-12; dead ends; tooling)
- `K4` = `ergo-private/notes/k4-qwen.md` §2 (what happened, techniques worth keeping, rejected advice), §4c
- Repos: a private project repository (337 commits, 2026-08-28..09-04), with pinned upstream references and PR worktrees
  ([private notes: qwen-flash-v6e]). Postmortem:
  [private notes: Qwen3.8-27B] §5.

## Goal

Correct text-only inference of `Qwen/Qwen3.8-Flash-Next-FP8` (Qwen4Exp: ~185 GB MoE with Gated DeltaNet, Qwen Sparse
Attention (QSA), per-layer n-gram embeddings (PLE), Gated Residual, top-10 MoE) on one v6e-8 host through vLLM +
`tpu-inference`, then performance and upstream PRs. [[private notes: qwen-flash-v6e]]

## Hardware and stack

- Spot v6e-8 in Europe; the VM disappeared once and a replacement appeared two days later (`PS` A19).
  See [../hardware/v6e.md](../hardware/v6e.md).
- tpu-inference `de4362d` + 9 local patches, vLLM LKG `d626108`, JAX `0.11.0.dev20260618`, libtpu 0.0.45,
  Transformers 5.16.1; TorchAX path with a `vllm.general_plugins` out-of-tree registration. [`PS` A1]

## Architecture (as built)

- Out-of-tree vLLM plugin registering the model on the TorchAX path; components ported as JAX pieces checked against a
  pinned Transformers implementation on a tiny deterministic fixture (4 layers, hidden 512).
- Exact uint64 PLE hash emulated on int32 words (x64 is off on TPU) (`qwen_flash/models/layers.py`).
- A large evidence machinery around it: ~100 JSON "declarations" (`configs/*.json`), 470 scripts, 367 CPU tests,
  curators, immutable "terminals", adversarial reviewers before and after every TPU run. [`PS` A1, tooling table]

## Timeline and turning points

| Date | Event | Evidence |
|---|---|---|
| 2026-08-28 | Start (26 commits); plan, GOAL contract requiring hierarchical exact parity before any full-model smoke | [private notes: qwen-flash-v6e] |
| 2026-08-29 | Phase 1 passed on day 1. 122 commits. PLE hash truncated to 32 bits under TorchAX found and fixed ([private commit]); fused EP MoE kernel at EP=1 0.0155 off a dense reference → reference fallback ([private commits]); top-k tie semantics JAX TPU vs PyTorch CPU differ | `PS` A2-A4 |
| 2026-08-30..31 | 111 + 57 commits chasing log-prob differences of 0.005-0.06 on the 4-layer fixture: Gated Residual boundary variants all bit-identical (family closed already on 08-29, [private commit]); HLO acquisition v1..v4; chunked-prefill invariance by exact bit hash fails (expected bf16 behavior) | `PS` A1, A5-A7, A15; [private commit] |
| 2026-09-01 | v6e spot host gone; work redirected to upstream PRs: an upstream PR opened from a fork-network repo; blocked by the maintainer `ready` label | [private commits]; `PS` A19, C1, C2 |
| 2026-09-03 | Replacement host; recovery from git + bucket + HANDOFF with no repeated setup | `PS` A19 |
| 2026-09-04 | Owner pause | [private commit] |
| 2026-10-03 | Successor project Qwen3.8-27B explicitly drops "zero-tolerance bf16 parity, the evidence bureaucracy" and ships in ~2 days | [qwen3.8-27b.md](qwen3.8-27b.md); `docs/ANALYSIS.md` §2 there |

## Final numbers

| Metric | Value | Label | Evidence |
|---|---|---|---|
| Best runner-fixture parity | max abs dlogprob 0.005 vs official BF16 CPU (4-layer fixture) | reported | `K4` §2a |
| Tiny-config logits parity | 2.2e-8 vs pinned Transformers (4 layers) | reported | `PS` proven 11 |
| EP=1 MoE reference fallback | depth-4 log-prob error 0.0662 → 0.0050 | reported | `PS` A3 |
| PLE hash fix | depth-2 error 0.1666 → 0.0031 | reported | `PS` A2 |
| HF → GCS staging | 185.5 GB in ~11 min, resumable, LFS SHA-256 verified | reported | `PS` proven 11 |
| Volume | 337 commits, ~470 scripts (469 tracked under `scripts/`), ~370 CPU tests in 7 days; 0 full-model runs; 0 throughput numbers | reported | `PS` header |
| Upstream storage-release PR | still OPEN, unlabeled, no review as of 2026-12-02 | reported | `PS` C1 |

## Why it failed

- The contract demanded exact parity (exact QSA selected IDs, a frozen 0.015625 then 0.01 budget) **before** any full-model
  smoke run. BF16 rounding, XLA fusion and tie-break differences are not bugs, but the gates treated them as failures.
- Every TPU run needed a predeclared JSON protocol, a lock file, an adversarial review, an immutable terminal and a curator;
  the last 3 days produced only test and evidence plumbing.
- Probe infrastructure outnumbered model code. [`PS` A1; `K4` §2a]

## What is worth keeping

- Same-input swap test: feed identical captured inputs to reference and candidate per block to localize drift to one
  kernel in one run (`PS` A3; `K4` §2b.1).
- Controlled A/B fixtures that differ in exactly one mode flag (`PS` A2).
- Closed-family stopping rule: if 2+ variants of one hypothesis give bit-identical outputs, close the family ([private commit]).
- Discrete decisions (router top-k, sparse block ids) compared before continuous tolerances; permuted/poisoned fixtures so an
  identity implementation cannot pass (`K4` §2b.3, §2b.5).
- Resumable HF → GCS staging with LFS SHA-256 verification that never touches the boot disk
  ([private notes: qwen-flash-v6e]); header-only checkpoint census (`scripts/checkpoint_census.py`).
- Recovery discipline when a spot host vanishes: state in git + bucket, next command in HANDOFF, idempotent setup.

## Top lessons

1. Get the full model through a prefill and serve one real prompt early, even with slow reference kernels.
2. Gate on an fp32 reference with a near-tie allowance; localize numerics only when a non-tie top-1 flip or a quality gate
   demands it. Time-box sub-ulp localization (≤1 day).
3. Never let probe/evidence infrastructure outnumber model code.
4. `JAX_DEFAULT_MATMUL_PRECISION=highest` changes sparse selections; it cannot be a fix (`PS` A5).
5. Debug callbacks change XLA fusion: instrumented runs are not the run you are debugging (`PS` A6).
6. HLO dumps with the JAX compile cache on contain no backbone; tpu-inference also rewrites `XLA_FLAGS` (`PS` A7).
7. Under TorchAX/JAX with x64 off, treat any int64 arithmetic in a torch model as broken until tested (`PS` A2).
8. Upstream tpu-inference PRs from outside contributors wait on a maintainer `ready` label; keep fixes as local overlays.

## Links

Incidents (by title; grep the title in `incidents/` or use [../INDEX.md](../INDEX.md); `PS` A/C n = working-notes number): process anti-pattern (A1); TorchAX 64-bit hash truncation (A2); fused
EP MoE at EP=1 off (A3); top-k tie semantics (A4); matmul precision highest changes selections (A5); debug callbacks change
fusion (A6); HLO dump without backbone (A7); 8 TPUs visible but vLLM ran on 1 device (A8); JAX 0.11.1 vs pinned Flax NNX
(A9); tpu-inference `resize_(0)` crash, an upstream issue (A10); CUDA selector probed before TPU OOT layer (A11); transposed
report tensors (A12); HBM admission cap tripped by 0.03 GiB (A13); runner pads to buckets (A14); chunked-prefill bit-hash
invariance (A15); structural blockers found by review (A16); line endings (A17); secret pasted into chat (A18); spot v6e
vanished (A19); upstream `ready` label (C1); private repo is not a GitHub fork (C2); upstream model support lags (C3).

Dead ends (source `PS` "Dead ends"): zero-tolerance BF16 parity as a gate before a full-model smoke run; Gated Residual
boundary-variant family; margin-aware relaxation of exact QSA ids (rejected, project stayed stuck); matmul precision
highest as a fix; HLO acquisition with the compile cache on; bit-hash chunked-prefill invariance; upstream PR as the
delivery path.

Do not copy: the evidence/gate machinery ([private notes: qwen-flash-v6e], 470 `scripts/*`, `qwen_flash/{runtime_evidence,
completion_evidence,chunked_boundary_*}.py`) - anti-pattern at this scale (`PS` tooling table).

Related: [qwen3.8-27b.md](qwen3.8-27b.md), [glm-5.x.md](glm-5.x.md) (similar bitwise-parity trap, `REV` §21),
[../hardware/v6e.md](../hardware/v6e.md).
