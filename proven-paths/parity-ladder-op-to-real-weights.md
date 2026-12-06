---
id: PP-parity-ladder-op-to-real-weights
title: Parity ladder from per-op fp32 on a random mini config to real-weight layers through the production loader, with floor-relative criteria
projects: [deepseek-v4, deepseek-v4.1, glm-5.x]
tags: [layer:model-math, layer:loader, hw:v4-64, hw:cpu, stack:jax, stack:tpu-inference]
last-verified: 2026-10-26 on 24 v4 chips (DeepSeek-V4.1); 2026-06-15 on 32 v4 chips (DeepSeek-V4)
---

# Parity ladder: per-op -> module -> mini model -> real layers through the production loader

## When to use
Bringing up a new architecture (new attention, routing, norms) where op-level bugs and loader bugs are both likely.
Each rung catches a class the previous one cannot: op parity cannot see a loader shard reorder (attention cos 0.11) or
a silently dropped `routed_scaling_factor` (x1.5) that only the production loader path exposes.

## Recipe (DeepSeek-V4 order, 2026-06-13..15)
1. Per-op parity vs HF on a random-weight mini config in fp32 (`jax_default_matmul_precision="highest"`, but pin
   precision inside Pallas calls: a global `highest` broke Mosaic with "Bad lhs type").
2. In-engine module parity, then the full mini model.
3. Real-dimension single layers through the production loader; one real layer per layer role (dense, MoE, each
   attention kind).
4. Native-checkpoint layers (0/2/3), then the 32-chip prefill gate (multiple-choice).
5. Criteria are floor-relative: compare the engine to the reference's own bf16-vs-fp32 floor, not to an absolute
   tolerance. For random next tokens compare runner-vs-runner diagonals.
6. V4.1 additions: per-op teacher-forced harness with mutants (negative controls must FAIL); an fp32 "split-lhs" mode
   for the MXFP4 GMM so MoE parity can be checked in fp32 (MoE rel 2e-3 -> 2e-6).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Per-op fp32 error | dense attention ~5e-7; mHC ~1e-6; HCA/CSA layers ~7e-7 | reported | CPU/TPU, jax 0.10.1, 2026-06-13..15 | [private notes: deepseek-v4-port] §3; [private notes: deepseek-v4-port] |
| Whole mini model | cos 0.999891 | reported | same | same |
| Native layers | cos >= 0.99995 vs bf16 floor 0.999946 | reported | v4, 2026-06-15 | same |
| 32-chip prefill gate | 6/6 MC | reported | v4-64, 2026-06-15 | same |
| V4.1 fp32 per-layer parity | <= 1.2e-6; KV decode == re-prefill 32/32 x 3 prompts (fp32) | reported | 24 v4 chips, jax 0.11.2, libtpu 0.0.48, 2026-10-26 | [private notes: deepseek-v4-port] |
| fp32 split-lhs MoE parity | rel 2e-3 -> 2e-6 | reported | same | [private notes: deepseek-v4-port] §1 |

## Pitfalls
- End-to-end bars on random weights are invalid: one fp32 value 1 ulp from a bf16 midpoint gave logits rel 0.054;
  injecting 1 bf16 ulp gave argmax agreement 0.73-0.85 in 4/12 trials. Gate per layer teacher-forced, or on real weights.
- Test geometry must be able to fail: a mini config whose last prefill chunk exceeded the window hid the chunked-prefill
  history bug (MMLU 88.7 published -> 25 measured until fixed); "indexer overlap 1.0" at T <= window was vacuous.
- Use the floor of the pinned stack; floors change across releases.

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` "Proven paths" (bring-up ladder, floor-relative criteria); incidents 4, 5, 16, 45
- `ergo-private/notes/k3-deepseek.md` §1.3-1.5, §3 items 11-12
- Related: [HF fp32 oracle](hf-fp32-oracle-score-every-token.md), [pre-declared gate](pre-declared-gate-from-reference-noise.md)
