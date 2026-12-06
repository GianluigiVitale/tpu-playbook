# case-studies/

One page per project: goal, hardware/stack, architecture of the solution, timeline with turning points, final numbers
(labeled), what made it work or fail, top lessons, and links into incidents/, proven-paths/, dead-ends/, toolbox/.
Pages were written 2026-12-02 (amazon-ergo updated to 2026-12-05) from the author's working notes and confirmed
against the project repos where noted. Their Links sections name incidents by title, sometimes with the number they
had in the working notes (`PS` #n, private); the amazon-ergo and glm-5.x pages link the incident files directly. For
the others, grep the title in `incidents/` or use [../INDEX.md](../INDEX.md).

## Comparison

| Page | Model | Hardware | Stack / approach | Dates | Outcome | Headline numbers (label) |
|---|---|---|---|---|---|---|
| [glm-5.x.md](glm-5.x.md) | GLM-5.2 / 5.3 FP8, 753B / ~40B active, MLA + DSA, 256 exp top-8 | v4-64 pod, 32 chips / 8 hosts | vLLM + tpu-inference fork (Jul), then native JAX/Pallas engine, mesh expert=8 x feature=4 | 2026-07-06 → release 2026-09-29; study Oct | **Released** v1.0.x | 13.57 tok/s single chat; 740/770 GSM8K; cold start 1,220 s; 28.23 GB/chip peak (reported) |
| [deepseek-v4.md](deepseek-v4.md) | DeepSeek-V4-Flash, 284B / 13B active, FP4 experts | v4-64 pod, 32 chips | vLLM + tpu-inference fork (torchax), Ray, experts dequantized to bf16 on TPU | 2026-06-13 → 06-20 (+docs to 07-06) | **Goal met** (faithful Base table + long context) | MMLU 91.0-91.5 (pub. 88.7), 8/10 rows within 1.96σ; passkey 100% to 32K; ~31.5 tok/s single-seq (reported) |
| [deepseek-v4.1.md](deepseek-v4.1.md) | DeepSeek-V4.1-Flash, 40 L + 3 MTP, 384 exp MXFP4 | 24 v4 chips as 6 one-host slices over DCN | tpu-inference v0.32 fork, MXFP4 kept packed (`gmm_fp4`), Ray-free SPMD executor | 2026-10-25 → 10-26 | **Correct, slow** (32-chip ICI plan never run) | bf16 greedy = official fp8 146/148; needle 12/12 to 126K; 6.5 tok/s b1, 112 tok/s b64 (reported) |
| [qwen3.8-27b.md](qwen3.8-27b.md) | Qwen3.8-27B dense hybrid (GDN + attn), MTP | v4-8 hosts of the pod, one TP=4 replica per host | stock vllm-tpu 0.30.0 + anchored overlay (22 patches over 16 tpu-inference files + 1 vLLM patch + 1 module), router | 2026-10-03 → 10-04 (+ to 10-11) | **Shipped**, fastest success | 53 tok/s single, 108 with MTP (lossless); 12,921 tok/s with 7 replicas; 262K context (reported) |
| [qwen-flash-v6e.md](qwen-flash-v6e.md) | Qwen3.8-Flash-Next-FP8, ~185 GB MoE (GDN, QSA, PLE) | spot v6e-8 (EU) | vLLM + tpu-inference TorchAX plugin | 2026-08-28 → 09-04 | **Paused**; full model never ran | 0 full-model runs; 337 commits, 470 scripts, 367 tests (reported) |
| [mxu-numerics.md](mxu-numerics.md) | Llama-3.1-8B and others (research, not a port) | v4 (single hosts), v5e, v6e (spot) | JAX probes, bit-exact emulator, pinned Pallas forward, vLLM-TPU monkeypatch | 2026-06-02 → 10-28 | **Research done** (paper + reproduction artifact) | emulator 34.6M/34.6M outputs exact; cross-generation bitwise logits 177,916/177,916; determinism costs 1.45-1.73x (measured in source) |
| [amazon-ergo.md](amazon-ergo.md) | Amazon Ergo MXFP4, 1.1T / 55B active, 256 exp top-8 | v4-64 pod, 32 chips / 8 hosts | native JAX/Pallas engine modeled on glm-tpu, layout R-K, MXFP4 in-kernel decode | 2026-12-02 → 12-05 | **Released** (full model serving on the pod, certified vs fp32 CPU oracle; engine public as `ergo-tpu-v4-64`) | b1 ~54 tok/s, b16 ~345 tok/s plain decode (46.34 ms); DSpark K5 2k 101.8 tok/s (1.99x) (measured 2026-12-04) |

## Patterns across projects

What produced a working, fast system:
- First light early on an existing stack, oracle right after (Qwen3.8-27B: first light ~1 h, validated server ~12 h;
  GLM: correct generation on day 2).
- Real weights through the **production loader** early, one real layer per layer role (DeepSeek-V4 caught 3 bugs op parity missed).
- Parallel lanes on separate hosts and branches, merged once, with an adversarial review (Qwen3.8-27B, DeepSeek-V4.1).
- Numeric gates, acceptance tests and route-switch triggers written before data (GLM `REV` §13, Qwen `ANALYSIS.md` §4.1,
  DeepSeek-V4.1 `GATE.md`, mxu PREDICTION docs).
- Topology-first mesh and a count of collectives per token before kernel work (GLM rewrite; DeepSeek-V4.1 DCN floor; Ergo M1).
- Fail-closed integrity: full-state hashes, completeness checks, gates that assert comparison counts.

What cost days to weeks:
- Changing the correctness authority mid-project and bitwise chases below the measured floor (GLM ~3 weeks; qwen-flash-v6e the
  whole project).
- Tests whose geometry cannot fail (DeepSeek-V4 chunk vs window; V4.1 top-k at T ≤ 512; GLM all-ones norm fixtures).
- Trusting CPU equality for TPU, and kernel microbench wins that vanish end-to-end (DSV4 Pallas decode 1.000x; GLM fused FP8).
- Declaring a fix after one clean run (GLM binary-skew retraction; DSV4 "KEYSTONE COMPLETE" retraction).
- Trusting internal agent reviews ("4/Accept") over an independent audit (mxu: 2/5).
- Ops: disk full, host RAM runaway, maintenance reboots, spot capacity (see [../ops/](../ops/)).

Choosing a route for a new model:
- Dense model that fits one v4-8 host → replicas per host on stock vllm-tpu + overlay (Qwen3.8-27B).
- Large MoE that needs the whole pod and single-stream speed → native JAX/Pallas engine with a topology-first mesh
  (GLM, Ergo). Starting on the serving stack is still the fastest way to first light and to an oracle (GLM Phase 1, DSV4).
- Sub-byte expert weights → keep them packed in HBM and decode in-kernel; decide format by `memory_analysis()` first (DSV4.1).
- Spot v5e/v6e → expect preemption and capacity refusals; everything restartable from git + same-region bucket (qwen-flash-v6e, mxu).
