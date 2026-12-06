---
id: PP-first-light-on-existing-serving-stack
title: Get first light on the existing serving stack (vLLM + tpu-inference), then rewrite only what measurements condemn
projects: [glm-5.x, deepseek-v4, qwen3.8-27b]
tags: [layer:serving, layer:model-math, hw:v4-64, stack:vllm, stack:tpu-inference]
last-verified: 2026-10-04 on v4-64 (vllm-tpu 0.30.0); 2026-07-07 on v4-64 (vLLM LKG a30addc7 + tpu-inference fork)
---

# Get first light on the existing serving stack, then rewrite only what measurements condemn

## When to use
Any new model port. The first milestone is "the full model, real weights, through the production loader, answers one
real prompt", measured in hours or days, not "a perfect fixture". Does NOT mean the stock stack is the final engine:
GLM later moved to a native JAX engine (3.4 -> 14.3 tok/s), but only after the vLLM path had produced a correct model,
an oracle and a measured bottleneck.

## Recipe
1. Audit what exists first (upstream model support, fork branches, sibling repos). DeepSeek-V4's audit found the upstream
   vLLM path already existed; building a JAX model from scratch on a v4-8 was abandoned ([dead end](../dead-ends/from-scratch-engine-before-bring-up.md)).
2. Bring the model up on vLLM + tpu-inference (fork or overlay), with parity gates on a sub-cube then real dims
   ([parity ladder](parity-ladder-op-to-real-weights.md)).
3. Build the oracle immediately after first light ([HF fp32 oracle](hf-fp32-oracle-score-every-token.md)).
4. Profile the step ([step breakdown](step-breakdown-before-tuning.md)). Only if the floor is structural (GLM: 75 tiny TP-32
   combines = 106.5 ms/token) consider a rewrite, and reject candidate plans from measured per-layer bounds.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| GLM-5.2-FP8 (753B) generates correctly on 32 chips | day 2; engine up in 615 s; GSM8K smoke 3/4 | reported | v4-64, vLLM a30addc7 + tpu-inference fork, 2026-07-07 | [private notes: glm-5.x] |
| GLM GSM8K n=32 at 2048 cap | 96.9 % | reported | same, 2026-07-08 | [private notes: glm-5.x] |
| Qwen3.8-27B first light | ~1 h; oracle 9/9 at ~2 h; validated server ~12 h | reported | v4-8 host of v4-64, vllm-tpu 0.30.0, 2026-10-03 | `ergo-private/notes/k4-qwen.md` §1a; [private notes: Qwen3.8-27B] |
| qwen-flash-v6e (counter-example: parity-first) | 7 days, 337 commits, full model never loaded | reported | v6e-8, 2026-08-28..09-04 | [private notes: qwen-flash-v6e]; [dead end](../dead-ends/zero-tolerance-bitwise-parity.md) |

## Pitfalls
- The stock stack carries silent defaults (fp8 KV cache, prefix caching on, Ray env allow-lists). Log effective config.
- On v4, stock Pallas kernels often lack v4 tiles ([dead end](../dead-ends/stock-tpu-inference-attention-on-v4.md)).
- A rewrite is a multi-week cost; the GLM greenfield phase also accumulated heavy process overhead
  ([dead end](../dead-ends/per-probe-evidence-bureaucracy.md)).

## Evidence
- `ergo-private/notes/METHODOLOGY.md` §1.1 "Cross-project patterns"
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" rows 1-2; incident 24
- `ergo-private/notes/playbook-src/deepseek.md` "Dead ends" (docs/05)
- Case studies: [glm-5.x](../case-studies/glm-5.x.md), [qwen3.8-27b](../case-studies/qwen3.8-27b.md), [qwen-flash-v6e](../case-studies/qwen-flash-v6e.md)
