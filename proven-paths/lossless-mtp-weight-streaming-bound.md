---
id: PP-lossless-mtp-weight-streaming-bound
title: Lossless MTP speculative decoding when the step is weight-streaming bound (fp32 verify recurrence, per-position state slots, post-sampling commit)
projects: [qwen3.8-27b]
tags: [layer:serving, layer:sampler, layer:model-math, hw:v4-8, stack:vllm, stack:tpu-inference]
last-verified: 2026-10-04 on v4-8 (Qwen3.8-27B dense hybrid GDN + gated attention, vllm-tpu 0.30.0 + q38 overlay)
---

# Lossless MTP when the step is weight-streaming bound

## When to use
The decode step is dominated by streaming weights (a 4-row verify costs about one step). What decides is (verify round
cost / ordinary step) vs the accepted length: GLM MTP gave 0.95-1.02x with a ~120 ms verify vs ~70 ms ordinary step
([dead end](../dead-ends/mtp-on-collective-bound-step.md)), while Ergo's draft model gave 2.02x on a collective-bound
step (verify 1.55-1.8x, L 3.4; [draft-model page](draft-model-spec-decode-collective-bound-moe-v4.md)). For MoE, verify cost grows with the number of distinct experts
the extra rows touch; model that before building.

## Recipe
- Recurrent-state (GDN) model: run the verify window with an fp32 JAX recurrence, keep per-position state slots, and
  commit state only after sampling (rollback = do not commit).
- Spec-aware grammar and async scheduling.
- Per-step self-check: logprob column 0 must equal the sampled token, ids must be in vocab, else drop and log (zero-draft
  steps once sent `-1` placeholders to the detokenizer and killed the API process).
- Validate by scoring every generated token with the HF fp32 oracle ([oracle](hf-fp32-oracle-score-every-token.md)).
- Test spec == greedy with random draft weights (exercises rollback) and with oracle drafts (exercises accept).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Speedup | k=1 1.18x; k=2 1.64x; k=3 1.95x; k=3 + async 2.29x (47 -> 108 tok/s) | reported | v4-8, 2026-10-03/04 | [private notes: Qwen3.8-27B] |
| Acceptance (k=3) | 0.89 / 0.76 / 0.60; 3.25 tokens/step | reported | same | `ergo-private/notes/k4-qwen.md` §1c |
| Losslessness | every token scored by HF fp32 indistinguishable from non-spec: 0 > 0.3 nats; mean gap 0.00051 | reported | 2026-10-04 | [private notes: Qwen3.8-27B] |

## Pitfalls
- Stock MTP on vllm-tpu 0.28/0.30 gave "3x" speed of corrupted output; GDN SPEC mode halted v4
  ([dead end](../dead-ends/stock-vllm-tpu-030-mtp-and-prefix-cache-on-hybrid.md)).
- One `prompt_logprobs` request with spec decoding killed the engine (incident B7).

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 7; incidents B6-B8
- `ergo-private/notes/k4-qwen.md` §1c, §1d item 4, §4b
