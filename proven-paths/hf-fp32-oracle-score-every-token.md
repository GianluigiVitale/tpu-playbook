---
id: PP-hf-fp32-oracle-score-every-token
title: HF transformers fp32 on CPU as the oracle; teacher-forced checks plus scoring every generated token with a near-tie rule
projects: [qwen3.8-27b, deepseek-v4.1]
tags: [layer:model-math, layer:evaluation, hw:v4-64, hw:cpu, stack:vllm]
last-verified: 2026-10-04 on v4-8 (Qwen3.8-27B); 2026-10-26 on 24 v4 chips (DeepSeek-V4.1)
---

# HF fp32 oracle and scoring every generated token

## When to use
Correctness gate for any port whose reference is a PyTorch/HF implementation. Replaces "long greedy output equals the
reference" (which fails on correct engines, see [dead end](../dead-ends/long-greedy-equality-as-gate.md)) and
"bit-exact parity" (unreachable, see [dead end](../dead-ends/zero-tolerance-bitwise-parity.md)).

## Recipe
1. Teacher-forced: run prompts (up to several k tokens) through HF fp32 on CPU and the TPU engine; compare top-1 and
   |dlogprob| per position (`tests/correctness/{hf_reference,compare_vllm}.py`).
2. Long decode: let the engine generate, then score every generated token with HF fp32 (`long_decode.py`). Classify each
   token: ok / near_tie / fragile / BAD.
3. Tie rule in bf16 ulps at the logit magnitude (Qwen used 2 bf16 ulps = 0.25 nats); BAD = > 0.3 nats worse than HF's
   best at a non-tie.
4. For quantized-activation models, add an oracle twin with the same fake-quant (DeepSeek-V4.1 needed MXFP8 act quant to
   pass, incident 37 in `playbook-src/deepseek.md`).
5. Use two independent oracles when available (checkpoint's own `inference/model.py` + HF agreed to 2.7e-6 in fp32 for
   V4.1), see [pre-declared gate](pre-declared-gate-from-reference-noise.md).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Teacher-forced prompts passing | 9/9 (up to 4.1k tokens), TP=4 | reported | v4-8, vllm-tpu 0.30.0, 2026-10-03 | [private notes: Qwen3.8-27B] |
| Long decode scored | 30 seqs, ~17.9k tokens, 0 > 0.3 nats, worst 0.16 | reported | same, 2026-10-03/04 | [private notes: Qwen3.8-27B] |
| MTP tokens scored | indistinguishable from non-spec; mean gap 0.00051 | reported | same, 2026-10-04 | [private notes: Qwen3.8-27B] |
| V4.1 greedy vs official fp8 | 146/148 positions | reported | 24 v4 chips, tpu-inference v0.32.0, 2026-10-26 | [private notes: deepseek-v4-port] |

## Pitfalls
- Long-context CPU references are not reproducible across thread counts (ranks flipped at L16k): pin and record threads.
- Long oracles need a chunked scorer (RSS 113 GiB otherwise).
- "Decode == re-prefill" in bf16 will not be 100 %; gate it as "every mismatch is a near-tie".

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 3
- `ergo-private/notes/k3-deepseek.md` §3 item 14; `ergo-private/notes/k5-mxu.md` §2 item 8
- `ergo-private/notes/LESSONS.md` §8 item 13
