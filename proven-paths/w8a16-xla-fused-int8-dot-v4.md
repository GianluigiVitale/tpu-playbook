---
id: PP-w8a16-xla-fused-int8-dot-v4
title: W8A16 dense weights on v4 via plain XLA (s8 operand fused into the dot), not via Pallas or dequant-then-dot
projects: [qwen3.8-27b, deepseek-v4.1]
tags: [layer:kernel, layer:compiler, hw:v4, stack:xla, stack:vllm]
last-verified: 2026-10-04 on v4-8 (Qwen3.8-27B, vllm-tpu 0.30.0)
---

# W8A16 via XLA's fused s8 dot

## When to use
Weight-streaming-bound decode of dense weights on v4 where halving weight bytes helps and a small quality risk is
acceptable (opt-in). Not a default: 1/9 quality prompts failed.

## Recipe
- Store weights as int8 with per-channel scales; write the matmul as a plain `dot` of bf16 activations with the s8
  weight. XLA fuses it as `convolution(bf16, s8) -> f32` with the scale in the output fusion.
- Quantize with round-to-nearest-even (the first quantizer truncated, incident B14).
- Verify with a fake-quant on CPU whether a quality failure is the quantization or the TPU (it was the quantization).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Microbench | 1.99-2.11x at M=8..64 (6.05 vs 12.03 ms); equal at M=2048 | reported | v4-8, 2026-10-04 | [private notes: Qwen3.8-27B] |
| Serving c1 | 52.9 -> 82.9 tok/s (TPOT 18.8 -> 11.9 ms) | reported | same | same |
| Serving c64 | 1,957 -> 2,520 tok/s | reported | same | same |
| Weights per chip / KV | 12.78 -> 7.12 GiB; KV +52 % | reported | same | same |
| Quality | 1/9 prompts failed (RTN flips) -> opt-in only | reported | same | [private notes: Qwen3.8-27B] 2026-10-04 |
| int8 MXU via XLA (int8 x int8 -> int32) | ~258 TOPS at m=1024, no 2x over bf16; Mosaic rejects `vector<128x128xi8>` | reported | v4, 2026-10-25 | [private notes: deepseek-v4-port] |

## Pitfalls
- Hand-written Pallas int8 widening reached only ~160 GB/s; tpu-inference `quantized_matmul_kernel` 30 GB/s; the
  materialized dequant path (`xla_deq`) was slower than bf16 (13.1-13.3 vs 12.03 ms)
  ([dead end](../dead-ends/pallas-int8-widening-and-dequant-then-dot.md)).
- Pad decode rows to 8 (sublane): int8 at M=1 only reached 555 GB/s.
- MSE-optimal clipping removed the flip but raised mean error; not wired.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 6, "Dead ends"; incidents B14, B15
- `ergo-private/notes/h2-moe-qwen.md` §2; `ergo-private/notes/u2-other-repos.md` §2.2
