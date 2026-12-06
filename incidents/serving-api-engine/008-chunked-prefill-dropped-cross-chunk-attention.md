---
id: INC-serve-2026-06-19-chunked-prefill-dropped-cross-chunk-attention
title: MMLU 5-shot fell to 60/25 (vs 88.7) depending on chunk size; chunked prefill attended only within the current chunk
date: 2026-06-19 / 2026-06-19
project: deepseek-v4
tags: [symptom:wrong-output, symptom:silent-failure, layer:serving, layer:model-math, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# Chunked prefill dropped cross-chunk attention

## Context
DeepSeek-V4-Flash (MLA + sliding window 128 + compressed attention) on the v4-64 pod via vLLM + Ray + tpu-inference fork,
head-TP layout, Base-model 5-shot MMLU scored by the final-token logprob (`prompt_logprobs`).

## Symptom
MMLU 5-shot 60 / 65 / 25 against 88.7 published, depending on `max_num_batched_tokens` (mbt); WinoGrande 78 -> 61 (later shown to be a max-seqs-4 batching/chunking artifact,
[private notes: deepseek-v4-port] LATEST-7). It was
blamed on head-TP numerics, long context and multi-request batching. Earlier "non-chunked" runs at mbt=256 were in fact
chunked.

## Root cause
The default prefill (`dsv4_dense_mqa_blocked` / `_compressed_prefill_jit`; docstring: exact only for context_len == 0)
attended only within the current chunk: no cross-chunk history read. With window 128 the first ~W positions after each chunk
boundary were corrupted. MMLU scores the last position, which breaks iff the last chunk is shorter than the window: at mbt=32
that is always, so MMLU sat at chance (25). Confirmed with a deterministic sub-cube repro using a runner-vs-runner oracle
across configs: mean |chunked - non-chunked| 2.67 (mesh-independent, 2.67 vs 2.68). The mini model had hidden it because its
last chunk (>= 32) exceeded its window (16), and the existing prefill parity only tested single-request non-chunked runs.

## How it was attacked
- What worked: re-deriving the handoff's framing against the source; a runner-vs-runner diff across configs
  (`parity/dsv4_prompt_logprobs_chunk_parity.py` + `dsv4_plp_diff.py`) instead of runner-vs-HF on a random next token
  (ill-conditioned).
- Dead ends: "head-TP numerics bug" (about 2 days); "mini model cannot reproduce" (overturned by the sub-cube repro).

## Fix
`DSV4_DECODE_CACHE=1` (no new code) routes chunked prefill through the history-reading decode path (writes chunk KV, attends
[0, seq_len)). chunked+DC vs non-chunked |delta| 2.67 -> 0.18 [reported]; pod MMLU 95.0 at n=20, 91.5 at n=200 (canonical
91.0), 0 OOM [reported]. The bench prints a WARNING when `max_batched_tokens < max_len` without DECODE_CACHE ([private commit]).

## Cost
About 2 days on a wrong hypothesis [reported].

## Generalizable rule
When accuracy depends on a config knob, bisect the config with a runner-vs-runner diff before suspecting numerics. Test
chunked == whole prompt with chunk < window AND last chunk < window, and check that "non-chunked" really is one chunk
(mbt >= longest prompt). Chunk invariance is judged on outputs with a tolerance, not on bit hashes of bf16 intermediates
(qwen-flash-v6e false alarm, [private notes: qwen-flash-v6e]).

## Evidence
- [private notes: deepseek-v4-port] LATEST-7
- `ergo-private/notes/playbook-src/deepseek.md` §16, §22; `ergo-private/notes/k3-deepseek.md` §1.7;
  `ergo-private/notes/LESSONS.md` §8 item 6
- Contrast (bit-hash invariance gate failed on expected bf16 behaviour): `ergo-private/notes/playbook-src/qwen.md` §A15
- Contrast (passing chunk-invariance test, 3k/20k/100k at chunk 512/2048/8192, logprob spread <= 5e-4):
  [private notes: Qwen3.8-27B], `ergo-private/notes/k4-qwen.md` §1b item 4
