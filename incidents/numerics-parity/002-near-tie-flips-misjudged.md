---
id: INC-num-2026-10-03-near-tie-flips-misjudged
title: Correct greedy runs failed token checks at bf16 near-ties (gap exactly 2 ulps, spec-decode "BAD" flips)
date: 2026-10-03..2026-10-11 (Qwen3.8-27B; exact day unknown) / same window; DSV4.1 2026-10-26
project: qwen3.8-27b, deepseek-v4.1
tags: [symptom:parity-mismatch, symptom:drift, layer:evaluation, layer:sampler, hw:v4, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# Near-tie flips misjudged as bugs

## Context
Qwen3.8-27B (bf16, stock vllm-tpu 0.30.0 + overlay, TP=4 per v4-8 host), correctness harness = HF transformers fp32
on CPU. DeepSeek-V4.1 serving gates on 24 v4 chips (2026-10-26).

## Symptom
- Batch 8 vs batch 1 flipped 4/8 rows; at 262k/64 one flip at token 245 with top-2 gap exactly 0.25 nats, which failed
  a strict `gap < 0.25` rule [reported].
- MTP (spec decode) checks marked divergences BAD at reference gap 1.31 although re-prefill already moved that margin
  by 3.44 [reported].
- Prefix-cache tie flips: one side gap 0, the other 0.125 (adjacent bf16 values swap).
- DSV4.1 bf16 batched vs solo: every first divergence at top-2 margin <= 1.32 logit.

## Root cause
At logit magnitude 16-32 one bf16 ulp is 0.125, so any change of reduction order (batch shape, chunking, spec verify
window) can swap the top-2 tokens when their gap is <= 2 ulps. The checks had no tie contract, or a strict
inequality exactly at the noise boundary. HF fp32 confirmed a genuine near-tie (gap 0.328 nats).

## How it was attacked
- What worked: look up the reference top-2 gap at the divergence position (`tests/batch/hf_gap_at_position.py`);
  three-way classification for spec decode (`tests/mtp/t_mtp.py`): near_tie (ref gap < 0.3), fragile (two non-spec
  paths, decode vs re-prefill, disagree on that margin at least as much), BAD otherwise.
- Dead ends: treating every flip as a bug (would have blocked batching and MTP); tie order replication (see 004).

## Fix
Rule: a flip is OK only if the reference top-2 gap is <= 0.25 nats (2 bf16 ulps at the logit magnitude). Long decode
scored teacher-forced by HF fp32 with a 0.3-nat tie: 30 seqs / 17,918 tokens, 0 bad, worst 0.162 [reported]. DSV4.1:
token gate excuses only near-ties with the threshold from a measured noise anchor (p99 3.07 logit), agreement >= 0.95
Clopper-Pearson, gate committed before runs.

## Cost
unknown (hours per false alarm) [estimate].

## Generalizable rule
Define correctness as "agrees with the fp32 reference except at measured near-ties"; set the tie threshold in bf16 ulps
at the actual logit magnitude (or from a reference noise anchor), use `<=`, and look up the reference margin before
calling a flip a bug. Excuse ties only after per-layer hidden parity is within the calibrated floor.

## Evidence
- [private notes: Qwen3.8-27B]
  (clone location: header of `ergo-private/notes/playbook-src/qwen.md`)
- [private notes: deepseek-v4-port] §2; `ergo-private/notes/ref-h2/tok_gate.py`
- `ergo-private/notes/playbook-src/qwen.md` B13; `ergo-private/notes/k4-qwen.md` §1b items 1-3, §2c; `ergo-private/notes/LESSONS.md` §1 item 12
- Related: [004](004-topk-tie-order-differs-jax-tpu-vs-torch-cpu.md), [../serving-api-engine/017-batched-serving-not-batch-invariant.md](../serving-api-engine/017-batched-serving-not-batch-invariant.md),
  [../process-agents-evaluation/003-bitexact-parity-below-floor.md](../process-agents-evaluation/003-bitexact-parity-below-floor.md),
  [../../proven-paths/hf-fp32-oracle-score-every-token.md](../../proven-paths/hf-fp32-oracle-score-every-token.md)
