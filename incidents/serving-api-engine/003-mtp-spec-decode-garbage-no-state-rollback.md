---
id: INC-serve-2026-10-03-mtp-spec-decode-garbage-no-state-rollback
title: MTP speculative decoding was ~3x faster but produced garbage text (recurrent state not rolled back)
date: 2026-10-03 / 2026-10-03
project: qwen3.8-27b, other (side project, GPU)
tags: [symptom:wrong-output, symptom:silent-failure, symptom:crash, layer:serving, layer:kernel, hw:v4, hw:v4-8, hw:gpu, stack:vllm, stack:tpu-inference, stack:pallas]
status: fixed
---

# MTP speculative decoding was ~3x faster but produced garbage text

## Context
Qwen3.8-27B on v4-8 hosts, stock vllm-tpu 0.30.0, `--speculative-config {"method":"mtp","num_speculative_tokens":3}`.
The same symptom was reported earlier on tpu-inference 0.28.0 in the public third-party
kaggle-tpu-lab project (GitHub).

## Symptom
About 3x faster decode, but corrupted output, e.g.

```
def fibonacci(n):  ->  if n is 0 or 1, return n = 2...
```

No error. Separately, the GDN kernel's SPEC mode halted v4.

## Root cause
GDN (linear-attention recurrent) state was not rolled back for rejected draft tokens. Upstream PR #3178 "[MTP] Mamba state
rollback for speculative decoding" was still OPEN (last update 2026-07-25); only its kernel half (#3189, SPEC mode) and slot
allocation (#3196) had merged, and the SPEC-mode kernel itself halts v4. Confirmed by a token-level comparison against
non-spec decoding and the HF fp32 reference.

Other occurrence (different cause, same class "spec decoding looks fine, output is wrong"): GPU serving side project
(vLLM): CUDA graphs / torch compile produced repeated tokens and zero MTP draft acceptance; `--enforce-eager` fixed it
(acceptance then about 61-84%) [reported]. GLM greenfield engine on v4-64: MTP acceptance 0.84-0.90 but verify step ~120 ms
vs ~70 ms, 0.95-1.02x speed and diverging outputs, so MTP was rejected [reported].

## How it was attacked
- What worked: three-way flip classification against an fp32 reference (`tests/mtp/t_mtp.py`): a divergence is near_tie if
  the reference top-2 gap < 0.3, fragile if two non-spec paths (decode vs re-prefill) disagree on that margin at least as
  much, else BAD. Every MTP token was also scored teacher-forced by HF fp32.
- Dead ends: the claim "tpu-inference >= 0.29 fixes MTP" was wrong (checked against the 0.28/0.29/0.30 tags); the kaggle
  0.28.0 patch does not apply to 0.30.0 (several hunks fail; a silent-bug trap exists in `fused_conv1d_gdn`).

## Fix
`q38` MTP rollback overlay: verify windows bypass the GDN kernel with an fp32 JAX recurrence (`q38/gdn_window.py`); the
state after window position t goes to slot `base+(L-1-t)`; `mtp-commit` copies slot `base+num_rejected` to `base` after
rejection sampling; `mtp-reorder` orders the batch [decodes][windows][prefills]. `serve_v4.sh` exits 4 ("REFUSING spec
decoding") for MTP>0 unless the rollback overlay is installed. Result [reported]: k=3 + async 108 vs 47 tok/s (2.29x),
acceptance 0.891/0.760/0.595, 0 BAD; non-spec vs MTP != HF top-1 at 1.07% vs 0.95%.

## Cost
Unknown in hours; fixed within the P3 lane on 2026-10-03 [reported].

## Generalizable rule
Never accept a speculative-decoding speedup without a token-level comparison to non-spec decoding and an fp32 reference;
"3x faster" can be 3x faster garbage. Recurrent-state models need explicit state rollback for rejected drafts. Collapsed
acceptance or repeated-token loops are cheap smells worth a metric.

## Evidence
- [private notes: Qwen3.8-27B],
  `tests/mtp/test_gdn_window.py`; `docs/STATUS.md` (fibonacci example; serve_v4 refusal); `docs/analysis/kaggle.md` items 1-2
- [private notes: side project] (CUDA graphs: repeated tokens, zero MTP acceptance; no git history)
- `ergo-private/notes/playbook-src/qwen.md` §B6; `ergo-private/notes/k4-qwen.md` §1b item 2;
  `ergo-private/notes/h1-glm-family.md` item 27; `ergo-private/notes/LESSONS.md` §1 item 24 and §8 item 48 (GLM MTP 0.95-1.02x)
- Related: [004](004-prompt-logprobs-with-spec-decode-kills-engine.md), [005](005-mtp-logprobs-misaligned-rows-kill-api.md),
  [006](006-structured-output-bitmask-row-order.md)
