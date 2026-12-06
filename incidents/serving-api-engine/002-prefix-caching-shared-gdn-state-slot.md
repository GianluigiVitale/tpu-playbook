---
id: INC-serve-2026-10-03-prefix-caching-shared-gdn-state-slot
title: With prefix caching on, concurrent requests returned garbage ("WeWeWe...") and the chip halted; every request shared one GDN state slot
date: 2026-10-03 / 2026-10-03
project: qwen3.8-27b
tags: [symptom:wrong-output, symptom:crash, symptom:silent-failure, layer:serving, hw:v4, hw:v4-8, hw:v4-64, stack:vllm, stack:tpu-inference]
status: fixed
---

# With prefix caching on, concurrent requests returned garbage and the chip halted

## Context
Qwen3.8-27B (hybrid: 48 GDN linear-attention layers + 16 gated attention, MTP) on one v4-8 host of the v4-64 pod, stock
vllm-tpu 0.30.0 plus the `q38` overlay. Single-host vLLM uses `UniProcExecutor`. tpu-inference installs the
`TPUHybridKVCacheCoordinator` hooks only in its mp/ray executors. vLLM enables prefix caching by default for hybrid models.

## Symptom
- T-BATCH (batch-N vs batch-1 greedy consistency) at batch 4: 4/4 wrong outputs at tokens 1-2 (gaps 0.6-1.75 nats, `docs/STATUS.md`).
- Prefix-cache hits diverged from cold runs.
- Prefix caching on with c64 halted the chip (reproduced twice).
- Under mixed load (worker-1, prefix on, 64 seqs, about 12 concurrent requests) concurrent greedy requests returned
  `WeWeWe...` (EOS after 5-15 tokens) while the same request alone was correct; then the server died with a TPU
  `fatal_error` / "Unknown error ... all pending programs will fail".

## Root cause
The stock coordinator gave GDN layers block ids from the attention pool (38, 41, 44, ...). The GDN op clipped them to the
last state slot, so read slot = write slot = 32 for every request: all requests shared one recurrent state. Confirmed by an
env-gated debug print of the read/write slots. The chip halt with prefix on + c64 was never separately root-caused; the
later worker-1 crash is "most likely" this bug plus [005](005-mtp-logprobs-misaligned-rows-kill-api.md), not formally
closed [reported].

## How it was attacked
- What worked: the batch-consistency test (batch N vs batch 1) found it; the slot debug print proved it.
- Dead ends: none recorded. Interim mitigation was a PREFIX=off default for about a day.

## Fix
Overlay `uni-hybrid-coordinator-hooks` installs the hooks in the engine-core process; the engine log then shows
`Initializing dual block pools`. After the fix [reported]: T-BATCH 4/4 and 16/16 exact; prefix hit == cold at 40/100/1000/6000
tokens. Prefix caching became ON in the throughput default ([private commit]).

## Cost
About a day of PREFIX=off defaults and two chip halts [reported].

## Generalizable rule
For hybrid (SSM/GDN + attention) models, run a batch-N vs batch-1 greedy consistency test with prefix caching ON, and check
the engine log proves the hybrid coordinator is active ("dual block pools") for your executor type. "Garbage under
concurrency, fine alone" means a shared-state/slot bug until proven otherwise.

## Evidence
- [private notes: Qwen3.8-27B] (overlay installs hooks under uni executor), [private commit]
  (T-BATCH finding), [private commit] (merge), [private commit] (prefix on in throughput default)
- [private notes: Qwen3.8-27B] "Critical fix: prefix caching"; T-API "Server bugs found" item 6 (WeWeWe crash)
- `ergo-private/notes/playbook-src/qwen.md` §B5, §B19; `ergo-private/notes/k4-qwen.md` §1d items 2, 6
- Related: [001](001-cross-request-leak-unpaged-prefill.md), [003](003-mtp-spec-decode-garbage-no-state-rollback.md)
