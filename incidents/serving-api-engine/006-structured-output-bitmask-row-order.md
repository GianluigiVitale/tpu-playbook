---
id: INC-serve-2026-10-03-structured-output-bitmask-row-order
title: HTTP 500 "grammar rejected tokens" at >= 2 concurrent JSON-schema/tool_choice requests (bitmask rows in the wrong order)
date: 2026-10-03 / 2026-10-03
project: qwen3.8-27b
tags: [symptom:crash, symptom:wrong-output, layer:serving, layer:sampler, hw:v4, hw:v4-8, stack:vllm, stack:tpu-inference]
status: fixed
---

# Structured-output bitmask rows applied in the wrong order

## Context
Qwen3.8-27B on v4-8 hosts, stock vllm-tpu 0.30.0 + `q38` overlay, OpenAI API with `response_format` json_schema and
`tool_choice` (xgrammar backend), with and without MTP and async scheduling.

## Symptom
- xgrammar "grammar rejected tokens", HTTP 500 for 2/9 to 4/8 requests at 2-8 concurrent json_schema/tool_choice requests
  (17-50% HTTP 500). Serial requests passed.
- With MTP, JSON-schema requests also failed (one bitmask row per request instead of 1 + num_draft).
- With async scheduling + structured output: `AttributeError: __delitem__` -> `EngineDeadError`.

## Root cause
tpu-inference `structured_decoding_manager.py` mapped grammar bitmask rows in `sorted(req_id)` order, while vLLM orders
them as `structured_output_request_ids` (the scheduler/batch order). With one request the orders agree, so serial tests pass.
Under MTP the manager also produced one row per request instead of one per verify position; under async scheduling draft ids
were handed over in a type vLLM tried to mutate.

## How it was attacked
- What worked: a concurrent structured-output API test (`tests/api/structured_concurrency.py`, `--jobs N`).
- Dead ends: none recorded.

## Fix
Overlays `structured-output-order` (rows in GrammarOutput order, [private commit]), `mtp-structured` (bitmask per verify position,
[private commit]), `mtp-async-draft-lists` (pass draft ids as lists, [private commit]). Result [reported]: json_schema concurrency 28/28
valid.

## Cost
Unknown [no number in sources].

## Generalizable rule
Any per-request side tensor (grammar bitmask, logprob rows, sampling params) must be indexed in the batch's row order; test
it with concurrent requests and permuted request ids, never serially only.

## Evidence
- [private notes: Qwen3.8-27B]
- `ergo-private/notes/playbook-src/qwen.md` §B9; `ergo-private/notes/k4-qwen.md` §1d item 3
- Related: [005](005-mtp-logprobs-misaligned-rows-kill-api.md), [003](003-mtp-spec-decode-garbage-no-state-rollback.md)
