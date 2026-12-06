---
id: INC-serve-2026-10-03-prompt-logprobs-with-spec-decode-kills-engine
title: One client request with prompt_logprobs under spec decoding killed the engine (EngineDeadError for every later request)
date: 2026-10-03 / 2026-10-03
project: qwen3.8-27b
tags: [symptom:crash, layer:serving, hw:v4, hw:v4-8, stack:vllm, stack:tpu-inference]
status: fixed
---

# One prompt_logprobs request under spec decoding killed the engine

## Context
Qwen3.8-27B on v4-8 hosts, stock vllm-tpu 0.30.0 + `q38` overlay, OpenAI-compatible server with MTP speculative decoding
enabled (see [003](003-mtp-spec-decode-garbage-no-state-rollback.md)).

## Symptom
A single request asking for `prompt_logprobs` raised inside the engine core:

```
ValueError ... not supported with speculative decoding
-> EngineDeadError
```

After that every later request failed until the server was restarted.

## Root cause
The unsupported feature combination (prompt_logprobs + speculative decoding) was rejected only inside the engine core, where
an exception is fatal to the whole engine, instead of in the API process where it can become a client error.

## How it was attacked
- What worked: API test suite exercising request options against the spec-decoding server.
- Dead ends: none recorded.

## Fix
Overlay `mtp-api-validate` (patches `tpu_platform.validate_request`) rejects the request in the API process: the client gets
HTTP 400 and the engine survives. First added in [private commit] (ValueError in `validate_request`), switched to
`VLLMValidationError` in [private commit]; both merged via [private commit].

## Cost
Unknown [no number in sources].

## Generalizable rule
Validate unsupported request features in the API process. Any client-triggerable exception inside the engine core is a
denial of service for every user of the server.

## Evidence
- [private notes: Qwen3.8-27B] (first API-400 validation), [private commit] ("prompt_logprobs -> VLLMValidationError (400)"), [private commit] (merge)
- `ergo-private/notes/playbook-src/qwen.md` §B7
- Related: [005](005-mtp-logprobs-misaligned-rows-kill-api.md), [007](007-prompt-logprobs-multihost-fetch-and-oom.md)
