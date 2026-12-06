---
id: INC-serve-2026-10-03-language-model-only-vit-warmup-crash
title: Serving a VLM text-only with --language-model-only crashed at warm-up (StageMissingLayer(vision_tower))
date: 2026-10-03 / 2026-10-03
project: qwen3.8-27b
tags: [symptom:crash, layer:serving, layer:compiler, hw:v4, hw:v4-8, stack:vllm, stack:tpu-inference]
status: fixed
---

# --language-model-only crashed at warm-up

## Context
Qwen3.8-27B (checkpoint includes a vision tower) on v4-8 hosts, stock vllm-tpu 0.30.0, intended text-only serving.

## Symptom
```
StageMissingLayer(vision_tower)
```
at warm-up/precompile when started with `--language-model-only`.

## Root cause
With `--language-model-only` the vision tower is not loaded, but tpu-inference 0.30.0 warm-up still precompiled the ViT
programs [reported].

## How it was attacked
- What worked: a text-only route via zero multimodal limits first, then a targeted overlay.
- Dead ends: none recorded.

## Fix
First `--limit-mm-per-prompt` 0 as the text-only route ([private commit]); then overlay `language-model-only-no-vit` disables ViT
precompile under `--language-model-only` ([private commit], merged in [private commit]).

## Cost
Unknown [no number in sources].

## Generalizable rule
When serving a multimodal checkpoint text-only, check that warm-up/precompile does not touch the vision tower; precompile
must cover exactly the stages that are loaded.

## Evidence
- [private notes: Qwen3.8-27B]
- `ergo-private/notes/playbook-src/qwen.md` §B10
