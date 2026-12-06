---
id: INC-load-2026-08-28-resize-on-non-resizable-storage-crash
title: Engine startup crashes in weight cleanup with "Trying to resize storage that is not resizable"
date: 2026-08-28 / 2026-10-26 (re-fixed independently in the DSV4.1 fork; upstream PR still open)
project: qwen-flash-v6e, deepseek-v4.1
tags: [symptom:crash, layer:loader, hw:v6e, hw:v4-64, stack:tpu-inference, stack:vllm]
status: fixed
---

# Engine startup crashes in weight cleanup with "Trying to resize storage that is not resizable"

## Context
tpu-inference torchax path, unquantized weights. Two occurrences:
- qwen-flash-v6e: Qwen3.8 safetensors plus `torch.save` inputs, real-engine startup on v6e-8, 2026-08-28.
- DeepSeek-V4.1 fork on v4, fp32 weights, 2026-10-26.
Not observed with bf16 Qwen3.8-27B on tpu-inference 0.30.0 [reported, `ANALYSIS.md` §1.6].

## Symptom
```
Trying to resize storage that is not resizable
```
raised during unquantized linear / bias / MoE cleanup after `t2j`, so the engine never reaches READY.

## Root cause
After conversion the loader frees host storage with `tensor.untyped_storage().resize_(0)`. Tensors backed by mmap'd
safetensors or numpy views have non-resizable storage (fp32 goes through numpy in `t2j`). The FP8 path already had a
safe helper; the unquantized path did not. Confirmed by code reading and the failing startup.

## How it was attacked
- What worked: a guarded helper at every free site.
- Dead ends (rejected in adversarial review, not run): cloning before transfer (doubles peak host memory) and a
  process-global monkeypatch of `resize_`.

## Fix
Try `resize_(0)`, else `tensor.set_(torch.storage.UntypedStorage())`, at all 7 sites:
- a local patch [private notes: qwen-flash-v6e];
- an upstream tpu-inference PR by the author (not linked here);
- DSV4.1 fork re-did it independently: [fork commit] (2026-10-26).

## Cost
unknown (startup blocker; no wall-clock recorded).

## Generalizable rule
Code that frees host weight storage must tolerate mmap- and numpy-backed storage: use one guarded helper and never
assume `resize_` works. Keep track of local patches so a second project does not rediscover the same crash.

## Evidence
- [private notes: qwen-flash-v6e] (qwen-flash-v6e history from [private commit], 2026-08-28)
- [private notes: tpu-inference fork]
- `ergo-private/notes/playbook-src/qwen.md` A10, C1
- Related: [002](002-t2j-zero-copy-alias-freed-before-h2d.md) (the same free path is the hazard there), `case-studies/qwen-flash-v6e.md`
