---
id: INC-num-2026-08-29-int64-hash-truncated-to-int32-x64-off
title: Per-layer n-gram embedding IDs wrong on TPU because 64-bit hash multipliers were silently truncated to int32 (JAX x64 off)
date: 2026-08-29 / 2026-08-29
project: qwen-flash-v6e
tags: [symptom:parity-mismatch, symptom:silent-failure, layer:model-math, hw:v6e, stack:jax, stack:tpu-inference]
status: fixed
---

# int64 math silently became int32 under TorchAX/JAX

## Context
qwen-flash-v6e (Qwen3.8-Flash-Next-FP8) on v6e-8, TorchAX path of tpu-inference. PLE (per-layer n-gram embeddings): the
official hash uses uint64 multiply/XOR modulo ~20M rows.

## Symptom
Depth-2 runner fixture log-prob error 0.1666 with the legacy hash vs 0.0031 with an exact-hash fixture on
byte-identical weights [reported]. No error or warning.

## Root cause
`torch.long` maps to int32 on TPU because `jax_enable_x64` is off, so the 64-bit multipliers were truncated and the
n-gram IDs were wrong.

## How it was attacked
- What worked: a controlled A/B where the two fixtures differ only in `qwen_flash_ple_hash_mode`; a CPU+TPU test against
  Python uint64 semantics at production-scale moduli (`scripts/verify_ple_u64_hash.py`).
- Dead ends: none recorded.

## Fix
Emulate uint64 multiply/XOR with two int32 words and a safe four-bit-limb remainder (`qwen_flash/models/layers.py`). PLE
IDs became exact.

## Cost
Part of 1 day [reported].

## Generalizable rule
With x64 off, treat any int64 arithmetic on device (hashes, ID math, large offsets) as broken until a test against
Python ints proves otherwise; assert dtypes of position/offset/ID arrays at trace time.

## Evidence
- [private notes: qwen-flash-v6e]
- `ergo-private/notes/playbook-src/qwen.md` A2; `ergo-private/notes/k4-qwen.md` §2b item 12
- Related: [../../proven-paths/parity-ladder-op-to-real-weights.md](../../proven-paths/parity-ladder-op-to-real-weights.md)
