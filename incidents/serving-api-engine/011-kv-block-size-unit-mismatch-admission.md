---
id: INC-serve-2026-10-08-kv-block-size-unit-mismatch-admission
title: vLLM refused max_model_len 32768 with "4.0 GiB KV needed > 4.0 GiB available"; admission counted 16-token pages, TPU uses 128
date: 2026-10-08 / 2026-10-08
project: mxu-numerics
tags: [symptom:crash, layer:serving, hw:v6e, stack:vllm, stack:tpu-inference]
status: fixed
---

# max_model_len admission refused: KV block-size unit mismatch

## Context
mxu-numerics SERV-01 on v6e-4, vllm-tpu 0.31.0 (jax 0.11.0, libtpu 0.0.44), `num_gpu_blocks_override=2048`,
`max_model_len=32768`.

## Symptom
Arm R1 FAILED at 21:05:49Z:

```
...max seq len (32768), 4.0 GiB KV cache is needed, which is larger than the available KV cache memory (4.0 GiB) ...
estimated maximum model length is 32752
```

## Root cause
The admission check counted the block override in the default 16-token pages (2048 x 16 = 32768 tokens, minus slack), while
the TPU allocator uses 128-token blocks. Confirmed by pinning `block_size=128` and reading back 2048 x 128 = 262,144 KV tokens.

## How it was attacked
- What worked: reading the arithmetic in the error message (32752 vs 32768) against the override.
- Dead ends: none recorded.

## Fix
Pin `block_size=128` explicitly (`gen_greedy --block-size`, `run_serv01.sh BLOCK_SIZE=128`) on both TPU generations
(`41a5e20`). Relaunched at 21:13Z.

## Cost
About 10 min [reported].

## Generalizable rule
When you pin vLLM KV blocks, pin `block_size` too, and read the engine log for the effective block count, block size and KV
dtype.

## Evidence
- [private notes: mxu-numerics] §1
- `ergo-private/notes/playbook-src/mxu.md` §4
- Related: [010](010-dcp-block-size-double-multiplied-kv-corruption.md), [020](020-engine-defaults-silently-changed.md)
