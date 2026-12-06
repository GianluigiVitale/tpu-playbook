---
id: PP-native-checkpoint-streamed-on-device-dequant
title: Keep the native (fp8/fp4) checkpoint compact in host RAM, stream it from GCS with ranged reads, shard first, dequantize per shard on the TPU
projects: [deepseek-v4, glm-5.x]
tags: [layer:loader, layer:storage, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
last-verified: 2026-06-20 on v4-64 (DeepSeek-V4-Flash 284B), jax 0.10.1, libtpu 0.0.41
---

# Native checkpoint streamed from GCS, dequantized per shard on device

## When to use
Large quantized checkpoints (fp8/fp4) on a multi-host pod where every host's RAM would otherwise hold a full bf16 copy.
A pre-converted bf16 checkpoint of a 284B model is 530 GB and OOMs 400 GB hosts
([dead end](../dead-ends/whole-checkpoint-in-one-host-ram.md)).

## Recipe
- Stream from a same-region bucket with a ranged-read streamer (Run:ai streamer in vLLM; GCS JSON API ranged reads in
  the V4.1 per-host cache), never gcsfuse ([dead end](../dead-ends/gcsfuse-model-loading.md)).
- Shard at load: `device_put` with the target `NamedSharding` (head-TP weights went 28.41 -> ~20.1 GiB/chip). A
  `with_sharding_constraint` at use frees no HBM.
- Dequantize per shard on the TPU; check the dequant bit-exact against the model's own converter (`convert.py`).
- Per-host RAM budget with an abort before 15 % free; whole checkpoint on one host killed a worker and the pod.
- Run:ai streamer did not know safetensors `F8_E8M0`: every scale tensor raised KeyError (fork incident D5); check dtype support.

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Load from GCS (Run:ai streamer) | 3.5 min, 211-218 s/host, 12.3 GiB/s aggregate | reported | v4-64, 2026-06 | [private notes: deepseek-v4-port] §4 (on `origin/main`, added in [private commit]; not in the local `main` checkout) |
| Host RAM peak | 169-205 GB (vs 530 GB bf16 checkpoint) | reported | same | same |
| Dequant accuracy | max-abs 0.0 vs `convert.py` | reported | same | same |
| gcsfuse alternative | 70 min to 2 h (50 GB cache < 159 GB model: 5.7x re-download, ~906 GB NIC) | reported | same | same; `playbook-src/deepseek.md` incident 10 |

## Pitfalls
- `MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` looked right and was numerically wrong ([dead end](../dead-ends/moe-requantize-bf16-on-v4.md)).
- A loader that zeroed half of a fused FP8-dequantized tensor produced a "quality lottery" (GLM incident 1); pair with
  [fail-closed load integrity](fail-closed-load-integrity.md).
- torchax `t2j` zero-copy views raced the eager host-storage free (GLM incident 2).
- For MXFP4 experts at 700B+ scale, bf16 experts do not fit even sharded: keep them packed and decode in-kernel
  ([MXFP4 gmm_fp4](mxfp4-in-kernel-decode-gmm-fp4.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` "Proven paths" (native checkpoint); incidents 8-10
- `ergo-private/notes/k3-deepseek.md` §2 table rows 1-2, 5
