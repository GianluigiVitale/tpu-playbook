---
id: INC-load-2026-06-14-bf16-dequant-before-sharding-exceeds-host-ram-and-hbm
title: Ray kills a worker at 387 of 400 GB host RAM during a 32-chip load: every host loaded the whole pre-converted bf16 checkpoint
date: 2026-06-14 / 2026-06-14 (DSV4); 2026-07-06 (GLM, caught at kickoff)
project: deepseek-v4, glm-5.x
tags: [symptom:oom-host, symptom:crash, layer:loader, layer:sharding, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# A 32-chip load ran out of host RAM: every host loaded the whole pre-converted bf16 checkpoint

## Context
v4-64 pod: 8 hosts x 4 chips, 400 GB RAM per host (no swap), 32 x 32 GiB HBM. Two projects, same root cause (expanding
FP8/FP4 weights to bf16 before they are sharded):
- DeepSeek-V4-Flash, first full 32-chip Ray run, vLLM + tpu-inference fork, 2026-06-14. Checkpoint pre-converted to
  bf16 (530 GB) to dodge v4's lack of FP8.
- GLM-5.2-FP8 (753B params), project kickoff 2026-07-06: the plan said "dequantize the FP8 checkpoint to bf16".

## Symptom
DSV4: a `RayWorkerWrapper` reached 387 of 400 GB host RAM and Ray killed it [reported].
GLM: no crash; the capacity arithmetic at kickoff showed the plan could not fit.

## Root cause
- DSV4: `vllm_model_wrapper.load_weights` sets `enable_expert_parallel=False` because tpu-inference does its own JAX-mesh
  sharding, so vLLM's EP weight filter is bypassed and every TPU-SPMD host is rank 0: each host loads the FULL model into
  CPU RAM before sharding. bf16 530 GB > 400 GB per host. Confirmed by a host-RAM diagnostic on all 8 hosts during the
  load plus reading the loader.
- GLM: 753B params in bf16 is ~1.5 TB, more than 32 x 32 GiB = 1 TiB of HBM [reported].
- Same arithmetic for a 1.08T-param MXFP4 model: a full fp32 dequant is ~4.3 TB of host RAM [estimate, u4].

## How it was attacked
- What worked: per-host RAM sampling during the load; capacity arithmetic per dtype before writing the loader.
- Dead ends: the pre-converted bf16 checkpoint (now a 530 GB bucket of waste).

## Fix
- DSV4: load the official native FP8/FP4 checkpoint (159 GB, fits in CPU), shard the packed weights to the TPU first,
  then dequantize to bf16 per shard on device in `process_weights_after_loading` (`VllmFp8DequantToBf16LinearMethod`,
  `_process_to_requant_dtype_v4`, gated by `REQUANTIZE_WEIGHT_DTYPE=bfloat16`; but see
  [005](005-requant-knob-and-empty-ignored-layers-corrupted-weights.md)). Host RAM peak 169-205 GB, flat; dequant
  bit-exact vs DeepSeek `convert.py` (max-abs 0.0) [reported]. deepseek-v4-port.
- GLM: keep FP8 resident in HBM with per-tile in-kernel dequant for routed experts; later only the non-routed tables were
  converted once to resident bf16 (~1.8 GB per chip) [reported]. glm-tpu `9a5be754`.

## Cost
DSV4: about 1 session plus a 530 GB bf16 bucket that became waste [reported]. GLM: none (caught at kickoff).

## Generalizable rule
Before the first multi-host run, compute checkpoint bytes loaded PER HOST (check whether every host loads everything)
against host RAM, and bytes per chip for every dtype choice against HBM. On TPU keep weights compact on the host and
expand them on device after sharding; on v4 (no FP8/FP4 MXU) dequantize inside the kernel, per tile.

## Evidence
- [private notes: deepseek-v4-port] ("32-chip CPU-RAM OOM root-cause + pivot to native FP8/FP4 dequant-on-TPU"), [private commit];
  [private notes: deepseek-v4-port] 2026-06-14 "(late pm)", "(night)"
- [private notes: tpu-inference fork] (always-bf16 prefix routing; cited in `playbook-src/deepseek.md` §8)
- `glm-tpu @ 9a5be754` (KICKOFF, 2026-07-06); `glm-tpu/docs/release/PROJECT_SUMMARY.md`
- `ergo-private/notes/playbook-src/deepseek.md` §8, `playbook-src/glm.md` §46, `notes/k3-deepseek.md` §2(b),
  `notes/u4-vllm-tpu-state.md` (4.3 TB fp32 estimate)
- Related: [ops-pod-infra/001](../ops-pod-infra/001-host-ram-runaway-freezes-worker.md) (one worker frozen by a 274 GB load,
  pod lost), `proven-paths/native-checkpoint-streamed-on-device-dequant.md`, `proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md`
