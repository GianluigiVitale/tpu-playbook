---
id: DE-whole-checkpoint-in-one-host-ram
title: Loading a whole (or pre-converted bf16) checkpoint into each host's RAM on a multi-host pod
date: 2026-06-14 (DSV4 bf16 OOM); 2026-09-24 (w0 runaway)
projects: [deepseek-v4]
tags: [layer:loader, layer:infra, hw:v4-64, stack:vllm, stack:tpu-inference]
verdict: dead
---

# Whole checkpoint in one host's RAM

## The idea
Pre-convert the FP4/FP8 checkpoint to bf16 once (simpler loader, no on-device dequant), or load the full checkpoint
on one host and scatter from there.

## What was tried
- DeepSeek-V4-Flash (284B): pre-converted bf16 checkpoint (~530 GB) loaded by every host on the 32-chip pod.
- 2026-09-24: the DSV4 274 GB checkpoint loaded on worker 0 only.

## Why it failed
- Each host loads the full model: 530 GB OOMs 400 GB hosts (host CPU-RAM OOM at 32-chip load).
- On w0: free RAM 284 GiB -> 6.7 GiB in ~3 min, no swap, kernel thrash; sshd alive but mute; the worker could only be
  recovered by restarting the whole slice ([dead end](simulate-maintenance-event-single-worker-reboot.md)).
- "Dequantize the FP8 checkpoint to bf16" was also an OOM trap as phrasing in GLM plans (GLM incident 46).

## Cost
DSV4: a load path rebuilt; w0 incident: ~1 h dark, the slice re-queued with new IPs (the 4th such occurrence; earlier
ones each ended with a pod recreation). [reported]

## Revisit only if
Never for a model larger than a small fraction of one host's RAM. Use the native checkpoint, shard first, dequantize
per shard on device ([proven](../proven-paths/native-checkpoint-streamed-on-device-dequant.md)), or a per-host packed
cache of only that host's slots ([proven](../proven-paths/per-host-packed-weight-cache.md)), with a per-host RAM budget
that aborts before 15 % free.

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` incident 8; "Dead ends" (pre-converted bf16)
- `ergo-private/notes/playbook-src/ops-infra.md` incident 7; `ergo-private/notes/playbook-src/glm.md` incident 46
- [private notes: deepseek-v4-port] §4
