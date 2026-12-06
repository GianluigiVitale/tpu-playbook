---
id: DE-upstream-fused-ep-moe-kernel-v4
title: Public / upstream fused expert-parallel MoE Pallas kernel on TPU v4
date: 2026-09-20 (GLM); 2026-08 (qwen-flash-v6e at EP=1)
projects: [glm-5.x, qwen-flash-v6e]
tags: [layer:kernel, hw:v4, hw:v6e, stack:pallas, stack:tpu-inference]
verdict: dead-on-this-hw (v4 VMEM 16 MiB)
---

# Upstream fused EP MoE kernel on v4

## The idea
Reuse the public fused expert-parallel MoE kernel instead of writing a grouped kernel.

## What was tried
GLM: the public fused EP MoE kernel at production shapes on v4. qwen-flash-v6e: the fused EP MoE kernel at EP=1 on v6e.

## Why it failed
- v4: does not compile: needs 35.39 MiB VMEM vs 16 MiB per core ([private notes: glm-5.x] "Publish fused EP rejection").
- v6e at EP=1: output 0.0155 off a dense reference (localized by a same-input component swap).

## Cost
Small (compile-time rejection). [reported]

## Revisit only if
On v5e/v6e (128 MiB VMEM) after a same-input swap test against a dense reference; on v4 only with a re-tiled variant
whose declared VMEM stays <= ~8 MiB. On v4 the owner's grouped kernels (GLM `fp8_routed_projection`, DeepSeek `gmm_fp4`)
are the working path.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` incident 35; "Dead ends"
- `ergo-private/notes/playbook-src/qwen.md` incident A3; `ergo-private/notes/LESSONS.md` §5b
