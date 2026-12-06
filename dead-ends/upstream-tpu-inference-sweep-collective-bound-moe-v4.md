---
id: DE-upstream-tpu-inference-sweep-collective-bound-moe-v4
title: Mining upstream vllm-project/tpu-inference for decode speed on a collective-bound MoE on v4-64
date: 2026-12-04
projects: [amazon-ergo]
tags: [layer:moe, layer:collective, layer:spec-decode, hw:v4, hw:v4-64, stack:tpu-inference, stack:pallas]
verdict: mostly-not-applicable (2 small glue levers survived)
---

# Upstream tpu-inference sweep (HEAD 56fa4c6) for a collective-bound MoE on v4-64

## The idea
Before writing more kernels, check whether vllm-tpu (tpu-inference) already solved the remaining costs:
b1 decode 20.9 ms/step = all-reduce 9.0 ms (130 psums/step, straggler wait) + MXFP4 kernels 2.8 + glue 6.5 + copy 1.4.

## What was tried
Five read-only lenses (MoE/quant kernels, collectives, spec decode/sampler, runner/attention, playbook re-scan) +
one skeptical synthesizer that checked each claim against upstream source, our code and our notes.

## Why it (mostly) failed
- Collectives: upstream issues the same 2 collectives/layer (attention all-reduce + one MoE psum, shared expert
  folded in via defer_all_reduce). Its innovations are SparseCore (v5p+/v7x only), v7x 2-core hierarchy,
  fp8/bf16 combine payloads (break bitwise parity), all_gather_matmul (prefill), and fused GMM2 + remote-DMA
  combine (= our closed P7; every chip still waits for the busiest row). See xla-level-psum-variants-ici-v4-64.md.
- MoE kernels: fused EP MoE kernels do not fit v4 VMEM (upstream-fused-ep-moe-kernel-v4.md); upstream MXFP4
  requantizes to block 512 (lossy vs a bitwise MXFP4 gate) and folds scales with a bf16 multiply (our exponent-add
  fold is cheaper). No expert load balancing upstream (our placement/replicas are ahead).
- Spec decode: our block verify + on-device round loop + rollback-free KV is already ahead.

## What survived (both under 0.5 ms each, ride a bundle arm)
- RoPE / qk_norm narrow-minor-dim relayout copies (0.59 ms/step b1 measured in xprof; incident
  compiler-xla-compile/012). Upstream has the same issue family (envs ROPE_CACHE_ROW_MAJOR).
- Gather-free router select (upstream kernels/router_topk.py k row-max passes, ties to lowest id): lax.top_k
  0.20/0.36 ms + take_along_axis w0 gather 0.16/0.43 ms at b1/b16. Exact XLA one-hot step first.
- Serving ideas worth taking: stop/short decode calls when requests queue (runner/decode_loop.py), static
  all-greedy sampler program, per-jit compiler options for prefill only.

## Cost
~1M subagent tokens, 35 min wall, no pod time.

## Revisit only if
Moving to v5p/v6e/v7x (SparseCore offloads, larger VMEM for fused EP kernels, fp8 MXU), or upstream adds expert
load balancing / batch-invariant collective algorithms.

## Evidence
ergo-private/notes/r1-tpu-results.md (diag2 xprof row), an agent workflow synthesis (2026-12-04).
