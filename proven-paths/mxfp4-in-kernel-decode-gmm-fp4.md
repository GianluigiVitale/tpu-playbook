---
id: PP-mxfp4-in-kernel-decode-gmm-fp4
title: MXFP4 MoE experts kept packed in HBM and decoded per tile in VMEM inside a grouped matmul (gmm_fp4, fp4_bf16 format) on v4
projects: [deepseek-v4.1, amazon-ergo]
tags: [layer:kernel, hw:v4, stack:pallas, stack:mosaic, stack:tpu-inference]
last-verified: 2026-10-25 on 1 v4 chip and 24 v4 chips (tpu-inference fork, jax 0.11.2, libtpu 0.0.48)
---

# MXFP4 experts decoded in-kernel (gmm_fp4)

## When to use
FP4 (MXFP4, e2m1 + UE8M0 scales) MoE checkpoints too large for bf16 or int8 experts in HBM. v4 has no fp4/fp8 MXU, so
the decode is VPU integer-bit work inside the kernel. For V4.1, bf16 experts alone were ~1.04 TiB (more than the whole
v4-64); int8 experts (Plan B') left less than the 5 GiB/chip headroom rule.

## Recipe
- Kernel: gmm_fp4 in the author's private tpu-inference fork [private notes: tpu-inference fork] (copy at
  `ergo-private/notes/ref-u2/gmm_fp4.py`; an adapted copy ships as `ergo-tpu-v4-64/tests/fixtures/third_party/gmm_fp4.py`), megablox-style group metadata,
  ragged/empty groups, EP shard via `group_offset`. Tests in the fork (20 passed).
- Load-time repack into int32 containers (int8 byte loads are slow on v4 Mosaic) and scales packed 4 per int32
  (386 -> 245 us). Packing tiles >= 512 (small-tile v4 Pallas bug).
- Format `fp4_bf16`: each 16-bit half emitted directly as bf16 with the UE8M0 exponent folded in (~12 int ops per 2
  weights).
- `make_metadata(...)` once per layer (saves ~50 us/call). Pad each expert's rows to `tm` (ragged unaligned groups cost
  1.4-1.7x). Megacore splits only the "parallel" n axis: N/tn even >= 2.
- Benchmark with >= 32 experts per call so the working set exceeds v4's 128 MiB CMEM (E=8 int8 "reached" 1.36 TB/s).

## Numbers
| metric (1 v4 chip, E=16, shapes 5120<->2304, us/call) | value | label | date | evidence |
|---|---|---|---|---|
| up, m=16: bf16 megablox / fp4_bf16 / int8 | 436 / 352 (300 with shared metadata) / 311 | reported | 2026-10-25 | [private notes: deepseek-v4-port] |
| up, m=64 | 454 / 387 (336) / 340 | reported | same | same |
| up, m=256 | 537 / 511 / 491 | reported | same | same |
| up, m=1024 | 1560 / 1627 / 1619 | reported | same | same |
| HBM/bitcast floor | 121 us (decode is VPU-bound) | reported | same | same |
| Real-checkpoint gate (V4.1 layer 3 experts 0-15) | 9/9 bit-exact; UE8M0 range 119..122 | reported | same | same |
| XLA dequant-then-dot at m=16 (counter-example) | int8 3,371 us, fp4 17,197 us (vs Pallas 472 / 1,034) | reported | 2026-10-25 | [private notes: deepseek-v4-port] |

fp4 costs 1.01-1.15x int8 and beats bf16 megablox up to m=256.

## Pitfalls
- `decode_cache` mode was slower everywhere.
- Some tm/tn/tk combos fail to compile on 16 MiB VMEM: keep a per-m tile table.
- Host numpy repack ~1.6 s per 16-expert matrix: vectorize or cache offline ([per-host cache](per-host-packed-weight-cache.md)).
- Upstream tpu-inference MXFP4 dequantizes the whole w13/w2 to f32 in one jit (32 GiB per matrix at Ergo scale): OOM.

## Evidence
- `ergo-private/notes/u2-other-repos.md` §2.1-2.4; `ergo-private/notes/LESSONS.md` §5a item 2
- `ergo-private/notes/playbook-src/deepseek.md` incident 30; "Dead ends" (Plan B' int8 experts)
