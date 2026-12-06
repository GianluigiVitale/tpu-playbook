---
id: INC-ker-2026-06-13-e2001-sub-bf16-matmul
title: "E2001 CompileTimeMosaicUnsupportedRhsType": Mosaic on v4 rejects fp8 and int8 matmul operands inside Pallas kernels
date: 2026-06-13 / 2026-10-25 (re-seen for int8)
project: deepseek-v4, glm-5.x, deepseek-v4.1
tags: [symptom:crash, layer:kernel, hw:v4, hw:v4-8, hw:v4-64, stack:pallas, stack:mosaic, stack:tpu-inference]
status: mitigated
---

# Mosaic on v4 rejects fp8 / int8 matmul operands (E2001)

## Context
Three occurrences, same root cause:
1. DeepSeek-V4-Flash, 2026-06-13, v4-8: upstream MLA v2 kernel (`kernels/mla/v2/kernel.py`), which supports only an
   fp8 KV cache (no pure-bf16 KV fallback). jax/jaxlib 0.10.1, libtpu 0.0.41.
2. GLM-5.2 FP8, 2026-07-07: tpu-inference `gmm_v2` grouped matmul with block-quantized FP8 MoE weights (block 128).
3. DeepSeek-V4.1-Flash P0, 2026-10-25, one v4 chip, jax 0.11.2 / libtpu 0.0.48: int8 x int8 expert matmul in Pallas.

## Symptom
```
E2001 CompileTimeMosaicUnsupportedRhsType: Unsupported matmul RHS type: vector<128x128xf8E4M3FN>
E2001 CompileTimeMosaicUnsupportedRhsType: vector<128x128xi8>
```
A compile failure, not a numerical error. In case 1 it appeared only after the VMEM blocker in the same kernel was fixed
(see 007). The same int8 x int8 -> int32 matmul through XLA (`jnp.dot`) works: exact, 257.6 TOPS at m=1024, no 2x
over bf16 [measured, P0].

## Root cause
The v4 MXU has no fp8, fp4 or int4 matmul, and Mosaic on v4 also rejected the int8 x int8 dot (error names the i8
RHS). `jax/_src/tpu_info.py` lists v4 int8/fp8/int4 ops as "Not Available"; its `supports_dot_dtypes` for v4 is lhs in
(F32, BF16), rhs in (F32, BF16, S8) (source read, u4), so an int8 LHS is never native; a bf16 x int8 Pallas dot was not
tested in these sources. XLA lowers int8 x int8 dots; Mosaic did not.

## How it was attacked
- What worked: ran the upstream kernel test (`tests/kernels/mla_v2_test.py`) on v4 to find the real blockers instead of
  trusting an audit guess (the audit had predicted a block-size NotImplementedError); read the test note "V2 only
  supports FP8 KV cache".
- Dead ends: none recorded beyond the wrong audit guess.

## Fix
- Case 1: trace-time flag `_upcast_kv_for_v4` (device_kind == "TPU v4" and KV bitwidth < 16) upcasts fp8 KV to bf16 right
  before each QK and PV einsum, per 256-chunk to keep the VMEM peak low. 31/34 configs pass vs the kernel reference; the
  3 failures are VMEM (`17.18M of 16.00M`) [reported] ([private notes: deepseek-v4-port]).
- Case 2: route an FP8 RHS through gmm_v2's dequantize-in-VMEM path when `tpu_generation() == 4`; weights stay FP8 in HBM,
  only the current tile is dequantized; v5e/v6e byte-identical (fork commit). This exposed the VMEM estimator bug
  in 008.
- Case 3: int8 weights run either through XLA (fused s8 dot) or through Pallas with in-VMEM widening to bf16 (see 018 for
  the speed consequence).

## Cost
Under one session each [reported].

## Generalizable rule
On v4, every sub-bf16 operand (fp8, int8, fp4, int4) must be widened to bf16 in VMEM before it reaches a Pallas dot;
gate the widening on the device generation so other chips stay byte-identical. int8 matmuls work only through XLA.

## Evidence
- [private notes: deepseek-v4-port] "Blocker 2"
- [private notes: tpu-inference fork] (commit body)
- [private notes: deepseek-v4-port] "Bottom line" (int8 E2001)
- `ergo-private/notes/playbook-src/deepseek.md` §2; `notes/u4-vllm-tpu-state.md` §2 (tpu_info); `notes/u2-other-repos.md`
  §3; `notes/LESSONS.md` §2 item 8
- Related: [006 fp8 upcast arith.cmpi](006-mosaic-arith-cmpi-on-8bit-values-v4.md),
  [007 VMEM OOM](007-vmem-oom-v5-v6-sized-kernel-tiles-on-v4.md), [018 int8 widening slow](018-pallas-int8-byte-load-widening-slow-on-v4.md),
  [hardware v4](../../hardware/tpu-v4.md)
