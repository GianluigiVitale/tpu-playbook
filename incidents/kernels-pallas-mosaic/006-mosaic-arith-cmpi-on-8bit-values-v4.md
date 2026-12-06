---
id: INC-ker-2026-07-08-arith-cmpi-8bit-v4
title: "failed to legalize operation 'arith.cmpi'": fp8->bf16 converts and 8-bit selects/multiplies do not lower in Mosaic on v4
date: 2026-07-08 / 2026-07-09
project: glm-5.x
tags: [symptom:crash, layer:kernel, hw:v4-64, stack:pallas, stack:mosaic, stack:tpu-inference, stack:vllm]
status: fixed
---

# fp8 KV cache: 8-bit compare/select/multiply do not legalize in Mosaic on v4

## Context
GLM-5.2-FP8 on the v4-64 pod, phase 1 (vLLM + tpu-inference fork), 2026-07-08/09. The fp8-KV route
(`GLM_KV_CACHE_DTYPE=fp8`) was tried to fit 128K context on one chip at dcp=1. The MLA v2 kernel upcasts fp8 KV to bf16
on v4 (`_upcast_kv_for_v4`, see 005). That upcast had only been validated at small v4-8 shapes.

## Symptom
```
Mosaic failed to compile TPU kernel: failed to legalize operation 'arith.cmpi'
... 'arith.cmpi' (vector<8x128x4xi8>, predicate=ne)
loc(select_n(pack_new_kv.<locals>.merge_loop_body kv_utils.py:204:25))
```
At 128K and at 8K alike (code path, not size). The bf16 KV build of the same kernel compiled.

## Root cause
Two independent 8-bit sources, both confirmed on the pod build:
1. A direct fp8->bf16 `astype` in the upcast read path falls back to a software convert helper whose fp8 special-value
   handling emits an integer compare Mosaic cannot legalize on v4.
2. The 6 merge `lax.select` ops on packed fp8 (i8) registers in `pack_new_kv`'s merge loop emit an i8
   `arith.cmpi ne`; for bf16 (16-bit) Mosaic legalizes the same select.
The MLIR `loc(...)` in the error named the exact source line of source 2. A third failure was self-inflicted: the first
select fix built its blend mask with an i8 multiply, and v4 Mosaic rejects i8 `arith.muli` ("Only vector<i16>/<i32>
supported") (fork commit).

## How it was attacked
- What worked: reading the MLIR `loc` in the Mosaic error to map it to `kv_utils.py:204`; parallel fix candidates
  (bitcast-widen, branchless mask, uint32 merge), each checked against `pack_new_kv_reference` in interpret mode for bf16
  and fp8, then adversarial review, then one pod build.
- Dead ends: the "f32 hop" `x.astype(f32).astype(bf16)` (fork commit): a CPU test of the Mosaic convert routing said
  it avoided the cmpi, but on real libtpu the identical `arith.cmpi` persisted (the cmpi rides inside the fp8->f32 extf
  leg). The CPU routing test was not faithful to v4 libtpu.

## Fix
- Branchless bit-manipulation e4m3fn->bf16 upcast: bitcast the byte, remap sign/exponent/mantissa with integer
  shift/and/or/add/mul only, NaN codes 0x7F/0xFF to bf16 qNaN; signed int32 throughout because Mosaic only implements
  signed->signed integer widening (`extsi`) (fork commit). Bit-equality tested on all 256 e4m3fn codes including NaN
  payloads (fork commit).
- Replace the i8 select in `pack_new_kv` with `_dtype_safe_select`: a byte-granular bitwise blend on the uint8 view
  (`(a&m)|(b&~m)`), bf16 path unchanged (fork commit); build its 0x00/0xFF mask in int32, then narrow (fork commit). Parity fp8 30/30 and bf16 30/30 bit-exact vs a numpy oracle on CPU interpret [reported]. Q kept in bf16.
- Result 2026-07-09 16:15: the fp8-KV kernel compiled on v4; 128K then became HBM-capacity bound (overlays 2.05 G)
  [reported] (glm-tpu `f84e39e0`).

## Cost
About 1 day across two retries on the pod [estimate from log timestamps 2026-07-08 20:05 to 2026-07-09 16:15].

## Generalizable rule
In Pallas on v4, avoid every 8-bit vector compare, select or multiply and every direct fp8 `astype`: bitcast to int32,
do integer bit manipulation, then build bf16/f32 bits. Read the MLIR `loc` to map a Mosaic legalization error to a
source line. A CPU test of Mosaic lowering does not prove the v4 libtpu build; only a real compile does.

## Evidence
- [private notes: tpu-inference fork] (f32 hop, did not work), [fork commit] (branchless fix),
  [fork commit] (256-code test), [fork commit] (byte-wise select), [fork commit] (int32 mask, i8 muli)
- [private notes: glm-5.x]; RESEARCH_LOG ([private notes: glm-5.x])
  entries 2026-07-08 20:05, 20:20; 2026-07-09 00:45, 14:15, 16:15
- `ergo-private/notes/playbook-src/glm.md` §13; `notes/k4-qwen.md` §3.7
- Related: [005 E2001](005-mosaic-e2001-fp8-int8-matmul-rhs-rejected-on-v4.md),
  [017 interpret vs TPU](017-pallas-interpret-mode-differs-from-tpu.md)
