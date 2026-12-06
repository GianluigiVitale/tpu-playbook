---
id: INC-coll-2026-07-07-decode-token-bucket-padding-taxes-collectives
title: Decode ran 2-10x / 1.6x slower than validated because the token bucket padded each step's rows; padding taxes every collective
date: 2026-07-07 / 2026-10-26
project: glm-5.x, deepseek-v4.1, qwen3.8-27b
tags: [symptom:slow, layer:collectives, layer:serving, layer:launcher, hw:v4-64, stack:vllm, stack:tpu-inference, hw:v4]
status: fixed
---

# Decode token-bucket padding taxed every collective and matmul

## Context
vLLM / tpu-inference pads the decode batch to a minimum token bucket (`TPU_MIN_TOKEN_BUCKET` / `MIN_TOKEN_BUCKET`,
`TPU_MIN_NUM_SEQS`). Three occurrences on v4:
1. GLM-5.2, vLLM path, 32 chips, 2026-07 (launcher default).
2. DeepSeek-V4.1, 24 chips over DCN, 2026-10-26.
3. Qwen3.8-27B, one TP=4 replica per v4-8 host, stock vllm-tpu 0.30.0, 2026-10-03.

## Symptom
1. GLM: any relaunch without an override used bucket 512, so each ~7-token decode step ran a 512-padded program: a
   silent 2-10x decode regression [reported]. Every validated run had used 32.
2. DSV4.1: b1 ran at T=16 rows; engine ITL 239 ms [measured].
3. Qwen: all-reduce message `bf16[bucket,5120]` cost 26.7 us at bucket 64 vs 17.3 us at bucket 16 [measured]; 128
   all-reduces per step.

## Root cause
The padded row count multiplies compute AND the payload of every per-layer collective. On a latency-bound step the
collective cost still grows with payload (DCN psum T=1 1.32-1.46 ms, T=8 1.9, T=32 3.2 ms). In GLM the effective
value was also not recorded in run provenance, so the regression was invisible.
Counter-case: padding BELOW the sublane height hurts. Qwen bf16 64-layer linear stack M=1 13.31 ms vs M=8 12.03 ms;
int8 at M=1 ran at ~555 GB/s [measured]. The right bucket is model-, path- and topology-specific.

## How it was attacked
- What worked: GLM docs/03 roofline ranked bucket-512 padding as suspect #1 (`dee04d14`); DSV4.1 and Qwen read the
  collective shapes from the trace and A/B'd bucket values with a quality gate.
- Dead ends: none recorded.

## Fix
1. GLM launcher default 512 -> 32 (glm-tpu `c00c9cff`, 2026-07-12).
2. DSV4.1 `MIN_TOKEN_BUCKET=1` + `TPU_MIN_NUM_SEQS=1` (T=2, the kv_packing floor): ITL 239 -> 151 ms; Gate Q1 PASS
   616/641; made the serving default (fork commit) [measured]. Tokens moved only at near-ties (bf16 not batch-invariant).
3. Qwen `MIN_TOKEN_BUCKET=16`: -1.22 ms at b1; with `--mamba-cache-dtype float32` b1 21.9 -> 18.65 ms [measured]. Note:
   `scripts/serve_v4.sh` still defaulted to 64 when PERF.md was written (the lead was to decide).

## Cost
GLM: every override-less relaunch before 2026-07-12 ran 2-10x slow [reported]. DSV4.1: 88 ms/token at b1 [measured].

## Generalizable rule
Sweep the decode bucket on the real path (e.g. 1/2/8/16/64) and pick per model and topology; never below the sublane
height for matmuls if it costs bandwidth. Default every performance knob to the validated value and record the effective
value in each run's provenance.

## Evidence
- [private notes: glm-5.x] (docs/03 throughput analysis)
- fork [private notes: tpu-inference fork] (local [private notes: tpu-inference fork]); [private notes: deepseek-v4-port] §2c
- [private notes: Qwen3.8-27B] §1-2; `docs/STATUS.md` (W8A16 table)
- `ergo-private/notes/playbook-src/glm.md` §18; `playbook-src/qwen.md` D8; `ergo-private/notes/h2-moe-qwen.md` §2
- Related: [002](002-dcn-psum-latency-floor-caps-decode.md), `case-studies/qwen3.8-27b.md`

## Second report of the same event (formerly serve-019)

This event was filed twice in the working notes, once as serve-019 (Decode padded to the minimum token bucket). The second report is kept below, unedited apart from heading levels and links.

### Context
- GLM-5.2 on the v4-64 pod via vLLM + tpu-inference fork, 2026-07-12 audit of the launcher.
- DeepSeek-V4.1 on 24 v4 chips (6 DCN slices), b1 decode latency work, 2026-10-26.

### Symptom
- GLM: any relaunch without an override used `TPU_MIN_TOKEN_BUCKET=512`, so every 7-token decode step ran a 512-padded
  program: a silent 2-10x decode regression [reported]. Every validated run had used 32.
- DSV4.1: the b1 engine ran at T=16 buckets; b1 ITL 239 ms.

### Root cause
The runner pads each step's tokens up to `TPU_MIN_TOKEN_BUCKET` (and requests to `TPU_MIN_NUM_SEQS`). A launcher default
(512) that differed from the validated value (32) made decode do up to ~70x the useful work; at b1 even T=16 wasted work.
Confirmed in GLM by the decode roofline audit ranking bucket-512 padding suspect #1 (`dee04d14`).

### How it was attacked
- What worked: a decode-throughput roofline with a ranked suspect list (GLM docs/03); for DSV4.1, xprof/flight-recorder
  step decomposition.
- Dead ends: none specific to this item.

### Fix
- GLM: launcher default 512 -> 32 (`c00c9cff`).
- DSV4.1: serving default `MIN_TOKEN_BUCKET=1`, `TPU_MIN_NUM_SEQS=1` (fork commit): b1 ITL 239 -> 151 ms with the quality
  gate passing [reported].
- Counter-example: on Qwen3.8-27B (v4), `MIN_TOKEN_BUCKET=16` was faster (all-reduce message size; int8 at M=1 runs at half
  bandwidth) [reported]. The right bucket is model- and path-specific.

### Cost
GLM: unknown how many runs were affected before the audit.

### Generalizable rule
Performance-critical knobs must default to the validated value, and the effective value (bucket sizes, padded vs real tokens)
must be logged in run provenance. Measure the min token bucket per model and batch size instead of copying it.

### Evidence
- `glm-tpu @ c00c9cff`, `@ dee04d14`
- [private notes: tpu-inference fork]; [private notes: deepseek-v4-port]
- [private notes: Qwen3.8-27B] §2 (bucket 16 faster: all-reduce message size); [private notes: Qwen3.8-27B] line ~486 (int8 at M=1: 555 GB/s); [private notes: Qwen3.8-27B] (bucket 16 in throughput default)
- `ergo-private/notes/playbook-src/glm.md` §18; `ergo-private/notes/playbook-src/deepseek.md` §42;
  `ergo-private/notes/playbook-src/qwen.md` §D8
- Related: [020](../serving-api-engine/020-engine-defaults-silently-changed.md)
