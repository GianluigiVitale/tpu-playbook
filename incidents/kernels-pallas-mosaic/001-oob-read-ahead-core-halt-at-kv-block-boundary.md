---
id: INC-ker-2026-07-07-oob-read-ahead-core-halt
title: Core halt (E0200 RuntimeUnexpectedCoreHalt) at kv_len 512 from an out-of-bounds VMEM read-ahead in a Pallas KV-pack loop
date: 2026-07-07 / 2026-07-07
project: glm-5.x
tags: [symptom:crash, symptom:hang, layer:kernel, hw:v4-64, stack:pallas, stack:mosaic, stack:vllm, stack:tpu-inference]
status: fixed
---

# Core halt at kv_len 512 from an out-of-bounds VMEM read-ahead in a Pallas KV-pack loop

## Context
GLM-5.2-FP8 on the v4-64 pod (32 chips, 8 hosts), phase 1: vLLM LKG `a30addc7` plus a private tpu-inference fork, Ray compiled DAG, torchax, jax 0.10.1 [reported]. TP=32, GSM8K batched serving. The kernel
is MLA v2 `pack_new_kv` (writes the new decode token into the packed KV block), GLM config page_size=512, bkv_p=1,
bf16 KV. The kernel was compiled with `disable_bounds_checks=True`.
Same root-cause class recorded in the qwen cluster's mining of the fork (section D2) and in the k4 dossier.

## Symptom
```
RuntimeUnexpectedCoreHalt   (E0200)
```
Wedges "minutes into pass 2", at request-FINISH scheduler steps. Seven consecutive batched runs died; single-stream
decode (0.92 tok/s [reported]) survived. 16-request all-batched steps and 1-request runs survived the crossing.
Misleading first guesses: (1) the generate boundary (corrected by a read-only RCA: the trigger was the finish step);
(2) host binary skew between hosts, "fixed" by `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` after one clean run.

## Root cause
`pack_new_kv`'s merge loop pipelines a "next word" read one row ahead of the word being merged. On the final iteration
it reads one row past the bkv VMEM buffer (`[bkv_sz_per_kv_packing + 2, kv_packing, dim]`). It fires only when the new
token lands in the last packed word of a bkv block (kv_len an exact multiple of 512, first at 512 -> 513) AND the
sub-word alignment gives `(-offset_diff) // kv_packing == 0` (bf16: odd sequence slot in a pure-decode batch). If the
over-read row aliases the next buffer it is harmless garbage; if it is the LAST buffer of the allocation the core halts.
Confirmed by: the flight recorder pinned the faulting device program to the kv_len==512 step (the host recorder runs
one async step ahead), and replaying the crash dump's batch composition in Pallas interpret mode on CPU raised
`IndexError` on the exact OOB.

## How it was attacked
- What worked: read-only RCA reframing the trigger as the finish step (`docs/06`); flight-recorder triage (halted host
  153 steps behind); review round 7 found the OOB; CPU interpret-mode replay of the kv_lens from the crash dump.
- Dead ends: `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` was declared the fix after one clean A/B and made a launcher default
  (`5af5f256`); retracted the same day as "a Ray-dedup artifact plus composition luck". In the DeepSeek cluster the same
  flag had already made halts worse three weeks earlier (2026-06-18, [private notes: deepseek-v4-port]
  "made it WORSE -- a fatal worker-3 core halt") [reported].

## Fix
Clamp the prefetch index on the final iteration (fork commit, merged [fork commit]), with a 69-case CPU regression
suite (`tests/kernels/mla_v2_pack_new_kv_oob_test.py`, incl. kv_len 511/512/513). After the fix GSM8K n=32 ran clean at 32.9 tok/s aggregate, about 35x the single stream [reported]
(glm-tpu `6c2b1580`).

## Cost
About 1 day and several pod runs; a wrong fix shipped as a launcher default for the day [reported]. Each halt kills the
serving process.

## Generalizable rule
A core halt at an exact page/block boundary (kv_len % block == 0) is almost always an off-by-one read-ahead in a Pallas
loop. Before metal, sweep every attention/KV-update kernel in interpret mode on CPU over kv_len in {block-1, block,
block+1, 2*block-1..2*block+1, max-1, max} x odd/even slot x last batch item; interpret raises `IndexError` where the
hardware halts. One clean run after a config flip is not a root cause.

## Evidence
- [private notes: tpu-inference fork] (commit body = full mechanism), [fork commit] (merge)
- [private notes: glm-5.x] (docs/06 RCA), `@ 5af5f256` (wrong launcher default), `@ 6c2b1580` (validation)
- `ergo-private/notes/playbook-src/glm.md` §3; `notes/playbook-src/qwen.md` §D2; `notes/k4-qwen.md` §3.1;
  `notes/LESSONS.md` §8 item 30; `notes/METHODOLOGY.md` G4
- Related: [017 interpret mode vs TPU](017-pallas-interpret-mode-differs-from-tpu.md),
  [002 DMA race halt](002-emit-pipeline-input-output-dma-race-core-halt.md),
  [case study glm-5.x](../../case-studies/glm-5.x.md)
