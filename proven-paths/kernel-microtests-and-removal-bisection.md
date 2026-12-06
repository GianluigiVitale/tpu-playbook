---
id: PP-kernel-microtests-and-removal-bisection
title: Kernel micro-tests on one chip at per-shard shapes against fp32, all buckets swept, one process per case; root-cause core halts by removing DMAs/compute one at a time
projects: [qwen3.8-27b, glm-5.x, deepseek-v4]
tags: [layer:kernel, hw:v4, stack:pallas, stack:mosaic]
last-verified: 2026-10-03 on v4-8 (Qwen3.8-27B GDN v3 kernel, vllm-tpu 0.30.0)
---

# Kernel micro-tests and bisection by removal

## When to use
Before wiring a kernel change into a server, and whenever a kernel halts the chip (`E0200 RuntimeUnexpectedCoreHalt`)
or reads out of bounds.

## Recipe
- Micro-test harness: one chip, per-shard shapes, fp32 reference, sweep all batch buckets and boundary lengths
  ([private notes: Qwen3.8-27B]).
- After a halt the process cannot use the TPU again but a new process can: run each case in its own process with
  `timeout 400`, one result line per process (`tests/microtests/run_gdn_bisect.sh`).
- Generate variant kernels as side-by-side renamed packages, one diff each (`gdn_mkvariant.py`): `norec` (no
  recurrent-state DMA), `noconv`, `nocomp`, `waitper`, `syncout`, `buf1`. The variant that stops halting names the culprit.
- Interpret-mode boundary sweeps help for OOB indexing (GLM fork: kv_len % 512 OOB read in `pack_new_kv` halted v4 at
  kv_len == 512), but interpret mode cannot see TPU-only behaviour (unwritten output windows are garbage on TPU, zero on CPU).
- Keep declared VMEM <= ~8 MiB on v4 when an estimator is involved (tpu-inference's under-counted by 6-8 MiB).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| GDN v3 core halt root-caused | in hours: DMA write-after-read race in the emit_pipeline (aliased in/out) | reported | 2026-10-03 | [private notes: Qwen3.8-27B] |
| Micro-test pass rate before wiring | 76/77 plus upstream tests | reported | 2026-10-03 | `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 9 |

## Pitfalls
- GDN decode tile >= 2 on stock v4 halts until the split-window fix; never use GDN tile 128 (PER_SEQ VMEM OOM).
- GDN v3 `CompileTimeScopedVmemOom` on v4 (11.44 MiB needed vs 11.20 MiB allowed).
- Batched-serving halts were first blamed on host binary skew ([dead end](../dead-ends/share-binary-between-hosts-as-halt-fix.md)).

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incidents B3, B4; "Proven paths" 9, 10
- `ergo-private/notes/k4-qwen.md` §1d item 1; `ergo-private/notes/playbook-src/glm.md` incidents 3, 33
