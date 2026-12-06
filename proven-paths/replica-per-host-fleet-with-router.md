---
id: PP-replica-per-host-fleet-with-router
title: One independent TP=4 replica per v4-8 host plus a least-outstanding router (never span hosts with one model that fits on one)
projects: [qwen3.8-27b]
tags: [layer:serving, layer:launcher, hw:v4-64, stack:vllm, stack:tpu-inference]
last-verified: 2026-10-04 on YOUR_TPU_NAME (7 of 8 hosts), vllm-tpu 0.30.0 + q38 overlay
---

# One independent replica per host plus a router

## When to use
Throughput serving of a model that fits in one host's HBM (4 v4 chips = 128 GiB; 27B bf16 used 12.65 GiB/chip
weights). Cross-host collectives on the v4-64 pod cost ~13-56 us each warm, up to ~88 us cold ([hardware](../hardware/v4-64-pod.md)), so a model
that fits on one host should never be split across hosts. Not applicable to 700B-class MoE (GLM, DeepSeek), which need
all 32 chips.

## Recipe
- Run each host as a standalone single-host slice: `TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1
  TPU_VISIBLE_DEVICES=0,1,2,3` (otherwise libtpu waits 15 min for the other 7 hosts; see
  [single-host override](single-host-processes-on-multihost-slice.md)). Assert device count at startup.
- Router: least-outstanding-requests over the replicas (`q38/router.py`), started by `scripts/fleet.sh`.
- Record the router PID properly (`setsid ... &; $!` is not the router's PID, incident B16).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| 1 replica | ~1,850 tok/s at c64 | reported | v4-8, vllm-tpu 0.30.0, 2026-10-04 | [private notes: Qwen3.8-27B] |
| 3 replicas | 5,643 tok/s at c192, even split, 0 errors | reported | same | [private notes: Qwen3.8-27B] |
| 7 replicas | 12,921 tok/s at c448; TPOT median 32 ms; TTFT median 1.0 s; 1,654 requests split 234-238 per replica; 0 errors | reported | same | [private notes: Qwen3.8-27B] |

Scaling is linear in replicas.

## Pitfalls
- Shared pod: other users' processes may hold chips on some hosts (`rc=-6 open(/dev/accel*)`); check holders first
  ([ops/shared-pod.md](../ops/shared-pod.md)).
- Batch nondeterminism: greedy outputs at bf16 near-ties differ between batch 1 and batch N (incident B13).
- One engine crash under concurrency was never formally root-caused; most likely
  [serve-002](../incidents/serving-api-engine/002-prefix-caching-shared-gdn-state-slot.md) (shared GDN state slot) plus
  [serve-005](../incidents/serving-api-engine/005-mtp-logprobs-misaligned-rows-kill-api.md) (MTP logprobs rows), both fixed.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 2; incidents B1, B16, B19
