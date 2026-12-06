---
id: PP-sharded-cpu-oracle-merge-from-run-tree
title: Sharded CPU fp32 oracle on idle pod hosts (split by sequence, provenance-checked merge from the run's own pinned source tree)
projects: [amazon-ergo]
tags: [layer:evaluation, layer:infra, hw:v4-64, hw:cpu, stack:jax]
last-verified: 2026-12-04 on YOUR_TPU_NAME host CPUs (torch 2.15.0 CPU), Ergo 1.1T real weights
---

# Sharded CPU oracle, merged from the run's own tree

## When to use
A real-weight fp32 CPU oracle (layer-streamed, [hf-fp32-oracle-score-every-token](hf-fp32-oracle-score-every-token.md))
is the parity authority but one host takes hours (Ergo: 13 sequences, 2 h 13 min single-host). Split it over 2+ idle
hosts. Also the fallback authority when bitwise-vs-old-path cannot certify a change
([num-022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md)).

## Recipe
- The TPU run defers the oracle (`decode_parity` INVALID-pending-oracle by design) and writes `oracle_todo.json`.
- Split **by sequence**, not by layer: each job is an independent forward; shared weight reads/dequant do not change
  the values. Each shard runs `scripts/oracle_precompute.py --shard k/n --shard-upload <gcs prefix>` in its own tmux on an idle host (RAM watchdog,
  exit 75 = resume, exit 2 = host refused), records its **provenance** (torch/numpy versions, threads, CPU capability,
  math env vars cleared with `env -i`, CPU flags hash, oracle code sha) and **uploads** its entries + manifest.
- Merge (no oracle math, seconds + logits download) on the host with the gate JSONs, **using the run's own pinned
  source tree** `/dev/shm/ergo/src/<commit12>` (not `src/current`): the verdict records `contract_sha` of the gates
  doc, and a merge from a newer staged tree is INVALID.
- The merge refuses on another todo/plan/params, different provenance, sha mismatch vs manifest, the same sequence with
  different bits in two shards, a missing or incomplete shard.
- Once, before relying on it: real-weight cross-check, sharded vs single-host entries bitwise.
- Clean tmpfs (`/dev/shm/ergo/oracle-shards/*`) after the verdict is copied off (tmpfs is host RAM).

## Numbers
| metric | value | label | hardware / date | evidence |
|---|---|---|---|---|
| real-weight cross-check | 13/13 entries bitwise equal to the single-host seal (2 shards, w6 + w5) | measured | v4-64 hosts, 2026-12-03/04 | `notes/r1-tpu-results.md` "Sharded CPU oracle real-weight cross-check" |
| single-host seal | 13 sequences, 2 h 13 min (111-128 s/layer) | measured | 2026-12-03 | `docs/ORACLE-SHARDING.md` "Expected time" |
| 2-shard estimate | ~70-80 min (4 shards ~45-55 min) | estimate | | same |
| seals done sharded (w0 + w6) | rsB (rs1 placement), ho24 (held-out L4, decode_parity PASS), hop (production certification PASS), bko (mid buckets b 2/5/8, PASS 886/886) | measured | 2026-12-04 | rsB-20261203-215727, ho24-20261203-224633, hop-20261204-110505, bko-20261204-204850 |

## Pitfalls
- rsB: the first merge, run from the newer staged tree, was INVALID only on `contract_sha` bf53a97 != 9f7d7e5; the
  re-merge from the run's own tree (60ed93c) sealed PASS. Pin the merge to `/dev/shm/ergo/src/<run commit12>`.
- BLAS blocking depends on M and thread count: identical `--torch-threads`, `--job-threads`, `--store-f32` on every
  shard ([num-006](../incidents/numerics-parity/006-cpu-reference-is-not-a-tpu-bitwise-oracle.md)).
- An INVALID verdict is re-run once, never read.
- Use it as the judge when a TPU-judged parity (re-prefill / score program) fails identically across variants: the
  TPU judge cannot say which side is wrong; certify on held-out prompts (Ergo `bucket_oracle`, GATES v2.12,
  [num-023](../incidents/numerics-parity/023-tpu-judge-failed-identically-across-flag-variants.md)).

## Evidence
- `ergo-tpu-v4-64/docs/ORACLE-SHARDING.md` §"What is split", §"Commands", §"Expected time" @ d77cd83
- `ergo-private/notes/r1-tpu-results.md` rows rsB seal, ho24, oracle cross-check, hop;
  `notes/mxfp8-rs1-handover.md` "RESULT hop" (src `/dev/shm/ergo/src/d7d67c44309c`)
- Tool: [TOOL-ergo-parity](../toolbox/parity-gates.md#tool-ergo-parity-ergo-oracle-stream-oracle-and-tpu-gate-scripts-production)
