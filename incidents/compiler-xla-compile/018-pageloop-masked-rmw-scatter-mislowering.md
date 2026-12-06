---
id: INC-xla-2026-07-10-pageloop-masked-rmw-scatter-mislowering
title: XLA:TPU v4 silently dropped sublane row-stripes when writing a donated, sharded paged cache ("pageloop")
date: 2026-07-10 / 2026-07-10 (flat scatter default; upstream report staged, not submitted)
project: glm-5.x
tags: [symptom:wrong-output, symptom:silent-failure, layer:compiler, hw:v4-64, stack:jax, stack:xla, stack:vllm, stack:tpu-inference]
status: mitigated
---

# XLA:TPU v4 silently dropped sublane row-stripes when writing a donated, sharded paged cache ("pageloop")

## Context
GLM-5.2-FP8 DSA indexer k-cache under DCP on v4-64, vLLM + tpu-inference fork, jax 0.10.1. Cache `[pages,16,32,128]`
bf16, donated, shard_map-resident. 2026-07-10/11.

## Symptom
Rows {0,1} and {8,9} of 16 in some pages were never stored, at the same coordinates on all 8 hosts. The holes kept stale
HBM, so behavior depended on what the previous engine instance left there (zeros, foreign-layout garbage, or invisible
same-layout leftovers): a per-launch lottery. Corrupted runs PASSED end-to-end needle accuracy checks.

## Root cause
The v4 lowering of a `fori_loop` per-page read-modify-write (`dynamic_index_in_dim -> where -> dynamic_update_index_in_dim`,
i.e. per-page `jnp.where` merge + full-page `dynamic_update_slice`) into the donated striped cache drops sublane
row-stripes. CPU logic exonerated (sentinel coverage 16/16, full DCP suite 28/28 incl. gate-off jaxpr identity). The same
writes as one flat 1-D scatter were byte-complete on all 12 dumped slots. Mirror image: on the dense path the plain
scatter mislowers and pageloop is the validated fix. Status on JAX 0.11.x: unknown.

## How it was attacked
- What worked: a byte-diff "scrambler" protocol (dump caches across identically configured engine instances separated
  by a different-layout scrambler run), an independent differ tool, CPU sentinel suites over all formulations x dcp, and
  run-A vs run-B in the same session.
- Dead ends: earlier DCP hypotheses ("scatter mislowering", "pageloop write fix", no-donate) during the block-granularity
  hunt were falsified for that bug; this defect later became a misleading prior for the "engine lottery" loader bug.

## Fix
Flat scatter by default behind its own env `GLM_DSA_DCP_SCATTER_IMPL` (fork commit); the DSA path no longer
inherits the dense path's scatter setting; unknown values refuse loudly. Write-coverage sentinel suite
`tests/layers/vllm/test_glm_dsa_idx_write_coverage.py` (fork commit) and a startup write probe `GLM_WRITE_PROBE`
that refuses to serve on holes. Upstream report with minimal repro staged (`docs/upstream/pageloop-v4-sublane-drop-REPORT.md`).

## Cost
~1.5 days [reported]; later ~4 days of the loader hunt went to fixes built on this prior.

## Generalizable rule
On TPU, masked partial stores into donated, sharded, tiled buffers can mislower. Write caches with one flat scatter (or
DMA), and verify write coverage byte by byte at startup; accuracy checks miss holes.

## Evidence
- [private notes: tpu-inference fork] (root-cause message)
- [private notes: glm-5.x] (at `05981732^`)
- `notes/playbook-src/glm.md` §5, §1; `notes/h2-moe-qwen.md` §3 item 2; `notes/LESSONS.md` 4.9
- Related: [019](019-headsplit-shard-map-mislowering.md), [010](010-inner-donation-and-sharding-pin-inert.md),
  `../numerics-parity/`
