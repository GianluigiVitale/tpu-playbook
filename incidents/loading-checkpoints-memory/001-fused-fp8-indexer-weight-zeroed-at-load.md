---
id: INC-load-2026-07-17-fused-fp8-indexer-weight-zeroed-at-load
title: Some engine launches miss long-context needles with every instrument clean ("engine lottery"); a fused FP8-dequantized weight arrived half zero
date: 2026-07-12 (first gate killed; hunt 2026-07-17) / 2026-07-25 (sparse 128K gate closed behind repair + refusal)
project: glm-5.x
tags: [symptom:wrong-output, symptom:nan, symptom:silent-failure, layer:loader, layer:storage, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: mitigated
---

# Some engine launches miss long-context needles with every instrument clean ("engine lottery"); a fused FP8-dequantized weight arrived half zero

## Context
GLM-5.2-FP8 on v4-64 (8 hosts x 4 chips), vLLM + tpu-inference fork (torchax path), jax 0.10.1 / libtpu 0.0.41.
Weights streamed from GCS with the Run:ai streamer (ranged reads), sparse-DSA 128K passkey gates (n=77).
Load path: streamer -> CPU torch tensors -> fused load + fp8->bf16 dequant of the DSA indexer `wk` (`[128,6144]` fp8 +
`[32,6144]` bf16 `weights_proj` -> one `[160,6144]` bf16 leaf, vLLM `_try_load_fp8_indexer_wk`, `deepseek_v2.py:746-791`)
-> t2j -> async H2D -> derived tensors at init.

## Symptom
Per launch, not per run: most engines healthy, some missed needles past 2048 tokens. Degradation scaled with the number
of poisoned hosts: crisp answer -> haystack filler -> near-miss digits (`'7657'` vs `'797567'`) -> babble. Two n=77
gates died: gate2 (2026-07-12/13, 0/11 after 22/22) and gate3 (2026-07-18, dead at 33/35) [reported].
Two flavors:
```
w-0 layer=0 wk NaN:640 Inf:640          # NaN flavor, counts multiples of 128 (caught by init scans)
fused [160,6144] wk_weights_proj leaf sum 48387836 vs truth 239851472   # finite flavor: dequantized-wk half all zeros
```
Misleading first guess: a kernel/read-path defect like the sibling "pageloop" XLA lowering bug. The first 2048 positions
use a dense fallback, so the 5K health probe was blind to it.

## Root cause
Corrupt bytes for ~2-3 random leaves per launch [reported], fixed for the life of that engine. Phase J localized the
window: a dequant-time zero check saw GOOD values on launches whose device state was later corrupt, so the zeroing
happens after dequant, in the fused leaf's CPU storage, before/at t2j. Leading candidate (NOT confirmed): the loader's
CPU-storage free machinery (`resize_(0)` class) releasing the buffered leaf out of order, the same "reference held
across an async boundary" family as [002](002-t2j-zero-copy-alias-freed-before-h2d.md).
Confirmed by: entry-layer bisection on banked dumps + full-state hash of a sick/healthy pair (layer-10 diff), then
offline ground truth from the GCS safetensors (bit-exact fp8 dequant replication) proving the zero fill.
Note: `playbook-src/glm.md` §1 calls glm-tpu `3575fbbb` "the clone fix"; the post-mortem §3 Phase J records that clone
as a null (the runai iterator already yields `tensor.clone()`).

## How it was attacked
- What worked: a scrambled per-draw discriminator (`probe_lottery.sh`) proved the lottery was real; init NaN scans
  (`GLM_LOAD_NAN_CHECK`, CPU-side `GLM_CPU_LOAD_NAN_CHECK` as a before/after-H2D stage splitter) caught the NaN flavor;
  full final-state hash (loaded AND derived leaves) across a sick/healthy pair; offline ground-truth sums.
- Dead ends: ~4 days on two read-path fixes built on the pageloop prior (onehot scorer gather, un-donating the indexer
  cache: 1930 and 2030 divergent keys vs 1925 baseline); the buffering `.clone()`; gcsfuse as the load path (~10x too
  slow, engine init timed out, see [013](013-gcsfuse-model-load-unusably-slow.md)); a naive majority-vote golden manifest
  (the bootstrap engine itself carried the corrupt value).

## Fix
Defense order repair -> refuse -> relaunch:
- `GLM_STATE_HASH_REF`: uint32 per-leaf sum of the FINAL state (derived tensors included) vs a golden manifest; refuse to
  serve on mismatch (fork commit).
- Golden-manifest protocol: majority of 3 WRITE-mode engines + offline ground-truth override for disputed / known-victim leaves.
- PWAL-time detect-and-repair of the all-zero half from a gcsfuse mirror, `GLM_WK_OOB_DIR` (fork commit, then the
  manifest-driven `GLM_WK_OOB_GOLDEN` repair of both halves, [fork commit]).
Result: sparse 128K gate 77/77 at fork commit (glm-tpu `52504a2c`, 2026-07-25, runs 293-314). The underlying mechanism was not root-caused upstream.

## Cost
~6.3 days wall, ~100 engine launches across ~25 arms, ~230 GB-class dump campaigns, two null fix builds, ~5-day gate
slip [reported]. Post-mortem estimate: a 20-min full-state hash at gate3's death would have saved ~4 days and ~40 draws [estimate].

## Generalizable rule
When a failure is per engine instance and every dump looks clean, fingerprint the FULL final state (loaded and derived
tensors) against ground truth from the source checkpoint before building any fix. Suspect the loader before the kernel,
and checksum after the last CPU touch, not only CPU->device.

## Evidence
- `glm-tpu/docs/17-engine-lottery-postmortem.md @ 05981732^` §1, §2.1, §3 Phase I-J, §4.5, §5
- `glm-tpu @ f00f4b86` (root cause log), `@ 3575fbbb` (clone, null), `@ 52504a2c` (gate closed)
- [private notes: tpu-inference fork]
- `glm-tpu/docs/upstream/streamer-corruption-report-DRAFT.md @ 05981732^` (added `e115e03e`, removed from the tree in `05981732`; per `ergo-private/notes/playbook-src/glm.md` §1)
- [private notes: Qwen3.8-27B] §8 item 4 (advice: load from local /dev/shm + checksums)
- Related: [002](002-t2j-zero-copy-alias-freed-before-h2d.md), [006](006-load-integrity-guards-misfired.md),
  `proven-paths/fail-closed-load-integrity.md`, `case-studies/glm-5.x.md`
