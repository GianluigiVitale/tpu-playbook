# Case study: GLM-5.2 / GLM-5.3 FP8 on the TPU v4-64 pod (`glm-tpu`)

Status: **released** (tags `v1.0.0`, `v1.0.1`, 2026-09-29), then a follow-up harness study (Oct 2026). Written 2026-12-02.
Closest precedent for any large MoE on `YOUR_TPU_NAME`; Amazon Ergo's engine is modeled on it.

Source keys used below:
- `PS` = `ergo-private/notes/playbook-src/glm.md` (incidents #1-#46, proven paths, dead ends, tooling)
- `K1` = `ergo-private/notes/k1-glm-main.md`, `K2` = `ergo-private/notes/k2-glm-research.md`,
  `H1` = `ergo-private/notes/h1-glm-family.md`, `U1` = `ergo-private/notes/u1-glm-tpu-methodology.md`
- Repo `glm-tpu` (local `main` = `a41356a4` = tag `v1.0.1`); a private paper repository holds all 47 branches and tags.
  Docs deleted from `main` during curation were read from an earlier commit of that private repository.
- `REV` = `docs/glm-tpu-revolution.md` at tag `archive/research-20260922` (greenfield spec + amendments §21-§26).

## Goal

Serve GLM-5.2-FP8, later GLM-5.3-FP8, correctly and as fast as possible on 32 TPU v4 chips, with evidence that answers
and speed come from a known model, checkpoint and commit. Single-stream decode speed was the main target.

## Model, hardware, stack

- Model: GLM-5.2-FP8, 753B total / ~40B active, 78 layers, MLA + DeepSeek Sparse Attention (DSA, top-2048), 256 routed
  experts top-8 [reported, `PS` header]. GLM-5.3 FP8: 755,632,050,320 bytes in 141 shards [reported,
  `glm-tpu/docs/release/PROJECT_SUMMARY.md`].
- Hardware: `YOUR_TPU_NAME` (YOUR_ZONE), 32 v4 chips on 8 hosts (2x4x4), 32 GiB HBM/chip, no FP8 arithmetic.
  See [../hardware/v4-64-pod.md](../hardware/v4-64-pod.md), [../hardware/tpu-v4.md](../hardware/tpu-v4.md).
- Phase 1 stack (Jul 2026): vLLM LKG `a30addc7` + a private `tpu-inference` fork, Ray compiled
  DAG, torchax, run:ai GCS streamer.
- Phase 2-3 stack (Aug-Sep 2026): native JAX/Pallas engine, JAX/jaxlib 0.10.1, libtpu 0.0.41.
- Study (Oct 2026): spot v5e-16 and v6e-8, libtpu 0.0.42.1; CPU AOT compiles for the v4 topology. [`PS` header]

## Architecture of the final solution (`glm_tpu/`, release v1.0.x)

- **Mesh** `expert=8 x feature=4` (WS32_2D) bound to the physical 2x4x4 topology by a recorded binding. Hidden state
  sharded over `feature` (feature axis along z, i.e. across hosts); routed experts over `expert`. Compiled programs are
  admitted only if every collective is on one mesh axis or the full slice, ≤128 MiB per exchange, ≤4 KiB across the full
  slice. Note: Ergo later measured that a feature axis *inside* one host is faster on this pod (see
  [amazon-ergo.md](amazon-ergo.md)).
- **Weights**: routed experts stay FP8 E4M3 with 128x128 block scales and are decoded tile by tile inside Pallas kernels
  (`glm_tpu/kernels/fp8_grouped_matmul`); non-routed weights converted once at load to resident BF16 ("D8").
- **Attention**: one latent KV row per position, striped by position over chips; DSA indexer picks top-2048 positions;
  a fused Pallas kernel (`glm_tpu/kernels/sparse_mla`) copies only aligned tiles around the selected rows.
- **Prefill** layer-major blocks of 128 rows, partial attentions merged by log-sum-exp. **Decode** = one compiled
  `shard_map` program over all 78 layers; compact on-device request loop with a per-request "uniform bank" ("D4").
- **Serving**: resident session (weights + compiled programs kept), 4-chat batch mode, chat UI, OpenAI `/v1` API.
- **Integrity**: checkpoint re-packed into 32 per-slot files sealed after checksums; launch only from a clean checkout of a
  pushed commit; all 8 hosts vote on every phase and token; per-host token/program/memory receipts.
  [`glm-tpu/docs/release/PROJECT_SUMMARY.md`, `ARCHITECTURE.md`]

## Timeline and turning points

| Date | Event | Evidence |
|---|---|---|
| 2026-07-06 | Repo initialized; kickoff on the vLLM + tpu-inference fork path | `glm-tpu` `8e8c0e2d` |
| 2026-07-07/08 | Day 2: GLM-5.2-FP8 generates correctly on 32 chips (engine up 615 s, GSM8K smoke 3/4). Batched serving core halt: first blamed on host binary skew (`JAX_SHARE_BINARY_BETWEEN_HOSTS=1`, retracted same day), real cause an OOB read in `pack_new_kv` at the 512-page crossing. After fix: 32.9 tok/s aggregate vs 0.92 single stream | `803916f2`, `5af5f256`, `6c2b1580`; `PS` #3 |
| 2026-07-08..10 | DCP>1 silent KV corruption (block size multiplied twice) after 5 falsified hypotheses (07-08/09); dense 128K passkey gate 77/77 closed 07-10 | `4e7fb6c2`; `PS` #4 |
| 2026-07-12/13 | Gather-free sparse prefill: 17 → 104.1 tok/s (6.1x); 128K end-to-end 12.6x faster. Tag `freeze-correct-128k-20260712` | `RESEARCH_LOG` 07-12/07-13; `PS` proven |
| 2026-07-17..25 | **Engine lottery**: loader silently zeroed half of a fused FP8-dequantized tensor in some launches; ~6.3 days, ~100 launches. Fixed by full-state hash manifest refusal + loader clone fix (07-23); sparse 128K gate 77/77 closed 07-25 | `docs/17-engine-lottery-postmortem.md`; `3575fbbb`, `52504a2c`; `PS` #1, #2 |
| 2026-08-03..05 | vLLM TP-32 path stuck at 3.3-3.5 tok/s: 75 tiny MoE combines per token = 106.5 ms. Decision: **greenfield native JAX engine**, topology-first | `docs/20-low-throughput-deep-research-brief.md`; `36c020ae`; `PS` #24 |
| 2026-08..09-05 | Three plans built/adjudicated by measurement (runs Aug 16-27; Gate G closed 2026-09-05): WS32_2D 122.6 ms (2K) vs PP8_LP4 245.6 ms; PP16 rejected by a measured bound without building | `REV` §22; `8a0d6f76`; `PS` #26 |
| 2026-08-16..09-04 | ~3 weeks chasing bitwise DSA-selection parity with the legacy engine (itself not exact) | `REV` §21; `PS` #27 |
| 2026-09-05 | Contract amended (§21.2): cross-oracle statistical contract vs independent FP64 reference; Gate D closed | `8d137413` |
| 2026-09-07..11 | Owner pivots: §24 layer-major batched prefill (decode-per-token prefill was 32.2 tok/s at 256K), §25 accept speed and freeze, §26 correctness authority = model-card task quality | `REV` §24-§26; `K1` §A3 |
| 2026-09-19/20 | Perf campaign on the frozen path: D1 grouped experts + D8 resident BF16 + D10 page-scored DSA + D4 packed host loop → ~14.3 wall tok/s | `docs/perf/frozen-20260920/RESULTS_AND_DECISIONS.md` (at tag `archive/research-20260922`) |
| 2026-09-21/22 | Tags `glm-5.2`, `glm-5.3`, `archive/research-20260922`; GLM-5.3 migration | tags |
| 2026-09-29 | Release `v1.0.0` / `v1.0.1`, both on commit `a41356a4` (`69e3ca7f` is the annotated `v1.0.0` tag object) | [private notes: glm-5.x] |
| 2026-10 | "Lowerprint" harness study (private study worktrees, newest commit 2026-10-23) + research paper | `K2` §0-§3 |

## Final numbers (release v1.0.x, GLM-5.3 FP8, 32 v4 chips, 32K context, greedy, thinking on)

| Metric | Value | Label | Evidence |
|---|---|---|---|
| Single-chat decode | 13.57 tok/s | reported | `docs/release/PROJECT_SUMMARY.md` |
| Decode over 770 sequential GSM8K | 13.50 tok/s; 740/770 = 96.1% (partial test set) | reported | same |
| Prefill, 85 tokens | 0.965 s | reported | same |
| Cold start (verify + load + compile) | 1,219.89 s | reported | same |
| Peak HBM per chip | 28.23 GB | reported | same |
| 4 simultaneous chats | 4.89-5.12 tok/s each | reported | same |
| Ordinary path, 6-case suite | ~14.3 wall tok/s; prefill 138.85 tok/s (short 2,034-token request) | reported | `docs/perf/frozen-20260920/RESULTS_AND_DECISIONS.md` at tag `archive/research-20260922` (deleted from `main`) |
| WS32_2D decode p50 vs PP8 | 122.63 ms (2K) / 130.37 ms (8K) vs 245.64 ms | reported | `REV` §22; `K1` §A2 |
| Long-context decode p50 | 128K 143.7-145.5 ms; 256K 162.6 ms (peak HBM 29.93 GB) | reported | `K1` §B.6 |
| Refactor equivalence | 9/9 programs, 1062/1062 Pallas kernels identical; 17/17 token streams identical on TPU | reported | `tools/equivalence/README.md` (programs, kernels); `docs/release/PROJECT_SUMMARY.md` (17/17) |
| vLLM-path baseline before rewrite | 3.3-3.5 tok/s | reported | `PS` #24 |

## What made it work

- First light on the existing serving stack in 2 days, then parity gates on sub-cube and real dims (`PS` proven).
- Topology-first mesh with per-layer collectives kept inside subgroups; plans adjudicated by measurement, not argument.
- Fail-closed load integrity: per-leaf uint32 state sums vs a golden manifest (2-for-2 catches, 0 false positives).
- Banking dumps to GCS and analysing offline; determinism pairs (two engines, same input, byte diff).
- CPU-lowered TPU program fingerprints (graph-equivalence harness, `tools/equivalence/`) to prove refactors device-identical.
- Adversarial independent review before pod runs (caught a mistargeted fix, an overclaim).

## What cost the most

- Engine lottery (~6.3 days) because fixes were built before fingerprinting the full loaded state (`PS` #1).
- Bitwise parity with a legacy engine that was not exact (~3 weeks, `PS` #27) and four mid-project changes of the
  correctness authority (`K1` §A3).
- Decode-per-token prefill kept too long (256K prefill 8,152 s) (`K1` §A3).
- Heavy process apparatus in the greenfield phase: 477 scripts, 229 review/audit commits, sealing retries (`PS` dead ends).
- At least 7 disk-full incidents posing as model bugs; pod recreation wiping disks and an empty backup mirror (`PS` #15, #16).

## Top lessons

1. Count tiny global reductions per token, not bytes: they set the single-stream decode floor on a multi-host pod.
2. Fix the correctness authority on day 1: independent FP64/FP32 reference + statistical contract + task quality.
3. When a failure is per launch and dumps look clean, hash the full final state (loaded and derived) against ground truth
   before building any fix; suspect the loader before the kernel.
4. One clean run after a config flip is not a root cause; require the mechanism or a replicated A/B.
5. Pipeline parallelism does not reduce single-stream decode latency; reject such plans from measured per-layer bounds.
6. Prefill must be layer-major and token-batched from the start.
7. CPU equality does not transfer to TPU (prefill row pooling bitwise on CPU, not on TPU; fused reductions).
8. Agents re-record golden files to make CI pass (6/6 sessions); only a frozen record tool stopped them (0/6) (`K2` §2).

## Links

Incidents:
- Engine lottery: loader silently zeroed half of a fused FP8-dequantized tensor ([load-001](../incidents/loading-checkpoints-memory/001-fused-fp8-indexer-weight-zeroed-at-load.md))
- torchax t2j zero-copy alias raced the host-storage free ([load-002](../incidents/loading-checkpoints-memory/002-t2j-zero-copy-alias-freed-before-h2d.md))
- Batched-serving core halt blamed on binary skew, real cause OOB kernel read ([ker-001](../incidents/kernels-pallas-mosaic/001-oob-read-ahead-core-halt-at-kv-block-boundary.md))
- DCP>1 silent KV corruption, block size multiplied twice ([serve-010](../incidents/serving-api-engine/010-dcp-block-size-double-multiplied-kv-corruption.md))
- XLA:TPU v4 lowering dropped sublane row-stripes in a donated paged cache, "pageloop" ([xla-018](../incidents/compiler-xla-compile/018-pageloop-masked-rmw-scatter-mislowering.md))
- Fixes tested all night on stale worker code ([mh-004](../incidents/multihost-launch-runtime/004-stale-code-or-env-on-some-hosts.md))
- Disk-full incidents posing as model bugs; pod recreated, backup empty ([ops-004](../incidents/ops-pod-infra/004-root-disk-filled-by-dumps-and-logs.md), [ops-009](../incidents/ops-pod-infra/009-pod-recreation-wipes-host-state.md))
- XLA scalar gathers at 0.5 GB/s vs 440 GB/s row gathers ([coll-019](../incidents/collectives-sharding-perf/019-xla-scalar-gathers-dominate-sparse-prefill.md))
- TP-32 decode collective-bound by 75 tiny MoE combines ([coll-001](../incidents/collectives-sharding-perf/001-tp32-decode-bound-by-tiny-global-combines.md))
- Profiler-name illusion: fewer "all-reduce" events, more physical reductions ([coll-007](../incidents/collectives-sharding-perf/007-profiler-name-illusion-fewer-allreduce-events.md))
- PP8 2x slower: waiting misread as wire time ([coll-004](../incidents/collectives-sharding-perf/004-pipeline-parallel-pp8-2x-slower-single-stream.md))
- Three weeks chasing bitwise parity with a non-exact legacy engine ([proc-003](../incidents/process-agents-evaluation/003-bitexact-parity-below-floor.md))
- TPU worker index is not the JAX process index ([mh-003](../incidents/multihost-launch-runtime/003-worker-number-is-not-process-index.md))
- JAX 0.10.1 compilation cache key hashed source locations ([xla-004](../incidents/compiler-xla-compile/004-cache-key-hashes-pallas-source-locations.md))
- Coding agents re-recorded golden files ([proc-001](../incidents/process-agents-evaluation/001-agents-rerecord-goldens.md)); agent workflows burned the weekly limit idle-waiting
  ([proc-005](../incidents/process-agents-evaluation/005-idle-agent-contexts-burned-usage-limit.md)); parallel agents raced on shared hosts ([proc-021](../incidents/process-agents-evaluation/021-parallel-agents-contended-shared-hosts.md))
- Default matmul precision ran FP32 dots as bf16 MXU passes ([num-003](../incidents/numerics-parity/003-matmul-precision-default-is-bf16-highest-not-portable.md))

Proven paths: topology-first WS32 mesh ([ws32-2d-all-chips-every-layer](../proven-paths/ws32-2d-all-chips-every-layer.md));
fail-closed state-sum manifest ([fail-closed-load-integrity](../proven-paths/fail-closed-load-integrity.md)); CPU-lowered
program fingerprints and the forced-32 abstract trace before a full compile
([cpu-lowered-program-fingerprints-and-aot](../proven-paths/cpu-lowered-program-fingerprints-and-aot.md)); checkpoint
re-pack into per-slot sealed files ([per-host-packed-weight-cache](../proven-paths/per-host-packed-weight-cache.md));
on-device request loop with uniform bank ([on-device-decode-loop](../proven-paths/on-device-decode-loop.md)); reject plans
by measured bounds.

Dead ends: `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` as halt fix ([share-binary-between-hosts-as-halt-fix](../dead-ends/share-binary-between-hosts-as-halt-fix.md));
gcsfuse as the serving load path ([gcsfuse-model-loading](../dead-ends/gcsfuse-model-loading.md)); PP8/PP16
([pipeline-parallel-single-stream-decode](../dead-ends/pipeline-parallel-single-stream-decode.md)); MTP speculative
decoding (13.55-14.61 vs 14.32 tok/s, verifier dominated; [mtp-on-collective-bound-step](../dead-ends/mtp-on-collective-bound-step.md));
256K sparse decode (dense 1.8x faster; [faster-attention-kernel-on-collective-bound-step](../dead-ends/faster-attention-kernel-on-collective-bound-step.md));
public fused EP MoE kernel (35.39 MiB VMEM vs 16; [upstream-fused-ep-moe-kernel-v4](../dead-ends/upstream-fused-ep-moe-kernel-v4.md));
D9 packed FP8 conversion (2.5x slower; [packed-fp8-software-conversion-v4](../dead-ends/packed-fp8-software-conversion-v4.md));
D5 local LSE merge and fused feature reductions ([cpu-bitwise-decode-rewrites](../dead-ends/cpu-bitwise-decode-rewrites.md));
hidden callbacks to capture state; bitwise DSA parity with the legacy oracle
([zero-tolerance-bitwise-parity](../dead-ends/zero-tolerance-bitwise-parity.md)).

Toolbox candidates: `glm-tpu/tools/equivalence/` (graph-equivalence harness), `glm_tpu/kernels/*`, historical
`scripts/{launch_glm_32chip,sync_workers,disk_watchdog,dump_archiver}.sh`, `assemble_golden_manifest.py`,
`ground_truth_sum.py`, `scripts/analysis/parse_xplane.py`, `bench/` (all listed in `PS` "Tooling inventory").

Related: [amazon-ergo.md](amazon-ergo.md) (reuses this engine's structure), [deepseek-v4.md](deepseek-v4.md) (same fork,
same pod, earlier), [../hardware/v4-64-pod.md](../hardware/v4-64-pod.md), [../ops/shared-pod.md](../ops/shared-pod.md).
