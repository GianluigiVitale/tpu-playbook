# Case study: Amazon Ergo (MXFP4, 1.1T / 55B active MoE) on a TPU v4-64 pod

Status at release (2026-12-05): **full model serving on the 32-chip pod, certified against an fp32 CPU oracle**.
Production plain decode (rs1 expert placement + decode glue bundle + rope_roll) b1 18.5 ms (~54 tok/s), b16
46.34 ms (~345 tok/s), decode_parity PASS vs the sharded CPU oracle on held-out prompts. DSpark speculative decode
K5 b1: 101.8 tok/s at 2k (1.99x), 78.4 at 32k (1.57x) [measured, specrrb-20261204]. Serving acceptance (L5 v2): smoke 3/3 PASS and the CPU-oracle judge of every
batched serving output PASS 869/869, 0 BAD; 2-lane speculative serving GO. A soak attempt failed only its sanity check
(greedy outputs looping on a correct answer); the follow-up mechanism test passed 768/768 and a revised soak rule was
pre-registered. Limits at release: that re-registered soak (v3 / v3-Q) was not run, so long-run serving stability
is unmeasured; with 16 concurrent requests the default config pauses a stream for up to 12.4-13.6 s (LC3 v3), while
the opt-in arm Q config (prompt prefill interleaved with decode steps) keeps the longest pause at 0.61 s with
1599/1599 oracle rows correct (GO, but not the default until a soak passes). The engine is published as
`ergo-tpu-v4-64`.

Source keys (`ergo-tpu-v4-64/` = the public engine repo; `ergo-private/` = the port's working notes, not public):
- `BRIEF` = `ergo-private/BRIEF.md` (authoritative decisions and hard rules)
- `DESIGN` = `ergo-tpu-v4-64/docs/DESIGN.md` (v2 build contract; §0 layout, §3.4 HBM budget, §4 collective plan,
  §9 test/bring-up/perf ladders, §11 review log); `MODULES` = `ergo-private/docs/MODULES.md`
- `M1` = `ergo-private/notes/m1-collectives-measured.md`; integration notes `ergo-private/docs/integration-notes/{A,C,D,E,G}.md`
- Lessons and methodology inherited from all other case studies: `ergo-private/notes/LESSONS.md`,
  `ergo-private/notes/METHODOLOGY.md`, numerics `notes/u3-ergo-reference-math.md`, `notes/u6-critic.md`

## Goal

Run Amazon Ergo (HF `Amazon-FMR/Ergo`, MXFP4) as fast as possible on a v4-64 pod, with a reproducible repo of code, commands
and results. [`BRIEF`]

## Model, hardware, stack

- Model: 64 layers, hidden 8192, 64 q / 8 kv heads x 128, 256 experts top-8, ReLU² non-gated FFNs, layer 0 dense (32768),
  48 local layers (window 512, interleaved RoPE) + 16 global NoPE layers (`(i+1)%4==0`), vocab 262144. [`DESIGN` header]
- Hardware: 32 v4 chips, 8 hosts, ~33.0e9 B usable HBM/chip, 16 MiB VMEM/core, no fp8/fp4 MXU.
  See [../hardware/v4-64-pod.md](../hardware/v4-64-pod.md).
- Stack: native JAX + Pallas engine `ergo_tpu`, Python 3.12, jax/jaxlib 0.11.2, libtpu 0.0.48.1 (M1 runs). Pod runtime
  root `/dev/shm/ergo/` (root disks full; w7 0 B). Weights streamed from `gs://YOUR_BUCKET/models/Ergo-mxfp4/`
  (65 shards, sha-verified) by ranged reads, each host reading only what its 4 chips need.

## Architecture

- **Path A**: native JAX/Pallas multi-host engine modeled on `glm-tpu` ([glm-5.x.md](glm-5.x.md)); tpu-inference / tokamax /
  an earlier project's `gmm_fp4` used as kernel sources only. [`BRIEF`]
- **One model instance on all 32 chips**, mesh `(expert=8, feature=4)` built from device coordinates with the **measured**
  mapping: feature axis = the 4 chips inside one host, expert axis = across hosts (each host owns one contiguous expert
  group → host-local weight reads). Mesh shape is a config knob (`(4,8)`, `(32,1)`). [`M1` M1b; `DESIGN` §0, §3.1]
- **Layout R-K** for decode: fp32 residual replicated on all 32 chips; experts split by expert row and K-split over the
  feature axis so the whole expert FFN chain is chip-local → **2 all-32 psums per MoE layer** (vs ≥9 single-axis
  collectives for glm-tpu's feature-sharded residual). Prefill uses a token-sharded residual. [`DESIGN` §0, §4]
- Routed experts stay **MXFP4 in HBM** (uint8 nibbles + E8M0 scales), decoded in-kernel to bf16 (`mxfp4_group_matmul`,
  integer-bit decode from `gmm_fp4`, exact for Ergo's scale bytes 99..126). [`BRIEF`; `DESIGN` §5.1]
- Decode token loop **on device** (`lax.while_loop` with sampling + stop detection), decode lane buckets `(1,16)`.
- HBM budget per chip: weights 20.55 GB, total 26.56 GB at B=16, S_max=32768 → 6.44 GB headroom (≥4 GB rule)
  [estimate, `DESIGN` §3.4].
- Observability from day one: per-host JSON logs, run receipts, `memory_analysis()` per program, HLO collective admission,
  all-host token agreement, `/metrics`. [`BRIEF`]
- Module groups: A reference + synthetic checkpoint, B model forward, C MXFP4 kernel, D attention kernels, E loader,
  F runtime/launcher, G serving/API. [`MODULES`]

## Timeline and turning points

| Date | Event | Evidence |
|---|---|---|
| 2026-12-02 | Knowledge sweep of all prior repos → `notes/LESSONS.md`, `METHODOLOGY.md`, dossiers k1-k7, h1-h3, u1-u6 | `notes/` |
| 2026-12-02 | **M1**: single collectives on the pod (jax 0.11.2, libtpu 0.0.48.1): small-payload ~30-45 µs on one axis, ~65-85 µs over 32 chips, ~3x the 13 µs previously assumed | `M1` |
| 2026-12-02 | **M1b**: mesh mapping comparison → feature axis intra-host (feature psum 13.1 µs, expert 23.0 µs, all-32 55.5 µs at 4 KiB). Decision recorded in `BRIEF` | `M1` §M1b |
| 2026-12-02 | `jax.process_index()` ≠ worker number (w0 reported 3); coordinator auto-detect failed (`DEADLINE_EXCEEDED`); explicit `coordinator_address`, `num_processes=8`, `process_id=<worker>` works | `M1` takeaways |
| 2026-12-02 | DESIGN v1 → v2 after a performance critic and a correctness critic: K-split down projection (4 → 2 collectives per decode MoE layer); mesh mapping fixed to intra-host feature (v1 had copied glm-tpu's mapping); `rnd()` rounding points via `reduce_precision`; strict-thinking mask derived by the engine | `DESIGN` §11 |
| 2026-12-02 | CPU build of groups A, C, D, E, G with integration notes (e.g. TINY router near-ties make p90 < 0.1 nats unattainable on TINY; scatter `mode=drop` instead of DUS for prefill writes; TPU lowering from CPU works with an abstract TPU v4 device) | `docs/integration-notes/*.md` |
| 2026-12-02 | R1 bring-up on TPU: single-host env pin re-confirmed, runner exit code bug, MXFP4 gate criterion replaced, convert-pair folding, orientation heuristic wrong | [mh 001](../incidents/multihost-launch-runtime/001-single-host-on-slice-init-hang.md), [mh 018](../incidents/multihost-launch-runtime/018-remote-command-strings-fail-at-launch.md), [num 018](../incidents/numerics-parity/018-mxfp4-kernel-gate-one-bf16-ulp-vs-xla-is-wrong-on-tpu.md), [xla 007](../incidents/compiler-xla-compile/007-excess-precision-drops-astype-rounding.md), [num 019](../incidents/numerics-parity/019-weight-orientation-heuristic-voted-wrong.md) |
| 2026-12-03 | L3 full model: KV reset OOM, undonated check_replicas copy, load 651 s vs 80 s (fixed 2026-12-03 by the LD1 loader knobs: 81 s per rank, diag2-20261203-222302), compile cold 380 s -> warm 45 s; workflow agents with huge inline prompts stalled | [load 025](../incidents/loading-checkpoints-memory/025-executor-reset-allocates-new-kv-before-freeing-old.md), [load 020](../incidents/loading-checkpoints-memory/020-xla-copies-undonated-or-shared-state-compile-oom.md), [load 026](../incidents/loading-checkpoints-memory/026-full-model-load-8x-slower-than-estimate.md), [proc 035](../incidents/process-agents-evaluation/035-workflow-agents-with-huge-inline-prompts-never-completed.md) |
| 2026-12-03 | MXFP8 fused MoE epilogue (b1 -5.9 %, b16 -6.8 %); DSpark spec decode 2.02x at 2k; uncalibrated same-text bar failed a correct spec run; stopped chain child kept launching | [PP mxfp8 epilogue](../proven-paths/mxfp8-fused-moe-epilogue.md), [PP DSpark](../proven-paths/draft-model-spec-decode-collective-bound-moe-v4.md), [num 021](../incidents/numerics-parity/021-uncalibrated-same-text-excusal-bar-failed-a-correct-spec-run.md), [proc 036](../incidents/process-agents-evaluation/036-stopped-chain-child-kept-launching-collided-runs.md) |
| 2026-12-04 | rs1 expert placement sealed vs sharded CPU oracle (b16 52.43 -> 50.80 ms); hot-expert replicas NO-GO; held-out L4 seal ho24 PASS | rsB, rsC, ho24; [DE hot-expert](../dead-ends/hot-expert-replicas-at-b16-after-placement.md), [PP sharded oracle](../proven-paths/sharded-cpu-oracle-merge-from-run-tree.md) |
| 2026-12-04 | Decode glue bundle GO on the third run (b1 -9.4 %, b16 -8.5 %; two earlier runs FAILED quality bars only and were not read as GO) | glue3np; [PP glue bundle](../proven-paths/decode-glue-bundle-qdq-rowgather-onesort-slots.md) |
| 2026-12-04 | glue2 NO-GO: router one-hot not bitwise at b16; rope_roll alone GO (b6 -0.57, b16 -0.79 ms), spec-path parity rr2/rr3 PASS -> default ON in spec launches too | glue2, vprr/vpro, rr1-rr3; [DE router one-hot](../dead-ends/router-onehot-select-at-b16.md), [PP rope_roll](../proven-paths/lane-table-rope-roll.md) |
| 2026-12-04 | Spec-path parity FAIL (b16 plain decode under rs1) -> SPEC_BUNDLE_PIN; bisect: input kernel x row gather under rs1 only; probe hid the divergence; production certified vs oracle instead (hop PASS) | svp, bs*, mxp2/mxpid2, hop; [num 022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md), [load 027](../incidents/loading-checkpoints-memory/027-probe-program-refused-by-activation-admission-reserve.md) |
| 2026-12-04 | `collect` into the repo dirtied the tree; clean-tree guard refused launch retries | [mh 021](../incidents/multihost-launch-runtime/021-collect-into-repo-dirtied-tree-blocked-launches.md) |
| 2026-12-04 | CPU test suite moved to the pod hosts (15-47 min vs > 90 min on a workstation); 5 concurrent runs on w5 took 270 GB and blocked launches -> one capped run per host | [ops 030](../incidents/ops-pod-infra/030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md) |
| 2026-12-04 | SPEC_BUNDLE_PIN lifted after hop oracle PASS + spec-only variant parity PASS (svo / svos) | [private notes] |
| 2026-12-04 | Mid buckets b 2/5/8: TPU-judged bucket_parity FAIL (bad 4 > 3) identical on production / bundle off / rope_roll off -> CPU-oracle certification (bucket_oracle) pre-registered; serve-buckets / serve-spec-2lane NOT GO | bkt2, bkt2o, bkt2r; [num 023](../incidents/numerics-parity/023-tpu-judge-failed-identically-across-flag-variants.md) |
| 2026-12-04 | 2-lane spec speed 2k/b2 INVALID twice (ml2, ml2r): prompt rotation too deep, not the strict-thinking mask; ml2p (4 prompts + retry_detail) pre-registered | [proc 037](../incidents/process-agents-evaluation/037-multilane-speed-harness-rotation-too-deep-exhausted-retries.md) |
| 2026-12-04 | KV1 local_ring_k_lhs NO-GO: bitwise, b1 -0.99 %, but census 186 = 186 (lane-gather transposes, not the dot); kv_take_fast still not bitwise at b16 | kv1l, kvt2; [xla 027](../incidents/compiler-xla-compile/027-copy-census-misattributed-layout-fix-missed.md) |
| 2026-12-04 | Chain scripts: 40 retries of a deterministic config error; header copied by line number broke -> fail fast, shared header | [proc 038](../incidents/process-agents-evaluation/038-chain-retry-on-any-failure-and-line-number-header-copy.md) |
| 2026-12-04 | bko: mid buckets b 2/5/8 certified vs the sharded CPU oracle, PASS 886/886 (pooled BAD 0 <= 2, control fails 14/14) -> serve-buckets / serve-spec-2lane GO (correctness) | bko; [num 023](../incidents/numerics-parity/023-tpu-judge-failed-identically-across-flag-variants.md) |
| 2026-12-05 | 2-lane speculative serving GO (ml2p + fresh-startup rerun); single-chat ceiling analysis: ~200 tok/s not reachable with spec/MTP on this pod; n-gram and width-2 tree drafting NO-GO at measured verify cost | [private notes] |
| 2026-12-05 | L5 v2 serving acceptance GO: smoke 3/3, CPU-oracle judge of every batched serving output 869/869 PASS, control 49/49 | [private notes] |
| 2026-12-05 | L5-4 soak attempt 1 FAIL on the sanity check only (5 greedy outputs loop a correct Q/A pair); mechanism test PASS 768/768 (flagged loops are greedy model behaviour); soak v3 rule pre-registered | [private notes] |
| 2026-12-05 | LC3 v3 (16 concurrent streams): default config max stream pause 12.4-13.6 s; arm Q (prefill interleave + call-length table) 0.61 s, oracle 1599/1599, GO but not the default; soak v3 / v3-Q not run, so long-run stability unmeasured at release | `ergo-tpu-v4-64/README.md` "Limitations and status" |

## Numbers

| Metric | Value | Label | Evidence |
|---|---|---|---|
| psum all-32, 4 KiB | 55.5 µs (M1b warm) / 63.0 µs (M1 cold) | measured | `M1` |
| psum feature (intra-host), 4 KiB | 13.1 µs | measured | `M1` M1b |
| psum expert (across 8 hosts), 4 KiB | 23.0 µs | measured | `M1` M1b |
| all_gather all-32, 1 MiB | 853 µs | measured | `M1` |
| Collectives per decode step | ~130 (63 x 2 + 4) ≈ 9-11 ms at b=1 | estimate | `DESIGN` §4.1 |
| Per-token decode | ~20-22 ms → ~45-50 tok/s at b=1; ~270 tok/s total at b=16 | estimate | `DESIGN` §4.1 |
| Loader plan | 94.3 GB/host (experts 71.87 GB, amplification 1.18) | estimate | integration-notes/E.md |
| HBM per chip | 26.56 GB of 33.0e9 usable | estimate | `DESIGN` §3.4 |
| Collectives per decode step (census) | 138 all-reduce/32 + 2 all-gather/32 | measured | W4 l3b1-20261203-053742 |
| Serve startup HBM per chip | 27.64e9 B (limit 29.0e9) | measured | L5 / ml2p serve startup |
| Plain decode, rs1 + bundle (before rope_roll) | b1 18.53 ms = 54.0 tok/s; b16 47.32 ms = 338 tok/s | measured | glue2-20261204-050115 arms v0/v1 |
| Production plain decode (rs1 + bundle + rope_roll) | b1 18.51-18.55 ms = ~54 tok/s; b16 46.34 ms = ~345 tok/s | measured | rr1-20261204-074857 |
| Glue bundle | b1 20.90 -> 18.93, b16 52.69 -> 48.23 ms | measured | glue3np-20261204-015533 |
| rope_roll | b6 -0.57 ms, b16 -0.79 ms, b1 flat | measured | rr1-20261204-074857 |
| DSpark K5 b1, production defaults (bundle + rope_roll) | 101.8 tok/s at 2k (1.99x), 78.4 at 32k (1.57x) | measured | specrrb-20261204 |
| DSpark history (prefix_rule v2, before rope_roll) | 98.9 / 76.4 tok/s (bundle); 92.8 / 72.0 (pinned old path) | measured | specv2 / specv2old-20261204 |

Acceptance: initially (`BRIEF`) tiny configs ~exact and real-model p90 |logprob diff| < 0.1 vs the fp32 oracle on
dequantized MXFP4. That rule was replaced by floor-relative gates in `ergo-tpu-v4-64/docs/GATES.md` (p90 bar
max(0.1, 1.5 F), top-1 agree-or-near-tie >= 0.83, no decode mismatch with oracle gap >= 3.8 nat), plus CPU-oracle
certification for production changes.

## Decisions taken from earlier case studies (and where they came from)

- Native engine on all 32 chips, topology-first mesh, count collectives per token → GLM ([glm-5.x.md](glm-5.x.md)).
- MXFP4 kept packed, in-kernel decode, memory headroom rule, collective floor first → DeepSeek-V4.1
  ([deepseek-v4.1.md](deepseek-v4.1.md)).
- Whole-model parity through the production loader; one real layer per layer role; per-rank sizing → DeepSeek-V4
  ([deepseek-v4.md](deepseek-v4.md)).
- First light early, acceptance tests declared up front, near-tie rules, no bitwise chase below the floor →
  Qwen3.8-27B vs qwen-flash-v6e ([qwen3.8-27b.md](qwen3.8-27b.md), [qwen-flash-v6e.md](qwen-flash-v6e.md)).
- f32 row sums and transcendentals as the likely oracle-mismatch source; megacore ON for v4 microbenches → mxu-numerics
  ([mxu-numerics.md](mxu-numerics.md)).
- Pod rules (no reboot, bucket guard, per-host RAM budget, `/dev/shm` rebuildable, co-tenant preflight) → ops history
  ([../ops/shared-pod.md](../ops/shared-pod.md), [../AGENTS.md](../AGENTS.md#hard-rules)).

## Risks noted at design time (to watch in the ladder)

- Collective latency dominates the decode budget; M1 numbers varied ~2x between cold and warm runs; re-measure (L0b).
- Router load balance across expert rows at b=1 (busiest row 2.56 experts on average, p95 4, under a uniform-routing
  simulation; real routing may be correlated) [estimate, `DESIGN` §4.1].
- fp4 decode speed at b≥8 (~4.3x above its HBM floor in the DSV4.1 kernel) [reported, `DESIGN` §4.1].
- Full 1,048,576 context does not fit at B=1 (9.14 GB of KV); paged global cache is a follow-up.
- Thinking-model eval cost: at ~20 tok/s a 32K-token trace is ~27 min per item (GLM precedent: `ergo-private/notes/k1-glm-main.md` §B.8) [estimate].
  Outcome: measured ~54 tok/s plain and ~100 tok/s with DSpark at b1, so a 32K trace takes about 5-10 min.

## Lessons

1. Measure the pod's collectives and mesh mapping before freezing the layout: with the inherited glm-tpu mapping the
   expert-axis psum was 38.4 vs 23.0 µs and the feature-axis psum 15.2 vs 13.1 µs (4 KiB) compared with an intra-host
   feature axis; all-32 was about equal (52.6 vs 55.5 µs) (M1b, measured). The intra-host mapping also gives each host
   one contiguous expert group. (The "~2x" in `M1` is the cold-vs-warm run difference, not the mapping difference.)
2. `jax.process_index()` is not the worker number on this pod; bind rank explicitly, derive device facts from coordinates.
3. Design reviews by a separate performance critic and correctness critic changed the core layout before any code ran.
4. Bitwise-vs-old-path equivalence of a kernel swap held under identity placement and at b1 but not at b16 under the
   production placement; certify against the oracle when that happens, and run a control arm before reading a probe
   (probe outputs changed compilation and hid the effect) ([num 022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md)).
5. Adopt a variant per code path: plain-decode parity did not cover the spec path; spec launches pin new kernels off
   until a pre-registered spec-path parity passes, and a FAIL stands (DR#1)
   ([pre-registration](../proven-paths/pre-registration-and-numbers-ledger.md)).
6. Small glue levers pay as a bundle (-8 to -9 % per step) even on a collective-bound step; test flags one at a time
   when a combined variant fails parity (glue2 -> router one-hot dropped, rope_roll kept).
7. When a TPU-judged parity fails identically across variants, the variants are not the cause; certify against the CPU
   oracle, with the branch rules written before the diagnostic ([num 023](../incidents/numerics-parity/023-tpu-judge-failed-identically-across-flag-variants.md)).
8. Attribute HLO copies (computation, fusion, op_name, producer, consumer) before designing a layout fix
   ([xla 027](../incidents/compiler-xla-compile/027-copy-census-misattributed-layout-fix-missed.md)); with deterministic
   runs, diff failure records digit by digit to test a fix hypothesis ([proc 037](../incidents/process-agents-evaluation/037-multilane-speed-harness-rotation-too-deep-exhausted-retries.md)).

## Links

Incidents that mattered most for this port: TPU worker number is not the JAX process index
([mh-003](../incidents/multihost-launch-runtime/003-worker-number-is-not-process-index.md)); multi-host coordinator
`DEADLINE_EXCEEDED` ([mh-002](../incidents/multihost-launch-runtime/002-distributed-init-needs-explicit-args.md),
[mh-001](../incidents/multihost-launch-runtime/001-single-host-on-slice-init-hang.md)); host RAM runaway freezing a worker
([ops-001](../incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md)); live compiles during serving
([xla-001](../incidents/compiler-xla-compile/001-serving-live-compile-launch-id-halt.md)); Pallas wrong values for some
256-wide tiles on v4 ([ker-004](../incidents/kernels-pallas-mosaic/004-v4-pallas-wrong-results-256-wide-tiles.md)); DCN
latency floor ([coll-002](../incidents/collectives-sharding-perf/002-dcn-psum-latency-floor-caps-decode.md)).

Toolbox in this project: `ergo-tpu-v4-64/scripts/tpu/*.py` (gates and benches: `ici_bench.py` (collective
microbench), `gate_mxfp4.py`, `gate_attention.py`, `layer_parity.py`, `decode_parity.py`, `load_check.py`,
`replica_gate.py`, `serve_smoke.py`, ...); `ergo-tpu-v4-64/tests/fixtures/third_party/gmm_fp4.py` (reference copy of
the author's `gmm_fp4` kernel, derived from upstream tpu-inference and written in a fork; see the engine's
THIRD_PARTY_NOTICES.md).
