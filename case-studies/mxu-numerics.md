# Case study: MXU numerics and drift research on v4 / v5e / v6e

Status: **research complete (paper in preparation)**; last commit `2398f81` (2026-10-28, artifact and appendix
alignment). Not a model port: it characterized TPU matmul numerics bit-exactly and built deterministic, cross-generation
serving inside vLLM-TPU. Its tools and numerics facts matter to every port. Written 2026-12-02.

Source keys:
- `PS` = `ergo-private/notes/playbook-src/mxu.md` (incidents #1-#38, proven paths P1-P14, dead ends, tooling)
- `K5` = `ergo-private/notes/k5-mxu.md`; `H3` = `ergo-private/notes/h3-mxu-misc.md`;
  `OPS` = `ergo-private/notes/playbook-src/ops-infra.md` (spot capacity, egress, gcsfuse, vLLM-TPU ops)
- The study's private repository (about 950 commits, 2026-06-02..10-28) with its plan, errata, research log and
  runbooks. Artifact: public, anonymized reproduction package (link not given here).
- Note: the repo `README.md` is marked SUPERSEDED (2026-10-08); do not take numbers from it.

## Goal

1. Characterize the TPU MXU's arithmetic bit-exactly (products, accumulator width, alignment, rounding, reduction order) on
   three generations. 2. Explain and bound serving "drift" (different outputs from correct engines). 3. Show what it costs
   to make serving bitwise reproducible across generations. A safety case study was dropped on 2026-10-12.

## Hardware and stack

- v6e-4 / v6e-8 (spot, zone-EU-a, zone-US-east), v5litepod-4 / v5litepod-16 (spot, zone-US-central, zone-EU-b),
  v4 workers of `YOUR_TPU_NAME` used as single hosts. See [../hardware/](../hardware/).
- June 2026: jax 0.9.2 / libtpu 0.0.39 / vllm 0.20.0. Lock of 2026-10-08: jax 0.11.0 / libtpu 0.0.44 / vllm-tpu 0.31.0
  ([private notes: mxu-numerics]). Models: Llama-3.1-8B-Instruct BF16/FP8/INT8, Qwen, Mistral.
- Note: stock vLLM-TPU did not run on v4 here (RPA v3 rejects `tpu_version=4`, `PS` #7), so serving ran on v5e/v6e and v4
  work used pure JAX/Pallas. Qwen3.8-27B later made vllm-tpu 0.30.0 serve on v4 by patching in v4 RPA tiles
  ([qwen3.8-27b.md](qwen3.8-27b.md)). Single-host mode on v4 workers gives per-TensorCore devices (megacore off).

## Architecture of the solution

- **Probes** ([private notes: mxu-numerics]): small JAX programs that place +1/-1/epsilon "tracers" to read the exact reduction order
  and rounding of `dot_general` lowered to `convolution(bf16,bf16)->f32` on the MXU.
- **Bit-exact emulator** of TPU matmul per generation ([private notes: mxu-numerics]).
- **XGEN-PIN**: pure-JAX Llama-3.1-8B with order-pinned Pallas matmuls + fixed row sums and transcendentals
  ([private notes: mxu-numerics]).
- **PINSERVE**: import-time monkeypatch of vLLM-TPU (no fork), `MXU_PIN=1 MXU_PIN_LEVEL=off|matmul|nonattn|full`, with a
  fixed-order all-reduce and an RPA v3 attention determinism recipe; a run-validity report marks a run INVALID (exit 3)
  if any pinned component was never traced or fell back ([private notes: mxu-numerics]).
- **Ops**: spot-lane automation (`scripts/v6e_resume.sh`, `scripts/v5e_resume.sh`, `scripts/tpu_queue.sh` with flock), replicate
  gate on every new instance, numbers ledger ([private notes: mxu-numerics]), pre-registration gate ([private notes: mxu-numerics]).

## Timeline and turning points

| Date | Event | Evidence |
|---|---|---|
| 2026-06-02 | Bootstrap; infra facts written down ("hard-won, do not re-learn") | `K5` §1.1 |
| 2026-06 | Black-box probing on one host: 26-bit group-of-4 accumulation, two roundings, bf16 subnormal FTZ (117 commits in June) | `docs/05-mxu-characterization.md`; `b232d16`, `fd32598` |
| 2026-10-08 | **Independent audit scored the June draft 2/5** while internal agent review loops had said 4/Accept → ERRATA, SUPERSEDED banners, new plan, single version lock, re-run of every number | `ERRATA.md`; [private notes: mxu-numerics] |
| 2026-10 | Per-generation lanes (v4/v5e/v6e, `run/<instance>` branches, one integrator); pre-registered PREDICTION docs committed alone before data; emulator confirmations; XGEN-PIN ladder; PINSERVE | [private notes: mxu-numerics] |
| 2026-10 | Spot capacity: US v6e preempted almost at once, on-demand v6e refused everywhere, v5e EU never landed | `PS` #34; `OPS` #1, #2 |
| 2026-10-12 | Safety case study removed from the submission after the audit (ledger entries kept) | `PS` dead ends |
| 2026-10-21/22 | XProf material, AI-usage disclosure, artifact claims | `f6a5966`, `f90b7e5`, `801a022` |
| 2026-10-26..28 | Deep-audit fixes; appendix and artifact aligned | `90c12e5`, `2398f81` |
| 2026-12-02 | Public artifact evaluated for Ergo and integrated here (section below) | [private notes: mxu-numerics reproduction evaluation] |

## Final numbers

| Metric | Value | Label | Evidence |
|---|---|---|---|
| Emulator primary pass | 34,603,008 / 34,603,008 outputs on v4/v5e/v6e | measured (in source) | `PS` P2 |
| Emulator on real Llama operands | 18,087,936 / 18,087,936 per generation (wrong-generation placebo 50.5%) | measured | `PS` P2 |
| Within-128-lane arithmetic | identical on v4, v5e, v6e; cross-pass order v4 = v5e (sequential 128-lane fold), v6e = 256-lane chunks | measured | `PS` P1 |
| XGEN-PIN | bitwise-identical logits at 177,916 / 177,916 positions on v4, v5e, v6e | measured | `PS` P5 |
| PINSERVE full pin | 256/256 prompts identical v5e vs v6e (matmul-only pin: 194/256 still differ) | measured | `PS` P5; `K5` §2.1 |
| Cost of determinism | pinned greedy decode step 1.73x / 1.54x / 1.45x of XLA (v4/v5e/v6e; corrected 2026-12-02 from the artifact ledger, `K5` had the order reversed) | measured | `XablDecStepRatio*` in artifact [private notes: mxu-numerics] |
| Serving drift floors (v6e, 2257 prompts differing) | BF16 twin 0; batch 64 vs 8: 1624; backend flax_nnx vs vllm: 1671; FP8 vs BF16: 2120 | measured | `PS` P9 |
| Replicate gate | 0 of 14,942,208 outputs differ across instances; libtpu 0.0.44 bitwise equal to 0.0.39 | measured | `PS` P3 |

## Public artifact (2026-10-28)

The study shipped a public, anonymized reproduction artifact with a CPU reproducer (repository link not given in
this snapshot). Every pointer in this playbook that cites it was checked against a clone on 2026-12-02 and evaluated for Ergo in [private notes: mxu-numerics reproduction evaluation].

What it adds to this playbook:

| finding | where it lives now |
|---|---|
| `.astype(bf16)` on a Pallas output elided; `reduce_precision` + bf16-grid gate XG; `C2raw` vs `C2` 152,928 positions | [ker-014](../incidents/kernels-pallas-mosaic/014-xla-elides-bf16-rounding-of-pallas-output.md) (extended), [xla-007](../incidents/compiler-xla-compile/007-excess-precision-drops-astype-rounding.md) |
| Instrumentation changes numerics: hash 8,438 positions (G1b), probe kernels 152,928 (N1), row tile 5.23 % (G4) | [xla-020](../incidents/compiler-xla-compile/020-debug-observer-changes-executable.md) (extended) |
| "Nondeterministic" vLLM twins = byte-identical outcome classes keyed by preemption count (FP8 3/4, INT8 10/6) | [serve-017](../incidents/serving-api-engine/017-batched-serving-not-batch-invariant.md) (extended) |
| Pallas kernel = XLA standalone (24/25 shapes) but differs in-model at 100 % of positions | [ker-022](../incidents/kernels-pallas-mosaic/022-standalone-equal-kernel-differs-in-model.md) (new) |
| v4 M = 1 differs from v5e/v6e; `--xla_tpu_enable_dot_strength_reduction=false` makes M = 1 == M = 8 on v4 | [num-015](../incidents/numerics-parity/015-m-below-8-takes-different-dot-path.md) (extended) |
| Accumulation flags change nothing (v4/v5e/v6e sweep, unknown-flag control) | [dead end](../dead-ends/libtpu-flags-to-change-mxu-order.md) (extended) |
| No order fit reproduces XLA's f32 row sums (`NdSumOrderCandidates = 0`) | [dead end](../dead-ends/fit-reduction-order-to-xla-row-sums.md) (new) |
| Full pinning costs 1.73x / 1.54x / 1.45x per decode step (v4 / v5e / v6e) | [dead end](../dead-ends/full-order-pinning-in-production.md) (new); per-generation order corrected in this page, the proven path and the hardware pages |
| v4 hardware facts: bf16 matmul deterministic and = v5e (M >= 8); exp 83 ulp, rsqrt 2 ulp, recip 1.47 ulp; sin/cos differ on v6e (host RoPE tables); flips only at margin <= 0.5; bf16 top-1 floor 99.47 % vs f32 | [../hardware/tpu-v4.md §5](../hardware/tpu-v4.md#5-xla-and-numerics-on-v4), [v5e](../hardware/v5e.md), [v6e](../hardware/v6e.md) |
| Tools: [private notes: mxu-numerics]; tracer probes; LLO K-order parser; CPU reproduction harness; `_perturb` null; `exp_fixed` | [compile-hlo](../toolbox/compile-hlo.md) (TOOL-norm-program-text, TOOL-lowering-dumps), [kernels](../toolbox/kernels.md) (TOOL-mxu-probes, TOOL-pinned-numerics), [parity-gates](../toolbox/parity-gates.md) (TOOL-ulp-matched-null), [benchmark-eval](../toolbox/benchmark-eval.md) (TOOL-artifact-repro) |

Transfer caveat: the artifact's v4 numbers are per-core devices (megacore off); a megacore control matched everywhere
except the batch (M-dependence) map.

## What made it work

- Pre-registration: PREDICTION docs committed alone before data; runners refuse non-smoke arms if the prereg changed.
- Replicate gate on every new instance before pooling data; one TPU process per host via flock.
- Numbers ledger: every paper number is a macro resolved from committed JSON with a stack-freeze sha guard.
- An external audit that overrode optimistic internal agent reviews.
- Running CPU analysis on idle TPU-host CPUs (`JAX_PLATFORMS=cpu`).

## What failed or cost time

- Internal agent review loops scored the draft 4/Accept; an independent audit scored it 2/5 (`K5` §1.1).
- Analysis bugs that silently inflated or flipped claims (wrong text for coherence; 3.75x vs 1.91x; sort_keys label swap;
  scoring against the wrong generation's model; a "replication" that was a re-judge of old outputs) (`PS` #16-#19).
- vLLM-TPU ops: teardown hangs holding the TPU; an unscoped reaper killed a live engine; back-to-back engines fail to init;
  defaults silently changed between versions (prefix caching, KV dtype, seed policy) (`PS` #1-#5).
- Spot capacity and cross-region egress (tens of dollars/day) (`PS` #10, #34).
- 40+ variants fitting the within-group accumulator; several hypothesis families killed (`PS` dead ends).

## Top lessons (for porting work)

1. Bitwise cross-config serving costs 1.45-1.73x per decode step (pinned matmuls alone 2.3-4.2x at compute-bound
   shapes: v6e 2.30x, v4 2.83x, v5e 4.24x; up to 5.7x at M<=64); keep it a debug mode, not the production path.
2. Model-level mismatches come mostly from f32 row sums (RMSNorm, softmax) and native transcendentals, not from the GEMM.
3. Batch composition, not run-to-run noise, dominates nondeterminism; never gate on long greedy equality across configs.
4. On v4 single-host microbenchmarks, keep megacore ON or the bits are not production bits (differs at M=1/8 for K≥4096).
5. "Done" markers must check validity, not row counts; a coverage report must invalidate a run on any fallback.
6. vLLM-TPU defaults change between versions; record the effective config (KV dtype, prefix caching) in every receipt.
7. Keep model copies in the same region as the TPU; gcsfuse is ~4 MB/s for model loading.

## Links

Incidents (by title; grep the title in `incidents/` or use [../INDEX.md](../INDEX.md); `PS` #n = working-notes number): vLLM-TPU teardown hangs (#1); unscoped reaper killed a live engine (#2); back-to-back
"Engine core initialization failed" (#3); KV block-size unit mismatch (#4); defaults changed between versions (#5);
flax_nnx rejects compressed-tensors FP8/INT8 (#6); vLLM does not run on v4 (#7); single host of a multi-host slice
DEADLINE_EXCEEDED (#8); gcsfuse loading (#9); cross-region egress (#10); bucket emptied (#11); spot preemption (#12); "done"
markers on invalid arms (#13); quantized serving not reproducible (#14); batch composition dominates (#15); fake
replication (#16); wrong-generation model (#17); sort_keys label swap (#18); analysis bugs (#19); clean-room probe not
matching serving shapes (#20); background agents contended for the TPU (#22); same-second output dirs collide (#23);
compile-time VMEM OOM at long buckets (#27); XProf gaps (#28); host-sync timing (#29); Pallas arms never rounded logits
(#30); stale docs misled agents (#33); spot capacity (#34); producer script not committed (#35); AI attribution trailer
slipped into a commit (#38).

Proven paths (source `PS` P1-P14): MXU probing method; bit-exact emulator; replicate gate; spot-lane automation; pinned
order for cross-generation identity; cost of pinning; localization below HLO; LLO dump evidence; drift floors; numbers
ledger; pre-registration; anonymized artifact; adversarial review loops; CPU analysis on TPU hosts.

Dead ends (source `PS` "Dead ends"): fitting the within-group tree (40+ variants); col16 model for v6e order; famA emulator at
K≥768; ORDER-ISO H1 as an order effect; subnormal FTZ as a drift mechanism; killed moonshot pilots; "judge noise"; XProf
utilization viewer; on-demand v6e; libtpu flags to change M≥8 order.

Toolbox candidates: tracer probes, the pinned-serving monkeypatch, an instance battery compare, spot-lane resume
scripts, a TPU queue lock, the numbers ledger and its release check, the package builder, an LLO reduction-structure
parser.

Related: [../hardware/v5e.md](../hardware/v5e.md), [../hardware/v6e.md](../hardware/v6e.md),
[../ops/buckets-and-cost.md](../ops/buckets-and-cost.md), [glm-5.x.md](glm-5.x.md) (TPU runs of one program are
bit-deterministic, `K2` §2).
