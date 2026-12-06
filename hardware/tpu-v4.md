# TPU v4 (generation facts that matter for porting)

Last updated 2026-12-02 (numerics from the drift reproduction package, jax 0.11.0 / libtpu 0.0.44, added the same day). For the 32-chip pod see [v4-64-pod.md](v4-64-pod.md); for v5e/v6e see
[v5e.md](v5e.md), [v6e.md](v6e.md). Path keys: `notes/` = `ergo-private/notes/`. Labels: [measured] (a cited run produced it), [reported] (from a spec table, doc or log, not re-run
here), [estimate].

## 1. Chip at a glance

| Item | Value | Label / evidence |
|---|---|---|
| TensorCores per chip | 2, fused into one JAX device ("megacore") | [reported] `jax/_src/tpu_info.py` ChipVersion.TPU_V4, via `notes/u4-vllm-tpu-state.md` L61 |
| MXU | 4 per core, 128 columns (`mxu_column_size=128`) | [reported] same |
| HBM | 32 GiB (34.4 GB) per chip; **usable `bytes_limit` 33,014,413,312 B = 30.75 GiB** | [reported] tpu_info; usable limit [reported] (measured by V4.1 P1 and glm-tpu, not re-run here) `notes/u2-other-repos.md` L43; glm-tpu reported 33,014,398,976 B (`notes/u1-glm-tpu-methodology.md` L19) |
| HBM bandwidth | spec 1.23e12 B/s; **bf16 weight-streaming floor 1.12-1.16 TB/s** (12.93 GB/step in 11.2 ms) | spec [reported] u4 L63; floor [measured] `notes/h2-moe-qwen.md` L148 ([private notes: Qwen3.8-27B] §2) |
| bf16 peak | ~2.75e14 flop/s per chip | [reported] tpu_info; vendor spec page (`notes/k6-ops.md` §3) |
| VMEM | **16 MiB per core** (v5e/v6e: 128 MiB) | [reported] u4 L62; `notes/playbook-src/qwen.md` B2 |
| SMEM / CMEM | 1 MiB / 128 MiB (134 MB) per chip | [reported] u4 L62. CMEM caches weights: an E=8 int8 bench hit 1.36 TB/s (above HBM) -> bench with >= 32 experts per call ([measured] `notes/u2-other-repos.md` L93) |
| SparseCore | none | [reported] u4 L65 |
| Native MXU dtypes | lhs f32/bf16; rhs f32/bf16/**s8**. **No fp8, int4, fp4** (`int8_ops/fp8_ops/int4_ops = 0`) | [reported] `supports_dot_dtypes` in tpu_info, u4 L66-72 |
| VPU | no bf16 ALU: do sub-byte decode in int32/f32, then cast | [reported] u4 L73 |

What this means for a port:
- FP8/FP4 checkpoints are decoded **inside the kernel, per tile** (VPU), never dequantized whole. Whole-matrix dequant
  then dot: 516.6 ms -> 1.257 ms per layer with tile-local decode; XLA dequant-then-dot 17,197 us vs Pallas 1,034 us
  [measured] (`notes/LESSONS.md` §2.3; [private notes: deepseek-v4-port]).
- fp4 bit-decode is VPU-bound (~0.11 TB/s); SWAR nibble -> s8 ~0.2 TB/s; final `gmm_fp4` came in at 1.01-1.15x of
  int8, bit-exact [measured] (`notes/playbook-src/deepseek.md` incident 30).
- bf16 x int8 is native via XLA: int8 x int8 -> int32 exact ~258 TOPS at m=1024, **no 2x over bf16**. Mosaic rejects
  int8 x int8 and fp8 RHS: `E2001 CompileTimeMosaicUnsupportedRhsType: vector<128x128xi8>` / `xf8E4M3FN`
  [measured] (`notes/u2-other-repos.md` L90; `notes/playbook-src/deepseek.md` incident 2, deepseek-v4-port).
- Any request that phrases a port as "dequantize the FP8 checkpoint to bf16" is an OOM trap on 30.75 GiB/chip and
  400 GiB/host (`notes/playbook-src/glm.md` incident 46; `notes/playbook-src/deepseek.md` incident 8).

## 2. Megacore and device model

- Normal multi-host init: 4 devices per host (one per chip, megacore ON).
- Single-host override **without** `TPU_ACCELERATOR_TYPE=v4-8` gives **8 devices per host, one per TensorCore**
  (`coords` repeat, `core` 0/1) [measured] identity JSON
  [private notes: mxu-numerics]
  (final package).
- Megacore on/off changes outputs at M=1 and at M=8 for long K (396,690 of 4,980,736 differ) [measured]
  (`notes/h3-mxu-misc.md` A6; [private notes: mxu-numerics] L65-71). Single-host microbenchmarks must match
  production: set the override **plus** `TPU_ACCELERATOR_TYPE=v4-8`, and record topology in every receipt.
- Pallas megacore splits only grid axes marked `"parallel"`: make N/tn even and >= 2
  (`notes/LESSONS.md` §2.9).
- tpu-inference `get_num_cores()` treats v4 and v5p as megacore [reported] (u4 L164).

## 3. Interconnect

- ICI inside a slice. On the v4-64 pod (2x4x4, **no wraparound**) small collectives cost ~13-38 us per mesh axis and
  ~53-56 us over all 32 chips (warm, 4 KiB; ~31-47 and ~63-88 us on the first run); 32-way all_gather ~853 us/MiB [measured 2026-12-02] -> full table in
  [v4-64-pod.md](v4-64-pod.md#4-measured-collectives).
- DCN between slices is ~30-100x slower per collective: V4.1 on 6 one-host v4 slices paid 40 DCN MoE psums of
  1.3-1.5 ms each per token (latency-bound; bf16 costs the same as f32); 24-chip all_gather of 64 MiB in 554 ms
  (~2.7 GiB/s/chip) [measured 2026-10-25/26] (`notes/playbook-src/deepseek.md` incident 42; `notes/k3-deepseek.md`
  L189). Ceiling on DCN for that model ~12.5 tok/s [estimate].
- Megascale (DCN multislice) on v4 VMs aborts in NUMA pools (chip NUMA node -1): needs 5 `--megascale_*numa*=false`
  libtpu flags (`notes/k3-deepseek.md` L306; [private notes: deepseek-v4-port]).
- A sub-slice cannot form an ICI mesh: `TPU_PROCESS_BOUNDS=1,2,3` on 6 of 8 hosts ended EXIT 134 with
  `ICI fault <(0,0,2),(0,0,1)>` and probed links toward hosts it did not own (`notes/playbook-src/deepseek.md`
  incident 32, launcher guard tpu-inference fork commit).

## 4. Pallas / Mosaic quirks on v4 (all seen, all cost time)

| Quirk | Rule | Evidence |
|---|---|---|
| Kernel tiles tuned for v5e/v6e overflow 16 MiB VMEM (`Used 24.45M of 16.00M vmem`) | gate tile shrink on `device_kind=="TPU v4"` so other chips stay byte-identical | `notes/playbook-src/deepseek.md` incident 1, deepseek-v4-port |
| VMEM estimators under-count by 6-8 MiB; real Mosaic use 2-3x the declared estimate (fused EP MoE 35.39 MiB -> compile fail) | prefilter configs at <= 14 MiB estimate, or declared <= ~8 MiB when the estimator is known to under-count; keep a per-M tile table | `notes/LESSONS.md` §2.4; `notes/playbook-src/qwen.md` B2, B3 (GDN v3 11.44 vs 11.20 MiB) |
| Some 256-wide tiles return wrong values (K=5120/N=2304, bk=bn=256: 97 % wrong; order-dependent) on jax 0.11.0/0.11.2, libtpu 0.0.44/0.0.48 | bit-exact identity gate (x = I -> out == W) per tile config before use | `notes/playbook-src/deepseek.md` incident 29 |
| Unwritten window of an aliased zero buffer is **not** zero on TPU (CPU interpret cannot see it) | explicitly store zeros for empty grid rows; test an all-empty expert group on TPU | `notes/LESSONS.md` §2.1; glm-tpu `glm_tpu/kernels/fp8_grouped_matmul/kernel.py` (`write_empty_slot`) |
| `emit_pipeline` with double-buffered aliased in/out refs races -> `RuntimeUnexpectedCoreHalt` | separate in/out windows | `notes/LESSONS.md` §2.5; [private notes: Qwen3.8-27B] |
| No dynamically indexed scalar VMEM load | SMEM scalar prefetch or masked-sum extraction | `notes/LESSONS.md` §2.6 |
| int8 byte loads slow (2377 vs 472 us) | int32 containers holding 4 bytes; pack scales 4/int32 (386 -> 245 us) | `notes/playbook-src/deepseek.md` incident 30; `notes/LESSONS.md` §2.8 |
| fp8 -> bf16 upcast does not legalize directly; fp8 KV hit an `arith.cmpi` compile bug | f32 hop or branchless bit-manipulation upcast | `notes/k4-qwen.md` L341; `notes/playbook-src/glm.md` incident 13 |
| K=256 in-kernel dot sums `acc+(d_lo+d_hi)`, XLA does `((acc+d_lo)+d_hi)` (28,780/65,536 outputs differ) | bitwise vs XLA only with per-128-K accumulation; else ulp tolerance | `notes/h3-mxu-misc.md` A2 ([private notes: mxu-numerics]) |
| Fixed cost ~0.35 us per grid step; Pallas ~5x XLA device time at M <= 64 (measured on v6e) | few big steps; keep small-M dense GEMMs on XLA unless an A/B says otherwise | `notes/LESSONS.md` §2.10 |
| Kernel OOB at kv_len multiple of 512 halted the core | interpret-mode sweep on CPU (raises IndexError) at 511/512/513/1023-1025/max | `notes/LESSONS.md` §8.30 (tpu-inference fork commit) |
| Upstream RPA v3 attention: `NotImplementedError: Unsupported tpu_version=4` | add `case 4` with measured tiles: decode (1,1024,1,1024) ~493 GB/s; mixed (256,1024,128,512) 345 us | `notes/playbook-src/qwen.md` B2 ([private notes: Qwen3.8-27B]) |

## 5. XLA and numerics on v4

- XLA silently elides f32 -> bf16 -> f32 round trips (`xla_allow_excess_precision`): force required roundings with
  `lax.reduce_precision(x, 8, 7)` or `compiler_options={"xla_allow_excess_precision": False}`; bit-test on TPU
  (`notes/h3-mxu-misc.md` A1; [private notes: mxu-numerics] L166, L511).
- f32 dot at DEFAULT precision = bf16 operands; v4 and v5e differ at HIGH (34.5 % of outputs) and HIGHEST (51.7 %) for
  K > 128 [measured] (`notes/playbook-src/mxu.md` incident at L301). Router logits: pass `precision=HIGHEST`.
- M < 8 (esp. M = 1) takes a different dot path; M = 8..2048 is row-invariant (0 of 463M outputs differ) [measured]
  (`notes/h3-mxu-misc.md` A3). Pad decode rows to >= 8.
- Native transcendentals on v4 (= v5e bit for bit; float64 reference, sweep over the model's input ranges) [measured there]:

  | function | max error | correctly rounded | within 1 ulp |
  |---|---|---|---|
  | `exp` | **83.4 ulp** | 76.6 % | 77.5 % |
  | reciprocal | 1.47 ulp | 76.2 % | |
  | `rsqrt` | **2.0 ulp** | 69.8 % | 96.0 % |
  | replacement `exp_fixed` (Cody-Waite + degree 7, identical on every generation) | 1.15 ulp | 99.1 % | 99.999 % |

  Exp feeds sigmoid routers, softmax and SiLU: a router-score tie tolerance must be hundreds of f32 ulp, not 1-2.
  Native sin/cos are equal on v4 and v5e but differ on v6e (614,472 sin / 693,626 cos sweep outputs) and are not
  correctly rounded: **build RoPE cos/sin tables on the host** (float64 `math`, cast to f32, record the sha) so CPU oracle
  and TPU share identical tables. Evidence: `XablExpNat*`, `XablRecipNat*`, `XablRsqrtNat*`, `XablExpRep*`,
  `Xabl{Sin,Cos}NatDiffSix` in [private notes: mxu-numerics]; tables: [private notes: mxu-numerics] `inv_freq_det` L288,
  `rope_tables` L313; [private notes: mxu-numerics] `rope_cos_sin_table`.
- **bf16 matmul: deterministic and equal to v5e for M >= 8.** v4 = v5e bit for bit at every K from 4 to 14336
  (0 of 9,961,472 outputs); a replicate v4 instance reproduced the reference 0 of 14,942,208 outputs; row tiling has no
  effect on standalone dots from M = 8 to 2048 (0 of 463,306,752 per generation, incl. lm_head and fused epilogues)
  [measured there] (`VfourEqVfiveN` in [private notes: mxu-numerics]; `RthreeRtOutputs` in [private notes: mxu-numerics]).
  At **M = 1** v4 differs from v5e/v6e (0.07-0.89 % of outputs); `--xla_tpu_enable_dot_strength_reduction=false` makes
  the v4 M = 1 order map equal M = 8 (cost unmeasured)
  ([num-015](../incidents/numerics-parity/015-m-below-8-takes-different-dot-path.md)). Accumulation flags change
  nothing ([dead end](../dead-ends/libtpu-flags-to-change-mxu-order.md)).
- Within a model, XLA's in-model dot equals the standalone dot on v4 (no convert-, producer- or loop-context fusion
  effect, M = 8..512): a disputed matmul can be replayed standalone from captured operands
  ([ker-022](../incidents/kernels-pallas-mosaic/022-standalone-equal-kernel-differs-in-model.md)).
- f32 row sums (RMSNorm sum of squares, softmax denominator) differ from v5e by <= 2-3 f32 ulp with identical HLO; no
  candidate order reproduces them ([dead end](../dead-ends/fit-reduction-order-to-xla-row-sums.md)). On bf16-exact
  operands `HIGH`/`HIGHEST` is bitwise equal to `DEFAULT` (456/456 items, every generation; `RthreeFpBxPrecEq`), so
  `HIGHEST` matters only where an operand carries f32 low bits (router input from an f32 residual, f32 head).
- **Expected distance from an f32 reference** (dense Llama-3.1-8B, XLA-default bf16 forward on v4, teacher-forced 10,240
  positions, reference all-f32 with HIGHEST matmuls): **top-1 agreement 99.47 %** (the floor for a correct bf16 engine),
  KL mean 1.7e-4 / median 7.5e-6 / p99 1.8e-3, median max|dlogit| 0.143 [measured there]
  (`fidelity.v4.per_rung.L0` in [private notes: mxu-numerics]). MoE routing, FP8/FP4
  and depth only add to this.
- **Where 1-ulp noise flips tokens:** perturbing every linear output by +-1 bf16 ulp (v6e, 177,916 positions) flipped
  23 % of exact ties, 10.9 % at top-2 margin (0, 0.125], 0.32 % at (0.125, 0.5], and **0 above 0.5 logit**; a pure
  order change flipped 1 of 143,232 positions above margin 2 (`flip.<arm>.by_xla_margin` in
  [private notes: mxu-numerics]). With a bf16 head: margin <= 0.5 = expected
  near-tie, 0.5-2 = investigate, > 2 = bug. Cross-generation flips under XLA defaults: 0.30-0.34 % of positions, 92-95 %
  at exact bf16 ties (`XpinLowFlip*`).
- Matmul order: within a 128-lane pass identical on v4/v5e/v6e; cross-pass v4 = v5e (sequential 128-lane fold),
  v6e = 256-lane chunks (`notes/playbook-src/mxu.md` L385). v4 vs v5e model-level differences sit in RMSNorm/softmax f32
  row sums, below the HLO (`notes/k5-mxu.md` §1.3).
- XLA:TPU v4 mislowered masked per-page RMW scatters into donated, sharded caches (rows silently not stored; accuracy
  checks passed) -> flat scatter + byte-level write-coverage sentinel (`notes/playbook-src/glm.md` incident 5,
  glm-tpu `1dae6b4b`).
- `lax.cond` reserves HBM for both branches; scalar gathers run at 0.5 GB/s vs 440 GB/s row gathers
  (`notes/LESSONS.md` §8.28, §5a.10).
- Determinism: one compiled program was bit-identical across 425 runs on v5e/v6e (`notes/LESSONS.md` §8.20). On v4 it
  is now [measured there] for per-core devices: a second v4 instance reproduced 0 of 14,942,208 outputs, and every
  separate-process repeat gate read 0 differences (artifact `b3_v4_summary.json`, XGEN-PIN X0, decode DX0 0/1,024).
  Still check r1 == r2 on the first run of a new megacore config; if r1 != r2, check program identity first
  ([xla-020](../incidents/compiler-xla-compile/020-debug-observer-changes-executable.md)).
- Megacore caveat for all of the above: the artifact's v4 numbers are per-core devices (megacore off). A megacore control
  matched per-core on the within-pass ground truth, block and group maps and the row-tile probe (246/246), but **not** on
  the batch (M-dependence) map (`batch_order.json_equal: false` in
  [private notes: mxu-numerics]). Re-run the probes on the production config.
- Excess-precision and dump checks: per-executable `compiler_options={"xla_allow_excess_precision": False}` is accepted on
  v4 (`nxp_supported()`, [private notes: mxu-numerics] L1269) and made the v4/v5e layer-0 RMSNorm identical; dump flags changed
  0 of 97 outputs (`NdDumpDiffer = 0`, [private notes: mxu-numerics]).

## 6. Software stacks seen on v4 (pin and record; do not mix)

| Stack | Date | Used by | Evidence |
|---|---|---|---|
| JAX/jaxlib 0.10.1, libtpu 0.0.41, Python 3.12 | 2026-07..09 | glm-tpu release | glm-tpu README "What a hardware run needs" @ `a41356a4` |
| jax 0.11.2, libtpu 0.0.48 (0.0.48.1), tpu-inference v0.32.0 | 2026-10..12 | DSV4.1 port, Ergo m1 bench | `notes/playbook-src/deepseek.md` L11; `notes/m1-collectives-measured.md` |
| vllm-tpu 0.30.0 + `q38` overlay | 2026-10 | Qwen3.8-27B (one replica per v4-8 host) | [private notes: Qwen3.8-27B] |
| torch 2.8 + torch_xla 2.8, libtpu 0.0.17, Python 3.10 | 2026-10..11 | the co-tenant project | `notes/u5-pod-inventory.md` §3 |

- JAX >= 0.11 needs Python >= 3.12 (system Python on the pod is 3.10) [reported] (`notes/u4-vllm-tpu-state.md` L56).
- No v4 deprecation in the JAX changelog as of 2026-12-02; tpu-inference lists v4 as "Experimental" [reported] (u4 L22, L57).
- PyTorch/XLA is deprecated upstream (archived 2026-11-15): new ports go to JAX; treat existing torch_xla envs as
  irreplaceable (`notes/playbook-src/ops-infra.md` incident 30).
- Serving on v4: mxu-numerics recorded "vLLM does not run on v4" (Oct 2026, RPA v3); Qwen3.8-27B later served on
  v4 with an overlay that adds v4 tiles. Both are true for their stacks: stock vLLM-TPU needs v4 patches.
- vLLM/Ray multi-host on v4 was slow and fragile (GLM via vLLM+Ray ~3.3 tok/s vs native JAX 13.57 tok/s) [reported]
  (`notes/LESSONS.md` §5b; `notes/u2-other-repos.md` L166).
- torch_xla on v4: keeps first-call inputs of every compiled graph on chip (HBM OOM); silently reused a compiled program
  for a differently wired graph; libtpu 0.0.17 persistent cache never hits (`notes/playbook-src/ops-infra.md`
  incidents 26, 27, 29).

## 7. Single-host and single-chip work on a multi-host v4 slice

- A plain `jax.devices()` on one host of a multi-host slice hangs (libtpu waits for the peers).
- 4-chip single host (megacore ON): `TPU_SKIP_MDS_QUERY=1 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
  TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0 TPU_ACCELERATOR_TYPE=v4-8`. Alternative seen: `TPU_PROCESS_BOUNDS=1,1,1
  TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3` (4 chips in 0.6 s)
  (`notes/h3-mxu-misc.md` A6; `notes/playbook-src/deepseek.md` incident 7).
- Single chip per process (4 processes per host, no interference: 349.4k vs 348.9k tok/s) [measured]:
  `TPU_ACCELERATOR_TYPE=v4-8 TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
  TPU_PROCESS_BOUNDS=1,1,1 TPU_VISIBLE_CHIPS=TPU_VISIBLE_DEVICES=<c> TPU_PROCESS_PORT=8476+c
  TPU_PROCESS_ADDRESSES=localhost:8476+c TPU_MESH_CONTROLLER_PORT=8486+c TPU_MESH_CONTROLLER_ADDRESS=localhost:8486+c
  TPU_WORKER_ID=0 TPU_WORKER_HOSTNAMES=localhost TPU_SKIP_MDS_QUERY=1` (plus `PJRT_DEVICE=TPU`, torch_xla)
  ([private notes: co-tenant project]; [private notes: shared-pod infra]).
- Full-slice launch: **unset** `TPU_PROCESS_BOUNDS`, `TPU_PROCESS_ADDRESSES`, `MEGASCALE_*`; partial bounds hang ~15 min
  (`notes/LESSONS.md` §3.12).
- Every non-TPU Python process on a pod host (tests, CPU AOT tools) sets `JAX_PLATFORMS=cpu` before importing JAX, or it
  opens the chips (`notes/playbook-src/glm.md` incident 30). A CPU AOT compile against the v4 topology still loads libtpu
  and holds `/tmp/libtpu_lockfile` ([launch-and-recovery](../ops/launch-and-recovery.md#8-stale-lockfiles)).

## 8. CPU AOT for v4 without the pod

`JAX_PLATFORMS=cpu` + `topologies.get_topology_desc("v4:2x4x4", "tpu", chip_config_name="megacore")` gives real
optimized TPU HLO and `memory_analysis()`: 98/98 programs compiled, ~8 min per run on 56 CPUs [measured]; on v5e the same
method matched the slice 98/98 including `memory_analysis` (`notes/k2-glm-research.md` L94-100). Use it to catch VMEM/HBM
overflow before you get a pod window.

## 9. Capacity

- A quota may cover only one slice; then there is no second v4 slice for development, and spare
  capacity is v5e/v6e spot (`notes/k6-ops.md` §1e).
- `--subnetwork=YOUR_REGION-default` is mandatory for creates in YOUR_REGION (no auto-mode VPC)
  (`notes/playbook-src/ops-infra.md` incident 16). Agents never create, delete or update v4 resources (AGENTS.md rule 1).
