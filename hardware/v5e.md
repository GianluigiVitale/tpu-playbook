# TPU v5e (v5litepod-*)

Last updated 2026-12-02. v5e was used only as **spot** capacity (May-Oct 2026): vLLM-TPU serving, MXU numerics
studies, and CPU-AOT/harness validation. No model was ported to v5e as a target. Path keys: `notes/` =
`ergo-private/notes/`. Labels as in [../README.md](../README.md#entry-format).

## 1. Chip and slice facts

| Item | Value | Label / evidence |
|---|---|---|
| `device_kind` string | `TPU v5 lite` | [measured] [private notes: mxu-numerics] |
| Chips per host | 4 (2x2 per host); `v5litepod-16` = 4 hosts, topology `4x4`; `v5litepod-4` = 1 host | [measured] [private notes: mxu-numerics] (final package) |
| TensorCores | 1 per chip (no megacore) | [reported] tpu-inference `get_num_cores()` treats only v4/v5p as megacore (`notes/u4-vllm-tpu-state.md` L164) |
| HBM | **16 GB per chip** (half of v4/v6e) | [reported] design-doc audit (`notes/playbook-src/ops-infra.md` incident 39); KV pools sized 16 vs 32 GB/chip (incident 31) |
| VMEM | 128 MiB (v4: 16 MiB) | [reported] `notes/playbook-src/qwen.md` B2 |
| MXU | 128-wide; matmul order **identical to v4** (sequential 128-lane fold across passes) | [measured] `notes/playbook-src/mxu.md` L385; 0/5000 rows differ at K=192/256 ([private notes: shared-pod infra] L144) |
| Runtime image | `v2-alpha-tpuv5-lite` | [reported] `notes/playbook-src/ops-infra.md` header |

Porting consequences:
- 16 GB/chip: models that fit a v6e-8 often do not fit a v5e host; 70B BF16 served TP=16 over 4 v5e hosts
  (`notes/playbook-src/ops-infra.md` proven paths).
- Kernels tuned for v5e VMEM (128 MiB) overflow v4 (16 MiB); the reverse direction is safe for VMEM.
- Long-sequence XLA fusions can overflow scoped VMEM on v5e: `CompileTimeScopedVmemOom` at T = 6147 padded to Tp = 8192
  (plan row 307; jax 0.11.0, libtpu 0.0.44; sister programs compiled up to 24,576) ->
  `optimization_barrier` on scores / numerators / probs above a length threshold only, with a CPU test that shorter
  programs stay byte-identical (`notes/playbook-src/mxu.md` incident 27; mxu-numerics `7a7a7c4`).

## 2. Numerics (vs v4 / v6e)

- v4 and v5e are bit-identical for standalone dots at DEFAULT precision, but differ at HIGH (34.5 %) and HIGHEST
  (51.7 %) for K > 128 [measured 2026-10-12] (`notes/playbook-src/mxu.md` L301-302).
- v4 vs v5e model-level logit differences (2 of 177,916 positions under XLA defaults) are all in RMSNorm/softmax f32 row
  sums and native exp, below the HLO; fixed-order sums remove them (`notes/k5-mxu.md` §1.3).
- Native exp max error 83.4 ulp on v4/v5e (63.1 on v6e) (`notes/h3-mxu-misc.md` A5). v5e = v4 on all six native
  functions (exp, reciprocal, rsqrt, sin, cos, SiLU: 0 differing sweep outputs, `XablNatDiffFourFive = 0`), so the v4
  error figures in [tpu-v4.md §5](tpu-v4.md#5-xla-and-numerics-on-v4) apply here; v6e differs
  ([private notes: mxu-numerics]).
- M >= 8 bf16 dots are bit-identical to v4 at every K from 4 to 14336 (0 of 9,961,472); at M=1, v5e = v6e and v4 differs
  ([num-015](../incidents/numerics-parity/015-m-below-8-takes-different-dot-path.md)).
- One compiled program is bit-deterministic across runs and hosts on v5e (2x2) [measured] (`notes/k2-glm-research.md`
  L88-90, log entry).
- vLLM-TPU FP8/INT8 serving under batching gave **one** outcome on v5e (0/2257 differences within and across 3
  instances), but two outcomes on v6e (`notes/playbook-src/mxu.md` incident 14).
- Quantized-matmul tuned block-size tables in tpu-inference: 319 entries for v6, 169 for v7, **none for v5** (falls back
  to 128x128x128) (`notes/playbook-src/mxu.md` L222).
- Cost of order-pinned determinism: 1.54x per decode step on v5e (v4 1.73x, v6e 1.45x; artifact ledger `XablDecStepRatio*`, [private notes: mxu-numerics]) [measured] (`notes/k5-mxu.md`
  L153); PINSERVE pinned serving was even faster than stock on v5e at level P3 (1.495x) (`notes/k5-mxu.md` L139).

## 3. Multi-host v5e slices

- Running one host of a `v5litepod-16` without pinning: JAX sees all 16 chips; starts fail with `MemoryStats is only
  supported for addressable PjRt devices` or hang ("TPU backend initialization is taking more than 60s") [measured]
  (`notes/k2-glm-research.md` L151-155; `notes/playbook-src/ops-infra.md` incident 6).
- Single-host override, exported before any jax/vllm import: `TPU_SKIP_MDS_QUERY=1 TPU_HOST_BOUNDS=1,1,1
  TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 TPU_WORKER_HOSTNAMES=localhost TPU_WORKER_ID=0`; assert
  `jax.device_count()==jax.local_device_count()==4` and `process_count()==1`. One v5litepod-16 then works as 4
  independent 4-chip instances, and keeps working with a sibling host down after preemption
  (`notes/k6-ops.md` §2b; [private notes: mxu-numerics] L95-97).
- Real multi-host serving worked with Ray: head on w0, `TPU_MULTIHOST_BACKEND=ray`, RayDistributedExecutor PACK
  placement, TP=16 over 4 hosts; 70B cold compile ~18 min [measured 2026-05-31] ([private notes: study-a];
  `notes/playbook-src/ops-infra.md` proven paths).
- CPU AOT against the topology description = what a 4-host v5e slice compiles: StableHLO 98/98, `memory_analysis()`
  98/98, optimized HLO 98/98 after normalisation [measured] (`notes/k2-glm-research.md` L94-98, log entry).
- `gcloud compute tpus tpu-vm ssh` to a multi-host v5e from Windows hangs (plink asks for each host key); use plain ssh
  aliases (`notes/playbook-src/ops-infra.md` incident 15).

## 4. Profiling

- XProf on v5e: **no perf counters** (122/122 captures empty) and **no power meter** (60/60 sessions); only firmware
  throttle %; overview MXU % and utilization viewer unusable [measured 2026-10-21/22, libtpu 0.0.44, xprof 2.23.1]
  (`notes/playbook-src/mxu.md` incident 28; [private notes: mxu-numerics]). Probe one capture before designing an
  experiment around a metric.
- LLO: follow `vor.u32` on v5e when reading reduction structure (`notes/playbook-src/mxu.md` L427).

## 5. Measured numbers

| What | Number | Evidence |
|---|---|---|
| Llama-3.1-70B TP=16 over 4 v5e hosts, cold compile | ~18 min | `notes/k6-ops.md` §2b |
| vLLM-TPU 0.20.0 matrix on v5e | 90 cells, 40,626 result JSONs | `notes/playbook-src/ops-infra.md` proven paths |
| gcsfuse model read on v5e pods | ~4 MB/s (unusable); `gcloud storage cp` ~70 MB/s | `notes/k6-ops.md` §2c |
| kaggle-tpu-lab (public, third-party) glm53-flash pure JAX on v5e: sort-based top-p | ~2 ms/token -> use 24-step bisection | `notes/k4-qwen.md` §4b |
| Same engine: an unrolled 45-layer program | killed the compiler (loop over layers instead; mind the `lax.scan` weight-copy cost in [v6e.md](v6e.md)) | `notes/METHODOLOGY.md` §1 (kaggle row) |

## 6. Capacity history (spot; label [reported], from watcher logs)

- `v5litepod-16` lands; mean pod life 36.6 h (zone-EU-b) and 35.1 h (zone-US-central), longest 70.2 h
  (2026-08-25..28) ([private notes: spot-automation] §14; `notes/k6-ops.md` §1b).
- `v5litepod-64` (together with `v6e-32`): 0 landings in 746 attempts over 41 h (2026-08-23..25) (`notes/playbook-src/ops-infra.md` incident 1).
- EU `v5litepod-4` never landed on 2026-10-10; 7-8 failed provisions on 2026-10-21; US accepted only
  `v5litepod-16` (`notes/playbook-src/ops-infra.md` dead ends).
- Spot preemption notice is best-effort <= 30 s; use `--spot`, never `--preemptible` (24 h cap)
  (`notes/k6-ops.md` §2e).
- Useful for: CPU-independent tooling tests, harness validation, multi-host rehearsal (4-host v5e = cheapest real
  multi-host). **Not** useful for v4 kernel tuning or v4 numbers (different VMEM, MXU timing, HBM).

## 7. Related

- [tpu-v4.md](tpu-v4.md), [v6e.md](v6e.md), [../ops/buckets-and-cost.md](../ops/buckets-and-cost.md) (same-region buckets
  for spot landings), [../case-studies/mxu-numerics.md](../case-studies/mxu-numerics.md).
