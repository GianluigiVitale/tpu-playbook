# TPU v6e (Trillium)

Last updated 2026-12-02. v6e was used as **spot** capacity (May-Oct 2026): vLLM-TPU serving matrices
(study-a), MXU numerics and XProf studies (mxu-numerics), the qwen-flash-v6e port attempt (v6e-8 EU), and
harness-study reduced meshes (study worktrees / Lowerprint). Path keys: `notes/` = `ergo-private/notes/`.

## 1. Chip and slice facts

| Item | Value | Label / evidence |
|---|---|---|
| `device_kind` string | `TPU v6 lite` | [measured] [private notes: mxu-numerics] (final package) |
| Slices used | `v6e-4` (1 host, topology `2x2`), `v6e-8` (1 host, 8 chips, topology `2x4`) | [measured] same dir, `node-v6e-4-eu_*.json`, `node-v6e-8-*.json` |
| TensorCores | 1 per chip (no megacore) | [reported] `notes/u4-vllm-tpu-state.md` L164 |
| HBM | 32 GB per chip | [reported] `notes/playbook-src/ops-infra.md` incident 31 (KV pool 16 vs 32 GB/chip) |
| HBM bandwidth seen | ~1.36 TB/s on HBM-bound copy fusions | [measured] `notes/h3-mxu-misc.md` B8 ([private notes: mxu-numerics]) |
| VMEM | 128 MiB | [reported] `notes/playbook-src/qwen.md` B2 |
| MXU | 256-wide; cross-pass K order in **256-lane chunks** (v4/v5e: 128) | [measured] `notes/playbook-src/mxu.md` L385 |
| Peak | ~918 TFLOPS bf16 / ~1,836 INT8 (a design doc had used v5p numbers by mistake) | [reported] design-doc audit (`notes/playbook-src/ops-infra.md` incident 39) |
| SparseCore | 2 | [reported] `notes/u4-vllm-tpu-state.md` L65 |
| Runtime image | `v2-alpha-tpuv6e` | [reported] `notes/playbook-src/ops-infra.md` header |

## 2. Numerics and kernels

- v6e differs from v5e at every precision above K = 128; libtpu flags (incl. `xla_tpu_enable_dot_strength_reduction=false`)
  do not change the M >= 8 order: "you cannot flag your way to v5e order on v6e" (`notes/playbook-src/mxu.md` L302, L480).
- M < 8 rows take a different dot path; on v6e `--xla_tpu_enable_dot_strength_reduction=false` restored row invariance
  [measured] (`notes/h3-mxu-misc.md` A3); the same flag also makes M=1 equal M=8 on v4 ([private notes: mxu-numerics]). At
  M=1, v5e = v6e on every output (0 of 4,980,736) while v4 differs from both
  ([num-015](../incidents/numerics-parity/015-m-below-8-takes-different-dot-path.md)).
- Native exp max error 63.1 ulp (v4/v5e 83.4) (`notes/h3-mxu-misc.md` A5); 89.2 % correctly rounded. Native rsqrt max
  1.06 ulp, reciprocal 1.17 ulp [measured there].
- **Native transcendentals differ from v4/v5e** (v4 = v5e on all six): sweep outputs differing v6e vs v4 = exp 1,043,238,
  reciprocal 595,290, rsqrt 463,835, **sin 614,472, cos 693,626**, SiLU 6,909 (of 65,280 bf16 inputs) [measured there].
  Build RoPE cos/sin tables on the host (float64 -> f32) instead of calling native sin/cos if bits must match across
  generations or a CPU oracle ([private notes: mxu-numerics] `Xabl*NatDiffSix`;
  [private notes: mxu-numerics] `rope_cos_sin_table`).
- In-model XLA dots: convert fusion appeared in 1 layer-probe cell on v6e (`down@M512`); v4 had none
  ([ker-022](../incidents/kernels-pallas-mosaic/022-standalone-equal-kernel-differs-in-model.md)). Changing only the
  in-model row tile (256 -> 512) moved 5.23 % of positions although standalone dots are tile-invariant
  ([xla-020](../incidents/compiler-xla-compile/020-debug-observer-changes-executable.md)).
- Small-M Pallas matmuls ~5x XLA device time at M <= 64; XLA reaches 77.5-81.5 % of roofline, so any 128-lane kernel on v6e
  is >= 1.55x XLA; a Pallas 256-tile dense GEMM path cost +126 % end-to-end on a Llama-8B prefill (1.183 vs 0.525 s)
  [measured] (`notes/playbook-src/mxu.md` L416-418; `notes/LESSONS.md` §8.79). Keep dense projections on XLA unless an
  A/B on the target says otherwise.
- `lax.scan` over stacked layer weights copied each layer's weights every call (~3.73-3.77 ms/call pure data movement,
  HBM-bound); a scan-sliced weight cannot fuse into a Pallas call -> pass the whole stacked array and select the layer by a
  prefetched index; gate "copy bytes per step ~ 0" (`notes/h3-mxu-misc.md` B8).
- Host `block_until_ready` timing adds ~138 us per call and hides kernel cost: report device time from traces
  (`notes/h3-mxu-misc.md` B9).
- One compiled program is bit-identical across runs, attempts and six different spot hosts (`2x4`, `8x1` layouts)
  [measured] (`notes/k2-glm-research.md` L88-90).
- Cost of order-pinned determinism 1.45x per decode step (v4 1.73x, v5e 1.54x; artifact ledger `XablDecStepRatio*`, corrected 2026-12-02) (`notes/k5-mxu.md` L153).

## 3. Serving (vLLM-TPU / tpu-inference on v6e)

- Recipe that worked (May-Oct 2026): Python 3.12 venv, `vllm-tpu==0.20.0` + `tpu-inference==0.20.0`, jax 0.9.2,
  libtpu 0.0.39 (later 0.0.44); `MODEL_IMPL_TYPE=vllm` for compressed-tensors FP8/INT8;
  `VLLM_XLA_CACHE_PATH=$HOME/.cache/vllm/xla_cache` (first compile ~10 min, warm ~90 s) [measured]
  (`notes/playbook-src/ops-infra.md` proven paths; [private notes: study-a]).
- Large models on one v6e-8 host, TP=8: Llama-3.1-70B and Mixtral-8x7B; cold compile 70B 13-18 min, Mixtral ~2.5 min
  [measured] (`notes/k6-ops.md` §2b).
- Load speed: JAX `flax_nnx` parallel loader 132 GB in ~90 s (~1.5 GB/s per host); torch path with
  `--safetensors-load-strategy eager` 5-8 s/shard; vLLM's mmap path over gcsfuse 1,045 s/shard (17 min) [measured]
  (`notes/k6-ops.md` §2b-c).
- Engine defaults drift between versions: KV dtype `fp8_e5m2` (0.20.0 on v6e) -> `auto` = bf16 later; pin
  `kv_cache_dtype`, `block_size=128`, `num_gpu_blocks_override`, `max_num_seqs` and record them
  (`notes/playbook-src/mxu.md` L55-69).
- Reproducibility: greedy bitwise-deterministic at batch 1 (64/64) but 29.6 % exact-match run-to-run under continuous
  batching; FP8/INT8 serving gave 2 distinct reproducible outcomes with identical config (INT8 2046/2257 rows differ, FP8
  1853/2257); single outcome at `max_num_seqs=1` [measured] (`notes/playbook-src/ops-infra.md` incident 31;
  `notes/playbook-src/mxu.md` incident 14). Measure a same-config twin floor before comparing configs.
- Quantized checkpoints: legacy `quant_method=fp8` and static per-tensor FP8 MoE scales crash; no INT8 FusedMoE in
  tpu-inference 0.20.0; use compressed-tensors dynamic/per-channel FP8 (`notes/playbook-src/ops-infra.md` incident 20).
- MXFP4 in tpu-inference has never been exercised on <= v6 in CI ("not enough HBM" in the v6e matrices) [reported]
  (`notes/u4-vllm-tpu-state.md` L106).

## 4. Profiling

- XProf perf counters work on v6e (`advanced_configuration={"tpu_perf_counters": True}`; counts exactly linear in calls).
  Power needs `tpu_power_trace_level: 2`; a 0.3 s level-2 trace is ~224 MB, above a 200 MB parse cap (energy silently
  skipped once). Overview MXU % = 0.0 and utilization viewer empty (viewer matches exact device strings only)
  [measured 2026-10-21/22] (`notes/h3-mxu-misc.md` C14; `notes/playbook-src/mxu.md` incident 28).

## 5. Capacity history (spot; [reported] from watcher logs)

| Observation | Date | Evidence |
|---|---|---|
| `v6e-32` + `v5litepod-64` spot: 0 landings in 746 attempts combined (41 h); first landing 5.2 min after switching to `v6e-8` / `v5litepod-16` | 2026-08-23..25 | `notes/playbook-src/ops-infra.md` incident 1 |
| zone-EU-a `v6e-8`: mean pod life 21.3 h; zone-US-east: 77 pods, mean 0.5 h, longest 6.8 h (shorter than an 8 min setup in the median) | 2026-08-25..28 | incident 2; [private notes: spot-automation] §14 |
| On-demand v6e refused at admission ("Insufficient capacity") in every zone | 2026-10-12 | `notes/playbook-src/ops-infra.md` dead ends |
| US v6e spot preempted almost at once; only EU held | 2026-10 | `notes/playbook-src/mxu.md` incident 34 |
| EU `v6e-8` unavailable 2026-09-01, replacement host 09-03 (qwen-flash-v6e kept going via git + bucket + HANDOFF) | 2026-09 | `notes/playbook-src/qwen.md` A19 |

Rules that came out of this: ask for the smallest slice that fits; choose zones by measured mean pod life, not landing
rate, and never on 2 samples; one bucket per region (cross-continent copies cost tens of dollars/day,
[../ops/buckets-and-cost.md](../ops/buckets-and-cost.md)); every job idempotent, pushes on completion, and runs paired
comparisons back-to-back inside one job (`notes/playbook-src/ops-infra.md` incident 35).

## 6. Lessons from the v6e port attempt (qwen-flash-v6e)

Qwen3.8-Flash-Next-FP8 (185 GB MoE) on v6e-8 via vLLM + tpu-inference TorchAX plugin, 2026-08-28..09-04: 337 commits,
470 scripts, 367 tests in a week, **the full model never ran**; ~4 days on sub-ulp drift (best 4-layer max |dlogprob|
0.005) [reported] (`notes/playbook-src/qwen.md` A; `notes/METHODOLOGY.md` §1). Time-box sub-ulp chases to 1 day, run full
prefill early, keep probe infra smaller than model code. See [../case-studies/qwen-flash-v6e.md](../case-studies/qwen-flash-v6e.md).

## 7. Related

[tpu-v4.md](tpu-v4.md) (VMEM 16 MiB vs 128 MiB here: kernels tuned on v6e need v4 tiles), [v5e.md](v5e.md),
[../case-studies/mxu-numerics.md](../case-studies/mxu-numerics.md).
