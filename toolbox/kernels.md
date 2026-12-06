# toolbox / kernels

This page lists Pallas kernels and the kits around them: the MXFP4 and FP8 grouped matmuls, sparse MLA, attention, the
order-pinned kernels, and the kits that reproduce, bisect and benchmark kernels. Repo keys and refs are in
[README.md](README.md).

Facts about v4 that every kernel here had to respect:

- **VMEM**: budget against the 16 MiB scoped VMEM. A public fused EP MoE kernel needed 35.39 MiB (glm #35).
- **No fp8 on the MXU**: Mosaic rejects fp8 matmul on v4 (deepseek #2). Decode FP8 and FP4 data to bf16 in the
  kernel, one tile at a time.
- **No dynamically indexed scalar VMEM load**: Mosaic on v4 cannot do it. Extract scales with a masked sum.
- **Write every output window**, including the forced empty grid row (glm #33).
- **Megacore**: run gates one chip per process, with megacore on.
- **Bounds checks are not enough**: `--xla_mosaic_on_device_checks=bounds` caught none of the pipeline races
  (qwen B4).

---

## TOOL-gmm-fp4: MXFP4 grouped matmul for TPU v4, with in-kernel decode

- **What**: `gmm_fp4(lhs[M,K] bf16, PackedExperts, group_sizes int32, *, tm=128, tn=None, group_offset=None,
  preferred_element_type=bf16, zero_unused_rows=False, vmem_limit_bytes=None,
  dimension_semantics=("parallel","arbitrary","arbitrary"), decode_cache=False, metadata=None, interpret=False)`.
  - The routed experts stay packed in HBM, as nibbles plus E8M0 scales.
  - The `fp4_bf16` decode is bit-exact.
- **Path**: FORK [private notes: tpu-inference fork] (580 lines), tests in the fork. Copies are in `ergo-private/notes/ref-u2/{gmm_fp4.py,gmm_fp4_test.py}`.
  Public copy (Apache-2.0, derived from upstream tpu-inference; docstring edits only):
  `ergo-tpu-v4-64/tests/fixtures/third_party/gmm_fp4.py`.
- **Maturity**: production. It served DeepSeek-V4.1-Flash on v4 [reported]:
  - 20 tests passed.
  - 300-390 µs per 16 experts × 11.8M weights at m ≤ 64.
  - In the V4.1 decode step, `gmm_fp4` took only 0.9 ms. The step was bound by DCN and host time.
- **Caveats**:
  - Some 256-wide tiles return wrong values on v4. Run an identity gate for every tile config.
  - Check E8M0 `0xFF` (NaN) **by byte**.
  - Packed nibble bytes `0x7F` and `0xFF` are legal data. The GLM FP8 loader rejected them, so do not reuse that
    check for MXFP4.
  - Pass the whole stacked array to the kernel and select the layer through metadata. Slicing per layer copies the
    weights (`notes/h3-mxu-misc.md`).
- **Incidents**:
  - deepseek #29: Pallas on v4 returns wrong values for some 256-wide tiles.
  - deepseek #30: choosing the expert format on v4 (fp4 SWAR decode vs int8 vs memory headroom).
  - deepseek #2: fp8 matmul rejected by Mosaic on v4.
  - deepseek #19: a flaky FP8-dequant crash at load in about 60 % of builds.
- **Evidence**: `notes/u2-other-repos.md` (gmm_fp4 section); `notes/LESSONS.md` §1 #2; `notes/h2-moe-qwen.md` §1.4.

## TOOL-mxfp4-fp32-parity-mode: hi/lo split for an fp32-exact MXFP4 GEMM (debug mode)

- **What**: The activation is split into bf16 hi and lo halves with `reduce_precision`. Two grouped matmuls run with
  f32 outputs, and their results are summed. MoE relative error fell from about 2e-3 to about 2e-6 [reported, TPU L1/L20].
  The bf16 serving path stays bit-identical.
- **Path**: MOE [private notes: deepseek-v4-port] §1 (method and logs). The implementation is in the
  V4.1 fork branches. Exact file: **UNVERIFIED**.
- **Maturity**: production. It was the fp32 parity mode in V4.1 P3.
- **Caveats**: A plain bf16 round trip was folded by XLA, which gave lo = 0. Use `reduce_precision`, and confirm that
  the compiled program changed.
- **Incidents**: deepseek #37 (the bf16 gap was missing activation quantization, not bf16 rounding).
- **Evidence**: `notes/k3-deepseek.md` §1.5; `notes/LESSONS.md` §8 #8.

## TOOL-glm-fp8-gmm: FP8 routed-expert Pallas kernels (decode and prefill panels)

- **What**:
  - **Decode** (`fp8_routed_projection`):
    - The leading grid size is traced, `(owned_slots, N/tn, K/tk)`, so unowned slots cost no grid step and no DMA.
    - Metadata comes in through scalar prefetch.
    - gate and up share one grid step.
    - The output is zero-initialised and aliased in.
    - Tiles are 256×256.
  - **Prefill**: M32 panels per owned local expert, built by `build_expert_panels`. The weight panel holds the full K
    in VMEM, and a `fori_loop` runs over K/128.
- **Path**: GLM `glm_tpu/kernels/fp8_grouped_matmul/{kernel,panel_kernel,panels}.py` @ `main 005cd6b3`.
- **Maturity**: production (GLM v1.0.x on the v4-64). Decoding inside the kernel, tile by tile, was the main win
  [reported]: per real layer, p50 went from 516.6/1160.9 ms (whole-matrix dequant) to 1.257/2.304 ms.
- **Caveats**:
  - `write_empty_slot=True` is mandatory. Without it, the real model produced zeros after the first token.
  - On v4, MoE decode is bound by VPU conversion, not by HBM: about 14 µs per M FP8 weight elements, and packed
    conversion was about 2.5 times slower.
- **Incidents**: glm #33 (the grouped routed-expert kernel left empty-owner output slots unwritten); glm #35 (a public
  fused EP MoE kernel did not fit v4 VMEM); glm #3 (an out-of-bounds kernel read caused a core halt).
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §6.

## TOOL-glm-sparse-mla: sparse MLA attention kernels

- **What**: The sparse MLA attention kernel, plus a partial kernel for split attention. Both expose `vmem_limit_bytes`.
- **Path**: GLM `glm_tpu/kernels/sparse_mla/{kernel,partial_kernel}.py`, names in `glm_tpu/kernels/names.py` @
  `main 005cd6b3`.
- **Maturity**: production (GLM).
- **Caveats**: Most of it is specific to GLM's DSA attention. Reuse the VMEM budgeting and the naming of programs, so
  each program can be identified in the HLO.
- **Incidents**:
  - glm #13: an fp8 KV cache hit a v4 Mosaic `arith.cmpi` compile bug.
  - glm #6: a head-sharded `shard_map` with segment attention was mislowered on v4.
  - glm #23: sparse attention lost to dense at 256K decode.
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §6-7.

## TOOL-dsv4-pallas-decode: DSV4 Pallas decode, tiling and VMEM-wall tests

- **What**:
  - A microbenchmark for the Pallas decode attention kernel.
  - `dsv4_comp_tiling_vmem_test.py` reproduces a VMEM wall seen on the pod on a single sub-cube chip, with the exact
    operand.
  - `dsv4_gmm_v4_tiling_test.py` checks the correctness of v4 tiling.
  - A smoke test at real dimensions.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production.
- **Caveats**: The kernel was 1.4-4.3 times faster at the core and 1.000 times end to end. Measure end to end before
  you invest in a kernel.
- **Incidents**: deepseek #21 (faster kernel, no end-to-end gain); deepseek #18 (long-context VMEM wall: comp_kv
  untiled); deepseek #1 (MLA v2 VMEM OOM on v4 in the q_nope transpose).
- **Evidence**: `notes/playbook-src/deepseek.md` incidents 18, 21 and "Tooling inventory".

## TOOL-v41-kernel-bench: v4 expert-format benchmark and wrong-tile repro

- **What**: `bench_kernels.py` benchmarks expert formats on v4: fp4 SWAR, int8 and bf16. The `nan_repro*.py` scripts
  reproduce the Pallas wrong-tile bug.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: reference.
- **Incidents**: deepseek #29; deepseek #30.
- **Evidence**: `notes/playbook-src/deepseek.md` "Tooling inventory".

## TOOL-kernel-bisect-kit: single-chip kernel repro, sweep and halt bisection

- **What**:
  - `repro_gdn_v3_war_halt.py` reproduces a write-after-read DMA race in `emit_pipeline`, which ends in
    `RuntimeUnexpectedCoreHalt`.
  - `gdn_mkvariant.py` and `run_gdn_bisect*.sh` generate kernel variants and bisect the halt.
  - `test_rpa_v3_v4.py` and `test_gdn_v3_v4.py` test the kernels on v4.
  - `env_v4_single_host.sh` sets up a single host.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production. It found and fixed the halt.
- **Caveats**:
  - Double-buffered aliased in/out refs race: `copy_in(i+1)` runs while `copy_out(i-1)` is in flight. The race needs 3
    or more pipeline steps. Bounds checks catch nothing.
  - Use separate in and out windows.
- **Incidents**: qwen B4 (GDN v3 core halt); qwen B2 (RPA v3 has no v4 case: `Unsupported tpu_version=4`); qwen B3 (GDN
  v3 VMEM OOM).
- **Evidence**: `notes/LESSONS.md` §2 #5; `notes/METHODOLOGY.md` §3 #36.

## TOOL-q27-gdn-window / TOOL-q27-w8a16: GDN spec window and int8 weight path

- **What**:
  - `gdn_window.py` is an fp32 JAX GDN recurrence for the speculative-decoding verify windows.
  - `w8a16_pallas.py` and `w8a16_microbench.py` implement and benchmark int8-weight / bf16-activation matmuls on v4.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production (`gdn_window`); working (W8A16).
- **Caveats**:
  - int8 weights gave only about 1.2 times the speed at token buckets below 8, and 2 times at 8 or more [reported,
    `serve_v4.sh` comment].
  - W8A8 does not compile on v4.
  - Integer quantization must round to nearest, not truncate.
- **Incidents**: qwen B14 (int8 truncated instead of rounding); qwen B15 (the W8A16 quality gate failed); qwen B6.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-pallas-order-kernels: order-pinned Pallas matmul kernels with CPU oracles

- **What**: Order-pinned matmul kernels with 128 and 256 lanes. They come with CPU oracles, a cost measurement
  (`pin_cost.py`), real-model pinning (`fullwidth_real_pin.py`) and Mosaic dumps.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: research (stable). 556/556 runs were equal to the oracle [reported].
- **Evidence**: `notes/playbook-src/mxu.md` "Tooling inventory".

## TOOL-pinned-numerics: debug building blocks for bit-reproducible paths

- **What**:
  - fixed-order sums: `fixed_sum` (L94);
  - Newton iterations: `rsqrt_newton` (L83) and `recip_newton` (L74);
  - `exp_fixed` (L60);
  - `rmsnorm_pinned` (L122);
  - `pinned_allreduce` (L274);
  - float64 host RoPE tables with sha256: `rope_inv_freq_f64` and `rope_cos_sin_table`;
  - `sha256_array` and `f32_to_bf16_bits`.

  `pinserve_rpa.py` shows how to patch an installed pip kernel safely: read the file, check the wheel sha256, patch
  exact text sites, exec the result as a new module, and assert the config at trace time.
- **Path**: SD [private notes: mxu-numerics]. The pure-JAX originals with the
  ulp sweep are in ART [private notes: mxu-numerics] (`fixed_sum` L684, `exp_fixed` L710, `recip_newton` L723,
  `rsqrt_newton` L730, `silu_f32` L753; host RoPE `inv_freq_det` L288, `rope_tables` L313; transcendental sweep
  `sweep_inputs` L2076, `ulp_err` L2125, `ulp_stats` L2134, `stage_sweep` L2193)
  - **Measured** (float64 reference, jax 0.11.0 / libtpu 0.0.44): `exp_fixed` (Cody-Waite + degree-7, f32 +,-,x, floor
  and integer bit ops; 0 below -87) max 1.15 ulp, 99.999 % within 1 ulp, identical on v4/v5e/v6e; replacement rsqrt
  1.39 ulp, reciprocal 1.48 ulp; native v4 exp 83.4 ulp (`XablExp*`, `XablRsqrtRep*`, `XablRecipRep*` in ART [private notes: mxu-numerics]). Use `exp_fixed` in parity/debug mode to tell a router near-tie
  from a bug.
- **Maturity**: research. It backed a pre-registered PINSERVE result.
- **Caveats**: These blocks are for debugging only. They cost performance.
- **Evidence**: `notes/k5-mxu.md` §4; `notes/METHODOLOGY.md` §3 #19.

## TOOL-mxu-probes: MXU arithmetic and order probes, and emulators

- **What**:
  - Arithmetic probes: accumulator width, rounding, FTZ and formats.
  - Cross-pass order tracers: block, group, M dependence, and serving K-windows (`--window-lanes`).
  - f32 precision modes, int8/fp8 dot exactness, and row-tile invariance.
  - Bit-level emulators.
- **Path**: SD [private notes: mxu-numerics].
- **Artifact copies** :
  - order/batch tracer probes [private notes: mxu-numerics]: place +1, -1 and 2^-30 in chosen K blocks and
    read the compiled addition order (and its M dependence) with no fitted model;
  - [private notes: mxu-numerics] (+ [private notes: mxu-numerics]): per-output row-tile / M invariance at
    serving shapes, incl. fused epilogues and a K-window audit;
  - [private notes: mxu-numerics]: HIGH/HIGHEST breadth with bf16-exact vs random-low-bit operands;
  - bit-exact CPU emulator of the bf16 DEFAULT dot: [private notes: mxu-numerics] (`simulate`, `ref_sim`,
    `models_for_K`), refined group rule [private notes: mxu-numerics] (`GroupSumVariant`, `predict_bits`); per-row
    agreement on real Llama operands 99.3-99.9 %; a classifier, not a gate;
  - device-partial oracle [private notes: mxu-numerics] `chunk_oracle_bits` L380 (XLA dot per K chunk, rows padded to >= 8,
    host f32 adds in ascending K via `F32SeqCombiner` L184): a bitwise oracle for Pallas kernels;
    `build_ordered_matmul` L329 builds ordered-sub-dot kernels.
- **Maturity**: research. The probes were used on 3 TPU generations. The emulators are limited in scope.
- **Incidents**: mxu #31 (with f32 HIGH or HIGHEST, generations differ where DEFAULT agrees); ops-infra #39 (hardware
  spec errors in a TPU design doc).
- **Evidence**: `notes/playbook-src/mxu.md` "Tooling inventory"; `notes/k5-mxu.md`.

## TOOL-ergo-kernels: Ergo MXFP4 group matmul and attention kernels (production)

- **What**:
  - `mxfp4_group_matmul` follows `gmm_fp4`: the group extent is traced through scalar prefetch, the output is
    zero-aliased, the empty group is always written, and the default grid order is `(N/tn, groups, K/tk)`.
  - The attention kernels are Pallas flash decoding over the global cache, with a traced grid of flattened
    (slot, kv-block) pairs, and a causal flash prefill.
  - `scripts/tpu/gate_mxfp4.py --cpu-smoke` runs in interpret mode.
- **Path**: ERGO `ergo_tpu/kernels/mxfp4/{api,configs,format,kernel,panels,xla}.py`,
  `ergo_tpu/kernels/attention/{api,configs,decode,prefill,xla}.py`,
  `scripts/tpu/{gate_mxfp4,bench_mxfp4,gate_attention,gate_cache_write}.py`.
- **Maturity**: used on the pod (2026-12-03: MXFP4 gate r2 PASS 100/100 on TPU, identity exact + f64 forward-error
  bound; the kernels serve the full model).
- **Evidence**: module docstrings; `ergo-tpu-v4-64/docs/DESIGN.md` §5.
