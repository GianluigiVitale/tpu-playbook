# incidents/kernels-pallas-mosaic/

Scope: Pallas/Mosaic kernel failures and limits: wrong results for some tiles, OOB reads, unwritten (empty) grid rows,
VMEM limits and estimators, DMA races, fp8/int8 support on v4, Mosaic layout and legalization errors, interpret mode vs
TPU, kernels that are correct but slow. Template: [../../templates/incident.md](../../templates/incident.md).
Mined 2026-12-02 from `ergo-private/notes/` (playbook-src, k*, h*, u*, LESSONS, METHODOLOGY) and confirmed
against the original repos; duplicates across projects are merged into one entry that lists every occurrence.

Tag note: the vocabulary has no compile-error or VMEM symptom, so compile-time failures (Mosaic rejects, VMEM OOM at
compile) are tagged `symptom:crash`. Search by the exact error string first (`grep -rn "E2001\|arith.cmpi\|vmem" .`).

| id | title | symptom tags | one-line rule |
|---|---|---|---|
| [001](001-oob-read-ahead-core-halt-at-kv-block-boundary.md) | Core halt (E0200) at kv_len 512 from an OOB VMEM read-ahead in a Pallas KV-pack loop | crash, hang | A halt at kv_len % block == 0 is an off-by-one read-ahead: sweep block-1/block/block+1 in interpret mode on CPU before metal. |
| [002](002-emit-pipeline-input-output-dma-race-core-halt.md) | Core halt after 3+ pipeline steps from a DMA write-after-read race on a double-buffered INPUT_OUTPUT window (GDN v3) | crash | Never alias in/out through one double-buffered `emit_pipeline` window; bisect halts by disabling DMAs one at a time, one process per case. |
| [003](003-empty-grid-row-output-window-not-zero.md) | Forced empty grid row never wrote its output window; aliased zero buffer was not zero on TPU | wrong-output, silent-failure | Write every output block on every grid path; gate with an all-empty group on TPU and assert exact zeros. |
| [004](004-v4-pallas-wrong-results-256-wide-tiles.md) | Plain bf16 Pallas matmul on v4 returns 10-97% wrong outputs for some 256-wide tiles (unresolved) | wrong-output, silent-failure | Bit-exact identity check (x = I) per kernel tile config on TPU before use; prefer tiles >= 512. |
| [005](005-mosaic-e2001-fp8-int8-matmul-rhs-rejected-on-v4.md) | E2001: Mosaic on v4 rejects fp8 and int8 matmul operands | crash | Widen every sub-bf16 operand to bf16 in VMEM before a Pallas dot on v4; int8 matmul only through XLA. |
| [006](006-mosaic-arith-cmpi-on-8bit-values-v4.md) | `arith.cmpi` legalization failure: fp8 converts and 8-bit select/mul do not lower in Mosaic on v4 | crash | No 8-bit compare/select/mul or direct fp8 `astype` in v4 kernels: bitcast to int32 and do integer bit manipulation; read the MLIR `loc`. |
| [007](007-vmem-oom-v5-v6-sized-kernel-tiles-on-v4.md) | Kernels and tiles from v5e/v6e-era code overflow v4's 16 MiB VMEM | crash | VMEM admission compile on v4 at every bucket; device_kind-gated tiles; per-shape v4 tile table. |
| [008](008-vmem-estimators-under-count-scoped-vmem-on-v4.md) | CompileTimeScopedVmemOom by a few percent: VMEM estimators and the 0.7x heuristic under-count | crash | Treat VMEM estimates as lower bounds; raise the fraction per kernel and re-verify; admit by real compile. |
| [009](009-rpa-v3-notimplementederror-tpu-version-4.md) | RPA v3 `NotImplementedError: Unsupported tpu_version=4` (vLLM-TPU does not serve on v4) | crash | Check the attention kernel's supported tpu_version before planning v4 serving; add a measured v4 tile case. |
| [010](010-vmem-wall-from-context-sized-untiled-operand.md) | Long-context warmup VMEM OOM: a decode kernel loaded a context-sized operand untiled | crash | Tile every context-scaled operand on a leading grid axis; compile at max context; reproduce on one chip. |
| [011](011-mosaic-sigabrt-layout-check-relayout-in-kernel.md) | Hard SIGABRT `layout.h:268 rem==0` from an in-kernel [1,k]->[k,1] relayout | crash | No in-kernel row/column relayouts: lane-broadcast masks, host padding, leading-axis tiles, lane tiles multiple of 128. |
| [012](012-mosaic-no-dynamically-indexed-scalar-vmem-load-v4.md) | Mosaic on v4 cannot do a dynamically indexed scalar VMEM load | crash | Per-block scalars via SMEM scalar prefetch, or an aligned 8x128 tile plus masked select in registers. |
| [013](013-global-matmul-precision-highest-breaks-mosaic.md) | "Bad lhs type" when JAX default matmul precision is `highest` globally | crash | Pin precision and `preferred_element_type` on every in-kernel dot; `highest` only on the XLA reference path. |
| [014](014-xla-elides-bf16-rounding-of-pallas-output.md) | XLA silently drops the bf16 rounding of a Pallas kernel's f32 output (excess precision) | parity-mismatch, silent-failure | Force required roundings with `lax.reduce_precision` (or disable excess precision); check exact-tie rates. |
| [015](015-mosaic-k256-dot-split-changes-accumulation-order.md) | In-kernel K=256 dot on v4/v5e is not bit-identical to XLA (acc + (d_lo + d_hi)) | parity-mismatch | Bitwise vs `jnp.dot` on v4 only with 128-deep ascending f32 K steps; otherwise ulp tolerance. |
| [016](016-fused-ep-moe-pallas-kernel-drift-at-ep1.md) | Fused EP MoE Pallas kernel 0.0155 off a dense reference at expert-axis size 1 | drift, parity-mismatch | Localize drift with same-input component swaps; do not trust fused kernels at degenerate mesh sizes. |
| [017](017-pallas-interpret-mode-differs-from-tpu.md) | Pallas interpret mode hides unwritten windows and native bitcasts and cannot run production shapes | silent-failure, wrong-output, oom-host, segfault | Interpret mode for OOB/boundary sweeps and small semantics only; DMA, aliasing, bitcasts, VMEM and real shapes are TPU gates. |
| [018](018-pallas-int8-byte-load-widening-slow-on-v4.md) | Pallas int8 weight kernels 5x slow on v4: byte loads/widening dominate | slow | Use int32 containers with integer unpacking, or XLA's fused s8 dot; benchmark against XLA first. |
| [019](019-megacore-single-parallel-grid-step-2x-slow.md) | Kernel 2x slower when its only "parallel" grid axis had one step (one TensorCore idle) | slow | Give each kernel a "parallel" axis with an even step count >= 2; microbenchmark with megacore on. |
| [021](021-stale-packed-tile-layout-decodes-silently-wrong.md) | Packed weight cache built with a stale tile size decoded silently wrong | wrong-output, silent-failure | Record kernel layout params and source rev in any packed cache; refuse a mismatch at load. |
| [022](022-standalone-equal-kernel-differs-in-model.md) | Pallas matmul bitwise equal to XLA standalone (24/25 shapes) changed in-model logits at 100% of positions (excess precision + fusion context) | parity-mismatch, silent-failure | Never infer in-model equality from standalone kernel equality; force output roundings and compare per-op checksums in the compiled model. |

Related incidents rooted elsewhere (file them in their own category, not here): XLA `CompileTimeScopedVmemOom` from
long-sequence fusion (compiler-xla-compile), XLA v4 "pageloop" row-stripe drops in donated paged caches
(compiler-xla-compile), Pallas kernel source lines/paths in the JAX compile-cache key and HLO hashes
(compiler-xla-compile), DCP block size multiplied twice (serving-api-engine).
