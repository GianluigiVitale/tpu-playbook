# incidents/compiler-xla-compile/

Scope: XLA/JAX compile-layer failures: programs compiled live after READY, persistent compile caches and their keys,
dropped `astype` roundings (excess precision), rematerialization, `lax.cond` and other compile-time HBM/VMEM OOMs,
donated buffers and aliasing, layouts and hidden copies, XLA:TPU mislowerings, AOT/offline lowering, torch_xla program
caches. One file per incident, `<NNN>-<slug>.md`, template [`../../templates/incident.md`](../../templates/incident.md).
Same root cause seen in several projects = one entry listing every occurrence.

Mined 2026-12-02 from `ergo-private/notes/` (playbook-src/*, k1-k8, h1-h3, u1-u6, LESSONS, METHODOLOGY) and checked
against the source repos where cited. Search: `grep -l "symptom:recompile" *.md`.

| id | title | symptom tags | one-line rule |
|---|---|---|---|
| [001](001-serving-live-compile-launch-id-halt.md) | Multi-host serving halts with "different launch id" because programs compile live after warmup | hang, recompile, crash | Count backend compiles per serving step; AOT-compile every serving program on real producer outputs; no eager ops on device arrays in host code. |
| [002](002-persistent-cache-zero-hits-on-followers.md) | Copying rank 0's persistent compile cache to the other hosts gave 0 hits | recompile, slow | Compile caches are per process: every host writes its own dir, min compile time 0, count hits per rank. |
| [003](003-compile-cache-dir-key-hygiene.md) | Compile cache never reused (log lines in the key) or silently reused across flag profiles | recompile, slow, wrong-output, silent-failure | Key the cache dir on a clean hash of versions + patches + args + every compile-affecting env; never share across profiles. |
| [004](004-cache-key-hashes-pallas-source-locations.md) | Harmless refactors change JAX cache keys and program hashes | recompile, slow | Before JAX 0.11.0 Pallas line moves change the key; hash programs location-free and import from one fixed path. |
| [005](005-torch-xla-persistent-cache-never-deserializes.md) | torch_xla / libtpu 0.0.17 cache "hits" fail to deserialize and recompile | recompile, slow | A hit that recompiles is a miss: measure compile time after a hit before relying on a cache. |
| [006](006-hlo-dump-missing-backbone-cache-on.md) | HLO dump had no model backbone because the compile cache was on | silent-failure | Disable every compile cache when dumping HLO and read the effective XLA_FLAGS in-process. |
| [007](007-excess-precision-drops-astype-rounding.md) | XLA silently drops f32->bf16->f32 astype round trips | parity-mismatch, drift, silent-failure | Force required roundings with `lax.reduce_precision` (or excess precision off) and gate "values on the bf16 grid". |
| [008](008-lax-cond-arena-both-branches-compile-oom.md) | E1000 CompileTimeHbmOom: lax.cond reserves memory for its never-taken branch | oom-hbm | Dispatch prefill/decode statically per program, not via a runtime `lax.cond`; check `memory_analysis()` temps. |
| [009](009-involuntary-spmd-remat-logits-multihost-halt.md) | Multi-host core halt from an involuntary SPMD full rematerialization of the logits | crash, hang | Fail on "Involuntary full rematerialization"; pin logits/sampler `out_shardings` to producer and consumer layout. |
| [010](010-inner-donation-and-sharding-pin-inert.md) | Inner-jit donation and out_shardings pin did nothing for a 128K KV OOM | oom-hbm | Only the outermost donation counts and a sharding pin is not a layout pin; on fragmentation, shrink buffers. |
| [011](011-xla-kv-cache-copy-compile-time-oom.md) | Compile-time HBM OOM because XLA copies a whole shared/donated KV cache | oom-hbm | Compile the full program in capacity tests; write caches before reading them (or barrier-order) so updates stay in place. |
| [012](012-narrow-minor-dim-relayout-copies.md) | Minor dimension below 128 lanes causes whole-array relayout copies | oom-hbm, slow | Keep the lane dim of big or per-step arrays a multiple of 128; avoid flat reshapes of caches in the step. |
| [013](013-lax-scan-stacked-weight-slice-copies.md) | lax.scan over stacked layer weights copies each layer's weights every call | slow | Profile copy fusions; for Pallas consumers pass the stacked array and index the layer inside the kernel. |
| [014](014-long-seq-fusion-scoped-vmem-oom.md) | E1001 CompileTimeScopedVmemOom at long sequence from XLA fusion | crash | Break long-T fusions with shape-gated `optimization_barrier`s and prove other programs unchanged. |
| [015](015-sparse-prefill-chunk-compile-hbm-oom.md) | CompileTimeHbmOom for sparse prefill chunk 2048 at >=64K | oom-hbm | Compute compile-time transient memory per chunk size separately for each attention path. |
| [016](016-128k-program-compile-stall-hours.md) | Sparse 128K step program compiled single-threaded for 3.7 h | compile-timeout, hang | Arm a compile budget and judge progress by compiler CPU time, not log silence. |
| [017](017-unrolled-layer-program-compile-blowup.md) | Fully unrolled whole-model programs: slow compiles, compiler SIGKILLed | compile-timeout, slow, crash | Group layers into a few programs per layer kind (params as arguments) or scan; budget compile time per program. |
| [018](018-pageloop-masked-rmw-scatter-mislowering.md) | XLA:TPU v4 dropped sublane row-stripes writing a donated sharded paged cache | wrong-output, silent-failure | Write caches with one flat scatter/DMA and verify write coverage byte by byte at startup. |
| [019](019-headsplit-shard-map-mislowering.md) | Head-sharded shard_map around segment attend wrong on v4 at dcp=2, bit-exact on CPU | wrong-output, parity-mismatch | A/B each sharding trick alone on metal; CPU equivalence does not cover TPU lowering. |
| [020](020-debug-observer-changes-executable.md) | Debug callbacks and taps changed XLA fusion and the outputs | parity-mismatch, wrong-output | Accept a tapped value only if the instrumented run is bit-identical to the plain one. |
| [021](021-torch-xla-program-reuse-wrong-wiring.md) | torch_xla reused a compiled program for a differently wired graph | wrong-output, silent-failure | No Python branching between device tensors inside a compiled step; known-answer check at job end. |
| [023](023-program-per-microbatch-index.md) | One compiled program per micro-batch index filled chip memory | oom-hbm, recompile | Keep the number of compiled programs bounded; pass indices as data. |
| [024](024-lowering-records-miss-production-programs.md) | Offline lowering recorded 44/98 programs; CPU-device lowering dropped Mosaic kernels | silent-failure | Record programs from the production start-up path and lower with a TPU topology description. |
| [025](025-aot-compile-holds-libtpu-lockfile.md) | A CPU-only AOT compile held the libtpu lockfile and blocked a TPU job | chip-held, crash | Include `/tmp/libtpu_lockfile` holders in every idle probe; no AOT tools on a host about to run TPU work. |
| [026](026-jit-trace-host-read-tracer-error.md) | TracerArrayConversionError from host metadata reads under the runner's jit | crash | Write model code for the jitted runner: no host reads of metadata, ragged batches as masks. |
| [027](027-copy-census-misattributed-layout-fix-missed.md) | Layout fix for 186 KV-ring copies was bitwise and 1 % faster at b1 but left the census at 186: copies were lane-gather transposes, not the dot operand | slow | Record each copy's computation, fusion, op_name, producer and consumer before designing a layout fix. |

Cross-category notes: 018/019 also concern `numerics-parity`; 009 and the SPMD KV-cache all-gather it links concern
`collectives-sharding-perf`; 010/011/012 concern `loading-checkpoints-memory`; 014 relates to Pallas VMEM walls in
`kernels-pallas-mosaic`; 025 to `multihost-launch-runtime`.
