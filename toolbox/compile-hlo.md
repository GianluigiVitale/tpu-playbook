# toolbox / compile, AOT and HLO census

These tools check the TPU program set before pod time and enforce it at serving time. They compile ahead of time on
CPU against the real TPU topology, lower TPU programs on CPU, run census property tests and HLO admission checks, and
detect live compiles. Repo keys and refs are in [README.md](README.md).

They exist because CPU tests pass while the accelerator runs something else, which was the GLM study's thesis. Most
silent v4 faults were visible in the program (collective counts, buffers, layouts, compiles after READY) before they
were visible in tokens.

---

## TOOL-cpu-aot: AOT-compile for the real v4 topology on CPU, without chips

- **What**: The recipe:
  1. Set `JAX_PLATFORMS=cpu`.
  2. Get the devices from `jax.experimental.topologies.get_topology_desc("v4:2x4x4", "tpu",
     chip_config_name="megacore").devices`.
  3. Build the mesh from `d.coords`.
  4. Run `jit(...).lower(ShapeDtypeStruct with NamedSharding).compile()`.

  The result is the real optimized TPU HLO plus `memory_analysis()`. It catches VMEM overflow and HBM overflow, which
  plain CPU lowering does not.
- **Path**: HE [private notes: glm-5.x] (457 lines), with `lowering/{scan.py,roles.toml,audit.py,stability.py,receipt.py}`. JG has the same files plus `lowering/README.md`.
- **Maturity**: research. The measurements are strong:
  - On a 16-chip v5e with 4 hosts, CPU AOT and the real slice agreed for 98/98 programs: StableHLO equal, and
    `memory_analysis()` equal [measured, `notes/k2-glm-research.md` §2].
  - The v4 `2x4x4` megacore target compiled 98/98 programs with 0 errors in 453-516 s on a v5e host's CPUs. The slowest
    single compile took 16-29 s [measured].
- **Caveats**:
  - It needs libtpu installed, and it **holds `/tmp/libtpu_lockfile`**. Never run it on a host with a live TPU job.
    MaxText's AOT needed `ALLOW_MULTIPLE_LIBTPU_LOAD=1`.
  - Whether it runs on a non-TPU Linux box is UNVERIFIED.
  - Record the programs from the **production start-up path**. A builder-only lowering saw 44 of 98 programs and missed
    every weight-decoder program (`notes/LESSONS.md` §8 #25).
  - Optimized HLO from CPU AOT and from the slice differs as raw text (0/98 digests equal). It agrees only after
    normalisation (TOOL-hlotext).
- **Incidents**:
  - deepseek #18: long-context VMEM wall.
  - glm #14: sparse prefill chunk 2048 hit a compile-time HBM OOM at 64K or more.
  - glm #12: 128K failed on fragmentation.
  - qwen B3: GDN `CompileTimeScopedVmemOom`, 11.44 MiB needed vs 11.20 MiB allowed.
  - qwen D4: `lax.cond` reserves arena memory for both branches.
  - mxu #27 / ops-infra #25: compile-time VMEM OOM on v5e.
- **Evidence**: `notes/h1-glm-family.md` item 37; `notes/k2-glm-research.md` §2; `notes/k1-glm-main.md` §C5;
  `notes/METHODOLOGY.md` §3 #2.

## TOOL-hlotext: optimized-HLO normaliser and location-free fingerprints

- **What**:
  - `hlotext.py` (327 lines) drops debug locations, sorts the backend-config keys, renames by order and decodes Mosaic
    bodies, so programs from different hosts and from CPU AOT can be compared.
  - `capture.py` captures the program set from a multi-host run.
  - `eqtpu/locfree.py` and `kernelcanon/canon.py` print StableHLO and Mosaic without locations.
  - W20 [private notes: glm-5.x] is an independent re-check.
- **Path**: HE [private notes: glm-5.x];
  W20 [private notes: glm-5.x].
- **Maturity**: research. It was validated across 4 hosts and CPU AOT.
- **Caveats**:
  - **Mosaic kernel bodies embed the absolute source path**. The same code at a different path gives different hashes
    on exactly the Pallas programs (log entry). Stage to an identical path on every host, or hash a location-free form.
  - A jax patch release changes kernel serialisation. Re-record goldens for every jax pin.
- **Incidents**: glm #38 (the JAX 0.10.1 compilation cache key hashed source locations).
- **Evidence**: `notes/h1-glm-family.md` item 36; `notes/METHODOLOGY.md` §3 #2-3.

## TOOL-norm-program-text: location-free HLO / Mosaic fingerprint with MLIR bytecode decoding

- **What**: `norm_program_text(t)` turns an HLO or Mosaic dump into a location-free text: it strips op metadata and the
  HLO debug sections, normalises source and site-packages paths, and replaces each base64 Mosaic kernel body by
  `mlir_bytecode_digest(b)`, a sha256 over the decoded MLIR bytecode **with its string table parsed**, so a different
  checkout path or path length does not change the hash (falls back to a path-normalised raw hash). Use it for
  program-identity consensus across hosts (same program on all 8 hosts?) and to prove "plain == instrumented" or
  "dump flags changed nothing" before trusting a run.
- **Path**: ART [private notes: mxu-numerics] (`mlir_bytecode_digest` L377, `norm_program_text` L423)
  Stdlib only, CPU.
- **Maturity**: research. Used by the artifact's TPU re-measurement compare step.
- **Caveats**: It normalises text, it does not canonicalise: renamed instructions or a reordered parameter list still
  differ (use TOOL-hlotext or `norm_softmax_lowering.py`'s multiset keys for that). A jax patch release changes kernel
  serialisation; re-record goldens per jax pin.
- **Incidents**: [xla-020](../incidents/compiler-xla-compile/020-debug-observer-changes-executable.md) (instrumentation
  changed the executable), [proc-029](../incidents/process-agents-evaluation/029-artifact-reproducer-false-fails.md)
  (path-dependent hashes gave false FAILs).
- **Evidence**: [private notes: mxu-numerics reproduction evaluation] §3 (location-free fingerprint row).

## TOOL-glm-equivalence: graph-equivalence harness (CPU lowering of every TPU program)

- **What**: `python -m tools.equivalence check` lowers every production program for TPU on the CPU host with
  `jitted.trace(*abstract_args).lower(lowering_platforms=("tpu",))`. It normalises the StableHLO, digests it and
  compares the digests with the baselines in `tests/golden/data/*.json`. Gates G1 to G14 cover:
  - programs, CPU32 execution goldens and checkpoint identities;
  - import closure, trace closure and wire formats;
  - a mutation self-test;
  - `authenticity`, a decoded comparison against the programs the fleet actually compiled.
- **Path**: GLM `tools/equivalence/` (README with commands; `lowering.py`, `normalize.py`, `gates.py`, `selftest.py`,
  `authenticity.py`, `budget.py`, `compare_run.py`), tests `tests/golden/` @ `main 005cd6b3`.
- **Maturity**: production. It was used for the release refactor: the program set was unchanged, 9/9 programs and
  1,062/1,062 Pallas kernels were equal on TPU [reported, `notes/u1-glm-tpu-methodology.md` §11].
- **Caveats**:
  - CPU lowering never runs the XLA:TPU compile, so libtpu and compiler changes still need a TPU (or TOOL-cpu-aot).
  - The full gate machinery is overkill for a new port. Copy the idea, a roughly 2-minute TPU-lowering check on CPU
    before pod time. Also trace the full program set on 32 fake CPU devices
    (`XLA_FLAGS=--xla_force_host_platform_device_count=32`; about 2 min, no weights).
- **Incidents**: glm #21 (torchax interception escaped `DisableTorchFunction`, and the CPU tests could not see it);
  glm #39 (coding agents re-recorded golden files to make CI pass).
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §11; `notes/k1-glm-main.md`; `notes/playbook-src/glm.md` "Tooling
  inventory".

## TOOL-dassert-census: census property tests on traced programs

- **What**: There is one test per fault class. Each asserts a literal census of one primitive family, measured once,
  over the `make_jaxpr` of a depth-reduced model at real width. The families are:
  - collectives by scope x kind x axis x count;
  - Pallas grids, aliases and predicates;
  - rounding points and float literals;
  - donation and sharding specs.
- **Path**: HE [private notes: glm-5.x] (`test_program_structure.py`, `test_guards.py`, `test_kernels.py`, `test_kv_cache.py`,
  `test_launcher.py`, `test_layer_numerics.py`, `test_routing_topk.py`, `test_wire.py`, ...). A second copy is in
  [private notes: glm-5.x].
- **Maturity**: research. Its numbers:
  - 10 files, 2,855 lines, 45 tests and 171 items.
  - 36 s and 1.15 GB RSS per run.
  - About 2 engineer-days to build.
  - It cut the share of device faults that CPU tests miss from 41 % to 25.6 % [measured, study].
- **Caveats**: Census literals are model-specific. Re-measure them after any intentional change, and review the change
  instead of re-recording blindly (glm #39).
- **Evidence**: `notes/k1-glm-main.md` §C1; `notes/k2-glm-research.md`; `notes/LESSONS.md` §8 #22;
  `notes/METHODOLOGY.md` §3 #1.

## TOOL-perf-op-census: static per-layer op census in CI

- **What**: It counts, per layer kind, the psum and all_gather ops, the Pallas launches (static and executed), the grid
  steps, and the `lax.cond` and sort ops. It counts them in the jaxpr and in the compiled CPU HLO, on cpu32 in CI.
- **Path**: GLM `tools/perf_op_census.py` @ `9dedce4b` (branch `perf/reference-lowhanging-fruit-20260919`).
- **Maturity**: research. It found 1,341 psums per step in the frozen build, against 741 [reported].
- **Caveats**: The per-layer counts become the collective-admission budget. The Ergo target is 2-3 collectives or fewer
  per layer.
- **Incidents**: glm #24 (TP-32 decode was collective-bound by 75 tiny MoE combines); glm #25 (fewer "all-reduce"
  events, more physical reductions).
- **Evidence**: `notes/h1-glm-family.md` item 33.

## TOOL-hlo-admission: HLO parser and collective admission

- **What**: `parse_hlo_module` (349 lines) parses the module once and indexes its computations.
  `check_hlo_collectives` admits or rejects the program by its collectives, and `admission.py` also runs memory
  admission.
- **Path**: GLM `glm_tpu/runner/hlo_utils.py`, `glm_tpu/runner/admission.py` @ `main 005cd6b3`.
- **Maturity**: production (GLM release).
- **Caveats**:
  - Index the computations once. Rescanning a 173,829-instruction module for each reducer took 163.6 s, and indexing
    once took 25.9 s [measured].
  - `while` liveness must include both the cond and the body roots.
  - The `to_apply` callees of reduce, sort and scatter carry real arithmetic.
  - TPU optimisation erases `optimization_barrier` names. Attribute ops by the components of their `op_name` path.
- **Evidence**: `notes/h1-glm-family.md` items 34-35.

## TOOL-hlo-dcn: attribute each collective to its source file:line

- **What**: For each cross-slice send in a compiled multi-slice step, it reports the payload shape, the reduce op and
  the value's source. It finds the source by walking operands back through bitcast, copy and reshape to the first
  instruction that carries metadata (`op_name` + `source_file:line`).
- **Path**: FORK [private notes: tpu-inference fork] (71 lines). A verbatim copy is in
  `ergo-private/notes/ref-h2/hlo_dcn.py`.
- **Maturity**: production (V4.1 perf lane).
- **Caveats**: It is written for megascale send/recv. Use the same walk on all-reduce and all-gather to build a
  per-source-line collective admission report.
- **Incidents**: deepseek #38 (Head-TP placement split the contraction dim, giving bf16 partial all-reduces).
- **Evidence**: `notes/h2-moe-qwen.md` §1.4.

## TOOL-compile-observer: live-compile detector (`ExecutableCompileObserver`)

- **What**: It hooks `jax._src.compiler.backend_compile_and_load` and counts backend compiles for each serving step,
  per program name. Its modes are count, raise and traceback, and it splits init compiles from serving compiles. The
  traceback mode named the exact call site of each racer, for example `unpack_arrays -> jnp.split`.
- **Path**: FORK [private notes: tpu-inference fork] (class), `tpu_inference/runner/tpu_runner.py` (env gate
  `DSV4_OBSERVE_COMPILES[=trace]`), test `tests/runner/test_executable_compile_observer.py`. The
  feature first landed in a fork commit (2026-06-19, "PR-10"), on a fork branch.
- **Maturity**: production. It is a proven diagnostic. Fixes guided by it took live compiles from 9 to 5, 2, 1 and
  then 0, by precompiling with the real layouts.
- **Caveats**:
  - `ForbidCompile` and `VLLM_XLA_CHECK_RECOMPILATION` check the lowering cache. They are blind to a lowering hit
    that is also a backend-compile miss.
  - `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` made things worse: a fatal core halt.
  - Raising timeouts does nothing.
- **Incidents**: deepseek #14 (the "different launch id" halt on worker-3 was really a staggered live compile, about
  21 s across 8 hosts); deepseek #15 (precompile on a dummy input does not match the serving executable).
- **Evidence**: `notes/h2-moe-qwen.md` §1.2; `notes/k3-deepseek.md` §4; `notes/METHODOLOGY.md` §3 #23.

## TOOL-compile-cache-mh: persistent compile cache that works on every host, keyed by config

- **What**:
  - `_cache_write_on_every_host` monkeypatches `jax._src.compiler._cache_write` so that every process writes its own
    cache, not only process 0.
  - `install_compile_cache_monitor` counts hits and misses with `jax.monitoring` listeners.
  - The Q27 launcher keys the cache **directory** by a sha of the versions, the patch set, the args and every env knob
    that affects compilation.
- **Path**: FORK [private notes: tpu-inference fork] L591 (`install_compile_cache_monitor`), L627
  (`_cache_write_on_every_host`); Q27 [private notes: Qwen3.8-27B] L127-135.
- **Maturity**: production.
  - V4.1: cold, 133 programs compiled in 1,615 s. Warm, 117 of 121 programs hit and compile took 25 s. TTFT went from
    213 s to 29.8 s [reported].
- **Caveats**:
  - Set `jax_persistent_cache_min_compile_time_secs=0` and `jax_persistent_cache_min_entry_size_bytes=-1`.
  - Once a cache from another flag profile was silently reused. It cost 12.3 quality points, with no error (Q27).
- **Incidents**:
  - deepseek #35: 0 hits on the followers.
  - qwen B12: log lines leaked into the cache key.
  - glm #38: the cache key hashed source locations.
  - ops-infra #29: the libtpu 0.0.17 cache never hit.
  - qwen A7: an HLO dump had no backbone because the compile cache was on.
- **Evidence**: `notes/h2-moe-qwen.md` §1.3; `notes/METHODOLOGY.md` §3 #35.

## TOOL-backend-scan: static scan for backend queries in program builders

- **What**: It scans the source, with roles defined in `roles.toml`, for builder code that queries the backend at trace
  time, for example `jax.devices()` or `default_backend()`. Such code makes the CPU lowering differ from the TPU
  program.
- **Path**: HE [private notes: glm-5.x].
- **Maturity**: research.
- **Evidence**: `notes/METHODOLOGY.md` §3 #7.

## TOOL-devvar-gloo: device-varied CPU execution and 8-process gloo rehearsal

- **What**:
  - `devvar/` runs the same program under different CPU device counts and compares the results.
  - `multihost/run.py` rehearses the 8-process multi-host run on CPU over gloo, and gathers the HBM of each chip
    (`install_memory`).
  - [private notes: glm-5.x] is a one-bad-chip vote probe.
- **Path**: HE [private notes: glm-5.x] (L106-125, L160-190), [private notes: glm-5.x].
- **Maturity**: research.
- **Evidence**: `notes/METHODOLOGY.md` §3 #4-6.

## TOOL-lowering-dumps: HLO, Mosaic and LLO dumps with structural checks

- **What**:
  - `m1_lowering_dump.py` dumps HLO, Mosaic and LLO for a program.
  - `llo_reduction_structure.py` runs LLO checks V1-V7, including following `vor.u32`.
  - `hlo_dump_vllm.sh` audits the HLO shapes of the vLLM engine.
  - `norm_softmax_lowering.py` compares a standalone program with the same op in-model. Its HLO canonicalisation uses
    the computation multiset, parameter-order-insensitive keys, convert round trips and bf16-in-f32 ops.
- **LLO K-order parser** (`llo_reduction_structure.py`, stdlib, CPU): from `--xla_jf_dump_llo_text` dumps it traces
  the straight-line dataflow of each matmul fusion: splits MXU work into weight sets, decodes which K rows each set
  loads, maps every `vpop.f32.mrf` to its matmul, classifies every `vadd.f32` (accumulator + newer pop, pop + pop, in or
  out of K order) and checks that each output vreg is a left-linear ascending-K chain (expected `vadd.f32` count =
  vregs x (K steps - 1)). Part B does the same for Pallas order-pin kernels (Mosaic `tpu.matmul` split, e.g. v4's
  `acc + (d_lo + d_hi)` at K = 256). Use it to verify a kernel's K accumulation order from dumps alone.
- **Path**: SD [private notes: mxu-numerics]; also ART [private notes: mxu-numerics].
- **Maturity**: research (stable within the MXU study).
- **Caveats**: tpu-inference rewrites `XLA_FLAGS`. With the JAX compile cache on, an HLO dump can miss the backbone
  entirely. LLO traps: the pass number of `final_bundles` varies (71 vs 72), so select passes **by name**; dump ids are
  wall-clock, so match files as `<id>-fusion-NN-...`; libtpu writes some LLO files after `compile()` returns, so
  per-shape snapshot counts depend on timing; a decoder field that always printed `[0,1]` was an artifact
  (ART [private notes: mxu-numerics] header, [private notes: mxu-numerics]). Dump flags changed 0 of 97 outputs (`NdDumpDiffer`).
- **Incidents**: qwen A7; mxu #20 (a clean-room probe that does not match the serving shapes); qwen A6 (debug callbacks
  change XLA fusion).
- **Evidence**: `notes/k5-mxu.md` §4; `notes/playbook-src/mxu.md` "Tooling inventory".

## TOOL-pinserve-coverage: no-silent-fallback coverage report

- **What**: At trace time it accounts for which ops took the intended path and which fell back. `check_report`
  (L165-221) exits 3 on any fallback. Each numerics flag must change the compiled program. An "fp32 head" flag once
  gave bf16 to every digit.
- **Path**: SD [private notes: mxu-numerics] (`install`, `report`, `check_report`) @ `main c9336302`.
- **Maturity**: research. It backed a pre-registered PINSERVE result.
- **Incidents**: glm #44 (default matmul precision silently ran FP32 dots as bf16 MXU passes); deepseek #9
  (`MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` looked right and was numerically wrong).
- **Evidence**: `notes/LESSONS.md` §8 #29; `notes/METHODOLOGY.md` §3 #18.

## TOOL-ergo-compile-hlo: Ergo AOT compile with memory and HLO admission (production)

- **What**:
  - `compile.py` compiles ahead of time with a persistent cache, memory admission, HLO admission and lazy
    compilation.
  - `hlo_checks.py` checks collective counts, axes and bytes per layer. It rejects copies and transposes of weight or
    cache buffers in the decode loop, lints f32-operand dot precision and checks temp sizes.
- **Path**: ERGO `ergo_tpu/runtime/{compile,hlo_checks}.py`, tests `tests/runtime/test_hlo_observe_compile.py`.
- **Maturity**: used on the pod (2026-12-03/04: every startup compile; the census admission rejected a decode_b16
  program with weight-sized copies, [xla-027](../incidents/compiler-xla-compile/027-copy-census-misattributed-layout-fix-missed.md)).
- **Evidence**: module docstrings; `notes/h2-moe-qwen.md` §4; `notes/METHODOLOGY.md` §2-3.
- **Pitfalls** (2026-12-04, [xla-027](../incidents/compiler-xla-compile/027-copy-census-misattributed-layout-fix-missed.md)):
  the `kv_copy` admission error lists at most 10 copies (`bad[:10]`), so its text is not a count; an exact-shape
  match misses permuted-shape and in-fusion relayouts. Before designing a layout fix, read the post-run census forms
  (`ring_layout_census`, `ergo-private` (private history 2c5cc37)): `where` (entry vs loop body), fusion membership, `op_name`,
  producer, consumer, physical vs native layout. The 186 decode_b16 "KV ring" copies were transposes of the lane-gather
  output, not the score-dot operand.
