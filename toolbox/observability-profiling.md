# toolbox / observability and profiling

These tools show what each host was doing and where the time went. They include the per-host flight recorder, the step
breakdown tool, XPlane parsers, xprof harnesses, env-gated fork instruments and run receipts. Repo keys and refs are in
[README.md](README.md).

Rules these tools encode:

- **Profiler-on numbers are for attribution only.** Take the headline tok/s from profiler-free wall time after a fresh
  warm-up.
- Trace 2-3 steps on one host by default. Budget 320 MiB raw per host and gzip the result.
- Keep the `jax.profiler.start_server` handle. Garbage collection closed it mid-run once.

---

## TOOL-flight-recorder: per-host black box (one JSON line per step)

- **What**: It writes one compact JSON line per step per process, with a single `os.write` to an `O_APPEND` fd. The
  line survives SIGKILL and core halts, losing at most the step in flight. It runs on the host only, outside jit, with
  no device sync.
  - **Fields**: `ts, ev, step, num_reqs, real_tokens, padded_tokens, padded_num_reqs, decode_only, kv_len_min/max,
    req_ids_hash`, the phase times in ms, and lifecycle events (`recorder_init`, `model_loaded`, `warmup_done`).
  - **Reading it**: the deltas between `ts` values are the step times. The `padded_*` fields expose bucket thrash,
    which marks recompile suspects, without a profiler.
- **Path**: FORK [private notes: tpu-inference fork], test `tests/runner/test_flight_recorder.py`. An earlier version is on [fork commit]. A copy is in
  `ergo-private/notes/ref-h2/flight_recorder.py`. The design doc is GLM `docs/10-observability.md` @ `05981732^`,
  also copied to MOE [private notes: deepseek-v4-port].
- **Maturity**: production (GLM-5.2, then DSV4.1 on w0-w5). It costs about 15 µs per step [reported].
- **Caveats**: These are the round-6 hardening rules:
  - Rotate at 50 MB and keep 2 files. If rotation fails, fall back to appending.
  - Disable the recorder only after 3 **consecutive** errors.
  - Log `BLACK BOX DEAD at ts=...` when it dies, so triage can tell recorder death from worker death.
  - Prune old files at launch. Accumulated files in `/tmp` once killed the recorder.
  - Record the step-attribution rule (sync or async) in `recorder_init`.
  - With an on-device decode loop, log one line per chunk, not per token.
- **Incidents**:
  - deepseek #14: the worker-3 launch-id halt.
  - qwen D2: the recorder pinned the halted step to kv_len == 512 (MLA `pack_new_kv` out-of-bounds read).
  - glm #3: a core halt blamed on binary skew.
- **Evidence**: `notes/h2-moe-qwen.md` §1.1; `notes/h1-glm-family.md` item 31; `notes/LESSONS.md` §6 #2.

## TOOL-flight-summary: summarise flight-recorder files across hosts

- **What**: For each host, it groups the decode-only steps by `(num_reqs, padded_tokens, padded_num_reqs)`. For each
  group it reports the count, the median step time, the median `exec_ms` and the median `sample_ms`.
- **Path**: FORK [private notes: tpu-inference fork] (71 lines). A copy is in `notes/ref-h2/`.
- **Maturity**: production (V4.1 perf lane).
- **Evidence**: `notes/h2-moe-qwen.md` §1.

## TOOL-perf-step: decode-step breakdown (host phases, device-only loop, short trace, HLO census)

- **What**: It breaks one decode step down in four parts:
  1. Host timers for each phase: builder, host lookups, meta H2D, dispatch, device (`block_until_ready`), fetch (D2H),
     commit and wall.
  2. A **device-only loop** of K back-to-back calls on identical inputs, which gives the device step time without host
     gaps.
  3. `jax.profiler` traces of only the last 3 steps, on every host.
  4. An HLO census of `compiled.as_text()`: collectives by kind and replica-group span, custom calls, host callbacks
     and while loops.

  The env knobs are `PERF_CENSUS`, `PERF_DEV_LOOP` and `PERF_AXIS_PROFILE`.
- **Path**: FORK [private notes: tpu-inference fork] (258 lines). A copy is in
  `notes/ref-h2/perf_step.py`.
- **Maturity**: production. On V4.1 at batch 1 [reported]:
  - Each step had 40 MoE psums and 2 gathers.
  - The device-only step took 78-80 ms, against 151 ms in the engine.
  - xprof showed DCN recv/send at 68 ms and compute at 22 ms, spread over about 11k small fusions. `gmm_fp4` took
    only 0.9 ms.
- **Caveats**:
  - The tool is tied to the V4.1 model build (`scripts/dsv41_p3/full_decode.py`).
  - For a new model, map the replica groups to mesh axes. Also count all-gathers of weight operands (4 MiB or more) and
    any bf16 all-reduce. Both were real bugs.
- **Incidents**: deepseek #42 (decode far below target because of a DCN latency floor plus host overhead); deepseek #23
  (batched decode slower than single-sequence); qwen D8 (decode bucket padding wasted work at batch 1).
- **Evidence**: `notes/h2-moe-qwen.md` §1.4; `notes/LESSONS.md` §6 #9.

## TOOL-parse-xplane: TF-free multi-host XPlane parser with fleet validation

- **What**: It builds the `xplane.proto` descriptors at runtime, so it does not need TensorFlow. It computes self time
  with a stack sweep, because "XLA Ops" events are nested and naive sums double count. Step boundaries come from the
  "XLA Modules" events of the step program. "Async XLA Ops" are reported apart.
  `aggregate_fleet` + `validate_fleet_expectations` **reject** a trace set whose hosts, cores, steps or collective
  counts per step do not match the expected topology.
- **Path**: GLM `scripts/analysis/{parse_xplane.py,test_parse_xplane.py}` @ `05981732^`. Copies are in MOE [private notes: deepseek-v4-port], FORK [private notes: tpu-inference fork].
- **Maturity**: production. It agrees with xprof `hlo_stats` within 1 % [reported].
- **Caveats**:
  - On v4 there is one `/device:TPU:N` plane per TensorCore. Check how many planes a megacore host emits before you
    hard-code the count.
  - A raw XPlane is 244-466 MB per host. A 128 MiB cap broke a run's finalizer.
- **Incidents**: glm #22 (the profiler server shut down when its handle was garbage-collected, part of a 2-day trace
  capture); glm #25 (a profiler-name illusion: fewer "all-reduce" events, more physical reductions); glm #26 (waiting
  was misread as wire time).
- **Evidence**: `notes/h2-moe-qwen.md` §1.5; `notes/h1-glm-family.md` items 28-30.

## TOOL-trace-summary / TOOL-sig-top: per-host trace summaries

- **What**: `trace_summary.py` aggregates the self time per op on every core of every host. It uses
  `parse_xplane.aggregate_host`, and steps are executions of the step module. `sig_top.py` lists the top op signatures
  (op + shape) by self time per step on one core.
- **Path**: FORK [private notes: tpu-inference fork]. Copies are in
  `notes/ref-h2/`.
- **Maturity**: production (V4.1 perf lane).
- **Evidence**: `notes/h2-moe-qwen.md` §1.

## TOOL-xplane-summary: simple ProfileData summary with weight bandwidth

- **What**: It reads the trace with `jax.profiler.ProfileData.from_file` and takes the module with the most time as the
  step. It categorises time by HLO opcode and Pallas kernel name. It assigns weight bytes (operands of 4 MiB or more)
  to matmul fusions to get an effective HBM GB/s. It reports the median gap between step modules, which is host,
  logits and sampler time. `profile_decode.py` triggers the trace.
- **Path**: Q27 [private notes: Qwen3.8-27B]. Copies are in `notes/ref-h2/`.
- **Maturity**: production.
- **Caveats**: With int8 weights the "effective" bandwidth was 2.5-2.7 TB/s, above the HBM roofline, because XLA
  prefetches outside the fusion. Use the step-module time for quantized weights.
- **Evidence**: `notes/h2-moe-qwen.md` §1.5.

## TOOL-extract-steady-decode: profiler-free steady-state decode throughput

- **What**: It takes samples only after the trace window closes, so the headline tok/s is never measured with the
  profiler on.
- **Path**: GLM `scripts/analysis/{extract_steady_decode.py,test_extract_steady_decode.py}` @ `05981732^`.
- **Maturity**: production (tested).
- **Evidence**: `notes/h1-glm-family.md` item 30.

## TOOL-xprof-harness: XProf device time, counters and power per kernel

- **What**: It runs the profiler on a pod, collects the result, and writes a summary that records which metrics were
  available.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production. It was used for the paper's figures.
- **Caveats**:
  - v5e has no hardware counters.
  - Energy readings can be skipped silently.
  - The power trace can be too large.
  - Timing with a host sync hides the device cost.
- **Incidents**: mxu #28 and ops-infra #38 (profiler gaps); mxu #29 (timing with host sync hides device cost).
- **Evidence**: `notes/playbook-src/mxu.md` "Tooling inventory".

## TOOL-glm-campaign-arms: GLM pod campaign drivers (capture, timeline, load dissection)

- **What**:
  - `gate_sparse128k.sh` drives the sparse 128K gate, with an INFRA failure taxonomy.
  - `stage256k.sh` drives the 256K stages.
  - `probe_lottery.sh` is the scrambled discriminator for the engine lottery.
  - `hunt_residual.sh` runs the ladder hunt.
  - `loader_ab.sh` is an init-only loader A/B, and `dissect_load.sh` dissects the load.
  - `probe_timeline.sh` probes the timeline.
  - `e0_capture_arm.sh` arms a trace capture.
  - `xprof_needle_128k.sh` captures xprof at 128K.
- **Path**: GLM `scripts/{gate_sparse128k,stage256k,probe_lottery,hunt_residual,loader_ab,dissect_load,probe_timeline,e0_capture_arm,xprof_needle_128k}.sh`
  @ `05981732^`.
- **Maturity**: production, but specific to the vLLM-era pod setup. Historical.
- **Incidents**: glm #1 (engine lottery); glm #22 (trace-capture saga); glm #23 (sparse lost to dense at 256K).
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-fork-instruments: env-gated, default-off instruments in the tpu-inference fork

- **What**: These instruments are off by default and byte-identical to the uninstrumented build when off:
  - load integrity: `GLM_STATE_HASH`, `GLM_STATE_HASH_REF`, `GLM_STATE_HASH_WRITE` (state fingerprints) and
    `GLM_LOAD_CHECKSUM`;
  - NaN checks: `GLM_LOAD_NAN_CHECK`, `GLM_PWAL_NAN_CHECK` and `GLM_CPU_LOAD_NAN_CHECK`;
  - out-of-bounds and write probes: `GLM_WK_OOB_DIR` and `GLM_WRITE_PROBE`;
  - dumps: `GLM_DSA_DUMP_TOPK` and `GLM_DCP_CACHE_DUMP(_LAYERS)`;
  - path switches: `GLM_DSA_DECODE_ATTEND=xla`, `GLM_JAX_TRACE`, `GLM_EXPECT_CODE_HASH` and `GLM_ASYNC_SCHED=0`;
  - `DSV41_TP_REDUCE=fixed`, a batch-invariant reduce.
- **Path**: FORK [private notes: tpu-inference fork]. The catalogue is GLM
  `docs/17-engine-lottery-postmortem.md` §7.1 @ `05981732^`.
- **Maturity**: production in the fork.
- **Caveats**:
  - Observing an internal tensor can change the program being observed (glm #28).
  - Debug callbacks change fusion (qwen A6).
  - Always compare an instrumented run with a plain one.
- **Incidents**: glm #1; glm #4; glm #28; qwen A6.
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory"; `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-incident-packet: minimal incident handoff template and evidence ladder

- **What**: The handoff template lists:
  - the question;
  - the first failing boundary and the UTC run id;
  - the exact command and env, and the code, runtime, checkpoint and input identities;
  - raw arrays with digests;
  - the HLO from **every** host, and which host owns which device;
  - separate timings and HBM records;
  - a claims table (observed / inferred / missing);
  - **one** next action.

  The evidence ladder: localise the first failing tensor boundary, capture the smallest real tensor before it,
  recompute it offline, and replay only the disputed op on TPU.
- **Path**: GLM `docs/greenfield/GATE_D_OBSERVABILITY_PLAYBOOK.md`, `docs/greenfield/GATE_D_LESSONS.md`,
  `docs/greenfield/NATIVE_TRACE_RECOVERY.md` @ `05981732^`. MOE copies are under [private notes: deepseek-v4-port]
  @ [private notes: deepseek-v4-port]. QT [private notes: qwen-flash-v6e] has a "mistakes that must not recur" table
  and a decision tree.
- **Maturity**: reference.
- **Caveats**: Do not copy the Gate-D admission, capsule and sealer machinery. The owner flagged that class as
  bureaucracy (`notes/h1-glm-family.md` §D).
- **Evidence**: `notes/h1-glm-family.md` items 38-39.

## TOOL-glm-greenfield: greenfield adjudication scripts (research-grade)

- **What**: 477 scripts for HLO acquisition, value-flow and live-SSA HLO diffs, a first-divergent-event adjudicator,
  mechanism and precompile admission, capsule audits, a checkpoint plan builder and an observability audit.
- **Path**: GLM `scripts/greenfield/` @ `05981732^`. The curation ledger is `docs/curation/README.md`.
- **Maturity**: research. Many scripts were used once. Mine them for ideas. Do not adopt the machinery.
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-ergo-observe: Ergo logs, receipts, phase timers and /metrics (production)

- **What**: It writes structured JSON logs per host, run receipts and phase timers. It keeps a metrics registry, which
  `/metrics` serves as Prometheus text, and can capture with `jax.profiler` optionally. Artifacts go under
  `/dev/shm/ergo/runs/<run_id>/`.
- **Path**: ERGO `ergo_tpu/runtime/observe.py`.
- **Maturity**: used on the pod (every Ergo run writes its receipts and logs).
- **Caveats**: The HLO census lives in `runtime/hlo_checks.py` (TOOL-ergo-compile-hlo); a flight recorder and a
  compile watcher (`notes/h2-moe-qwen.md` §4) are not implemented.
- **Evidence**: module docstring.
