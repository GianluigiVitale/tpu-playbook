# toolbox / benchmarks, evaluation, ledgers and provenance

This page covers collective and kernel microbenchmarks, decode and serving benches, task-eval harnesses, number
ledgers, provenance manifests and artifact reproducers. Repo keys and refs are in [README.md](README.md). Background:
[../checklists/perf-ladder.md](../checklists/perf-ladder.md) and [../checklists/publish.md](../checklists/publish.md).

Rules these tools encode:

- **Measure the floor first.** Small collectives cost ~13-56 µs each on this pod (up to ~88 µs in a cold first run), so decode at small batch is
  latency-bound.
- **Take the headline throughput from profiler-free wall time**, using the slope method (N2 - N1), after a fresh
  warm-up.
- **Every published number is re-derived from on-disk artifacts by a script.**

---

## TOOL-collbench: ICI collective latency on the v4-64 (measured 2026-12-02)

- **What**: A `fori_loop` runs 50 dependent collectives inside one `jit(shard_map)`, with an fp32 payload per chip. It
  sweeps `psum` and `all_gather` over the expert, feature and both axes, at 4 KiB, 64 KiB and 1 MiB. `collbench2.py`
  compares mesh mappings.
- **Path**: not published (`ergo-private` scratch scripts `collbench.py`, `collbench2.py`; pattern only). The public
  equivalent is ERGO `scripts/tpu/ici_bench.py` (TOOL-ergo-benches). Results are in `ergo-private/notes/m1-collectives-measured.md`.
- **Maturity**: research. One measured campaign on `YOUR_TPU_NAME`, jax 0.11.2, libtpu 0.0.48.1.
- **Key numbers** [measured]:
  - A single-axis small psum or all_gather took about 30-45 µs.
  - A psum over all 32 chips took 63-84 µs.
  - An all_gather of 1 MiB over 32 chips took 853 µs.
  - Second run: a feature axis inside one host (2×2) with the expert axis across the 8 hosts gave a feature psum of
    13.1 µs at 4 KiB.
- **Caveats**:
  - The first-run single-axis psum numbers were about 2 times higher than the second run. Treat the second run as warm.
  - Re-measured 2026-12-03 with `scripts/tpu/ici_bench.py` (TOOL-ergo-benches), device time in-program: flat
    all-reduce/32 46.2 µs at 4 KB, feature-only 6.3-17.8 µs; see
    [DE-xla-level-psum-variants-ici-v4-64](../dead-ends/xla-level-psum-variants-ici-v4-64.md).
  - `jax.process_index()` is not the worker number.
- **Incidents**: glm #24 (decode bound by 75 tiny MoE combines); deepseek #42 (DCN latency floor).
- **Evidence**: `notes/m1-collectives-measured.md`.

## TOOL-coll-chain: dependent small-collective latency floor microbenchmark

- **What**: It runs a chain of L dependent collectives, with a tiny nonlinear op between them so XLA cannot fuse or drop
  them. Each collective costs `(t(L=40) - t(L=1)) / 39`. A `noop` variant gives the dispatch-and-launch floor of one
  whole-mesh program.
- **Path**: FORK [private notes: tpu-inference fork] (121 lines). The GLM original (with its test) is
  in MOE [private notes: deepseek-v4-port]. A copy is in
  `notes/ref-h2/coll_chain.py`.
- **Maturity**: production.
- **Results on V4.1** [reported]:
  - f32 cost the same as bf16, because the collectives are latency-bound.
  - Hierarchical psum and reduce-scatter + all-gather were **not** better.
- **Incidents**: glm #26 (a PP8 plan was 2 times slower; waiting was misread as wire time); glm #25.
- **Evidence**: `notes/h2-moe-qwen.md` §1.6.

## TOOL-ergo-benches: Ergo ICI, layer and MXFP4 benches (production)

- **What**:
  - `ici_bench.py` measures collective latency (L0b), with xprof per op.
  - `layer_bench.py` compares the mesh and the combine on one real MoE layer, with router histograms.
  - `bench_mxfp4.py` sweeps kernel tiles and microbenchmarks them.
- **Path**: ERGO `scripts/tpu/{ici_bench,layer_bench,bench_mxfp4}.py`.
- **Maturity**: used on the pod (2026-12-03: `ici_bench` W2 on 8 hosts, per-collective device time 4 KB-4.7 MB).
- **Evidence**: module docstrings.

## TOOL-api-perf / TOOL-bench-serve: serving latency and throughput clients

- **What**:
  - `api_perf.py` streams `/v1/completions` and measures, per request, TTFT (the first chunk) and ITL (the gaps
    between later chunks). It reports tok/s per request and in aggregate, for each concurrency.
  - `bench_serve.sh` sweeps serving configurations.
  - `prefill_bench.py` measures prefill TTFT.
- **Path**: FORK [private notes: tpu-inference fork] (copy in `notes/ref-h2/`);
  Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production.
- **Caveats**: Run a batch sweep (1, 8, 32) first. If tok/s grows linearly with batch, the step is host-bound, and an
  on-device loop has to come first (`notes/METHODOLOGY.md` §4).
- **Incidents**: deepseek #23 (batched decode slower than single-sequence); glm #18 (a launcher default caused a silent
  2-10x decode regression).
- **Evidence**: `notes/h2-moe-qwen.md`; `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-dsv4-bench: loglikelihood, generation, long-context and throughput eval harness

- **What**:
  - `dsv4_bench.py` runs the loglikelihood family: mmlu*, ceval, cmmlu, agieval_en_mc, cluewsc, winogrande, hellaswag,
    mmlu_pro and supergpqa. It sizes the KV cache automatically and warns about chunking.
  - `dsv4_gen_bench.py` and `gen_extract.py` run GSM8K, MATH, HumanEval and TriviaQA, with robust answer extraction and
    sympy equivalence.
  - `dsv4_longctx.py` runs passkey and needle tests.
  - `dsv4_decode_throughput.py` uses the slope method.
  - `make_charts.py::rebuild_summaries` derives every aggregate from the canonical per-benchmark JSON on each run.
  - `methodology_*.json` records the recipe, source and settled outcome per benchmark.
  - CPU tests cover protocols, extraction, KV sizing and long context.
- **Path**: MOE [private notes: deepseek-v4-port], including a chunked, resumable bulk-generation driver.
- **Maturity**: production (stable).
- **Caveats**:
  - Read continuation logprobs from the **end** of `prompt_logprobs`.
  - Skip prompts that are too long, and count them.
  - Use "within noise" to mean within 1.96 sigma of a binomial at the published rate.
- **Incidents**: deepseek #27 (benchmark harness bugs looked like model errors); deepseek #28 (the HellaSwag gap was
  left unresolved); glm #45 (misses were token-cap truncations).
- **Evidence**: `notes/k3-deepseek.md` §4; `notes/METHODOLOGY.md` §3 #37.

## TOOL-glm-bench: GLM benchmark runner with provenance into results.db

- **What**:
  - It runs GSM8K, GPQA and AIME and records full provenance into `results.db`.
  - It runs long-context passkey and NIAH tests (`glm_longctx.py`).
  - It measures DSA throughput.
  - It runs a determinism probe and an MTP identity gate.
  - It can rescore and merge runs.
- **Path**: GLM `bench/{run_bench,benchmarks,engine,extract,glm_longctx,dsa_throughput,det_probe,mtp_m2_check,rescore,merge_runs,provenance,report_passkey,report_throughput}.py`
  @ `05981732^`. It is not on current `main`.
- **Maturity**: production (July-September 2026). Historical.
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-numbers-ledger: number ledger and release gate

- **What**:
  - A numbers script re-derives every headline number from on-disk artifacts, with seed and n_boot, and emits
    ready-to-paste LaTeX.
  - A release check is the release gate. It includes a forbidden-phrases list.
  - A claim audit maps every claim to the quoted text, its location, the script, the artifact, whether the artifact
    exists, and the allowed and forbidden wording.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production. The ledger has several thousand entries [reported].
- **Incidents**:
  - mxu #19: analysis bugs silently inflated or flipped claims.
  - mxu #21: a planning claim from a source read was wrong.
  - mxu #33: stale docs misled later agents.
  - mxu #37: wording about a "different physical machine".
- **Evidence**: `notes/k6-ops.md` §2(d); `notes/k5-mxu.md` §4, §6; `notes/METHODOLOGY.md` §3 #34.

## TOOL-provenance-manifest: figure and table provenance manifest

- **What**: It maps every figure and table actually referenced in the `.tex` to its generator and to its input files,
  with sha256. Each item gets a class: CPU-reproducible, TPU-required, archived-immutable or unverified. Unknowns are
  marked, never guessed.
- **Path**: SD [private notes: mxu-numerics], which writes [private notes: mxu-numerics].
- **Maturity**: production.
- **Incidents**: mxu #35 (a producer script was not committed, so provenance cannot be proven).
- **Evidence**: `notes/k6-ops.md` §2(d); `notes/METHODOLOGY.md` §3 #33.

## TOOL-artifact-repro: anonymized artifact build and CPU claim reproducer

- **What**:
  - A build script assembles and scrubs the reproduction package (no host names, paths or ids).
  - A CPU reproducer maps each claim to the steps that recompute it from committed JSON and compares every output
    field by field (volatile fields excluded, floats bitwise, a tolerance only for p-values).
  - A ledger check re-derives every numbers-ledger macro.
  - A quick smoke run covers the headline claims in minutes; the full run takes a few minutes more on one CPU machine.
- **Path**: [private notes: mxu-numerics].
- **Maturity**: production. Every claim passed and every ledger macro matched on a pre-release build [reported,
  `notes/k5-mxu.md` §4]. The pattern to copy: re-derive every number in a result note on CPU from committed JSON.
- **Caveats**:
  - Reproducers gave false FAILs from paths, async dumps and Windows.
  - Leftovers of a quick run made a full run report FAIL.
  - Clear the output directory per run.
- **Incidents**: mxu #32; ops-infra #42.
- **Evidence**: `notes/k5-mxu.md` §4; `notes/METHODOLOGY.md` §2 (publication).

## TOOL-receipts: run-sheet and receipt validators

- **What**: They validate receipts, build an evidence index and check run sheets, which hold the stop rule written
  before the hardware run.
- **Path**: HE [private notes: glm-5.x].
- **Maturity**: research (study-grade).
- **Caveats**: A light version is enough. The full Lowerprint process (decision register, verifier sessions) suits a
  paper, not a port.
- **Evidence**: `notes/METHODOLOGY.md` §3 #31.

