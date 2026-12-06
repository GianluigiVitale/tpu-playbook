# toolbox / parity, oracles and gates

These tools decide whether the TPU computes the right thing. They cover reference oracles, per-op and per-layer
harnesses, the token gate, gate judges, batch, long-context and MTP suites, and array comparers. Repo keys and refs are
in [README.md](README.md). See [../checklists/parity-gates.md](../checklists/parity-gates.md) for how to sequence them.

Rules these tools encode:

1. **Statistical contract, not bit-exactness.** Set thresholds from a measured noise floor, excuse only near-ties,
   and time-box sub-ulp chases to one day or less.
2. **Judges fail closed.** Assert `n_compared == expected` and fail on missing keys.
3. **Real weights through the production loader, early.**

---

## TOOL-v41-harness: per-op teacher-forced parity harness with mutant self-test

- **What**: It runs per-op parity against the official `model.py` and HF, teacher-forced, in the modes fp32nq, bf16
  and fp8.
  - `fixture.py` builds the fixtures and `gen_golden.py` writes the goldens.
  - `capture.py` captures the engine's tensors.
  - `kernel_ref.py` holds the kernel references.
  - `selftest.py` injects mutants and requires the harness to catch them. It is the negative control.
- **Path**: MOE [private notes: deepseek-v4-port]. Design doc: [private notes: deepseek-v4-port] on the
  same branch.
- **Maturity**: production. The DSV4.1 P1 to P4 phases were gated on it. private commit (2026-10-26) made it fail
  closed on missing comparisons, after audit items 18, 19 and 33.
- **Caveats**:
  - In relative-error metrics, row 0 (BOS) had 80-100 times the median row norm and 65-99 % of the squared error.
    Report the per-row median, and report row 0 separately.
  - Test geometry must be able to fail. A test with T <= 512 cannot exercise the windowed paths.
- **Incidents**:
  - deepseek #39: gates and judges passed with zero comparisons.
  - deepseek #45: an indexer top-k "overlap 1.0" did not discriminate at short T.
  - deepseek #37: the bf16 gap was missing activation quantization.
- **Evidence**: `notes/k3-deepseek.md` §1.3, §4; `notes/METHODOLOGY.md` §3 #20.

## TOOL-v41-realdump: real-weight oracle dumps and teacher-forced scorer

- **What**: It writes per-layer streaming tar dumps with sha256 from the real weights. `score.py` loads them and
  scores against the official model, teacher-forced. `watchdog.sh` guards host RAM while it runs.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production.
- **Caveats**: The oracle must run on **dequantized** quantized weights. A separately published bf16 checkpoint can be
  a different model: for Ergo, the weight correlation was 0.993 (`notes/LESSONS.md` §1 #1).
- **Evidence**: `notes/playbook-src/deepseek.md` "Tooling inventory".

## TOOL-tok-gate: near-tie-aware greedy token gate with a noise anchor

- **What**: Per prompt, it reports three things:
  - the index of the first divergence;
  - the reference top-2 margin, in logits, at that point;
  - whether the new token is the reference's second choice.

  Only near-ties are excused. The threshold comes from a **noise anchor**: the official fp8 vs official fp32 pair-gap
  p99 was 3.07 logit, and the agreement must be 0.95 or more at the Clopper-Pearson lower bound. The gate file and the
  prompts are committed and hashed before the runs.
- **Path**: FORK [private notes: tpu-inference fork] (31 lines; `tok_gate.py REF.json NEW.json [label]`) and
  `scripts/dsv41_noise/{GATE.md,REPORT.md,gate.py,noise_anchor.py,prompts16.json,ablate.py}`.
  Copies are in `ergo-private/notes/ref-h2/{tok_gate.py,dsv41_noise_REPORT.md}`.
- **Maturity**: production. Gate Q1 passed with 616-623 of 636-641 tokens when `ACT_QUANT=all`. It failed without
  activation quantization (d = 3.13) [reported, `notes/k3-deepseek.md` §2].
- **Caveats**:
  - Never gate on long greedy equality. Correct engines differ on 45-72 % of 512-token greedy completions
    (`notes/METHODOLOGY.md` §1).
  - bf16 serving is not batch-invariant.
- **Incidents**:
  - deepseek #43: bf16 serving is not batch-invariant.
  - mxu #14 and #15: quantized serving is not reproducible, and batch composition dominates the nondeterminism.
  - glm #34: a decode LSE merge changed greedy tokens.
  - glm #45: benchmark misses were token-cap truncations.
- **Evidence**: `notes/h2-moe-qwen.md` §1.7; `notes/LESSONS.md` §1 #12.

## TOOL-gates-judge: fail-closed phase gate judges

- **What**: It judges the phase gates from the run JSONs and fails when any comparison is missing or None. The attention
  and MTP gate scripts are in the fork.
- **Path**: MOE [private notes: deepseek-v4-port] (checks sha256 against the HF LFS oid); FORK [private notes: tpu-inference fork].
- **Maturity**: production (after fix [private commit]).
- **Incidents**: deepseek #39. One harness printed ALL_EQUAL with 0 comparisons. In another, a mutated result dropped
  from 992 to 787 comparisons and still passed.
- **Evidence**: `notes/k3-deepseek.md` §1.6, §4; `notes/METHODOLOGY.md` §3 #21.

## TOOL-dsv4-parity: DSV4 component and runner parity harnesses

- **What**: There are 38 `parity/dsv4_*.py` files. They cover per-op, in-engine, runner prefill and decode, native vs
  dequantized, Pallas, blocked, head-shard and chunk parity.
  - `dsv4_prompt_logprobs_chunk_parity.py` and `dsv4_plp_diff.py` diff runner against runner across chunking,
    multi-request and mesh configs. They are the key diagnostic.
  - `parity/reference.py` loads the HF reference offline (transformers 5.8 or later).
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production. These files are reused as regression gates.
- **Incidents**:
  - deepseek #16: a supposed "Head-TP accuracy bug" was chunked prefill dropping attention across chunks.
  - deepseek #4: a fused-weight split ignored the loader's shard reorder (attention cos 0.11).
  - deepseek #5: routed_scaling_factor and hash routing were silently dropped.
- **Evidence**: `notes/playbook-src/deepseek.md` "Tooling inventory".

## TOOL-q27-correctness: HF fp32 reference and teacher-forced compare (any HF model)

- **What**:
  - `hf_reference.py` runs the HF model in fp32.
  - `compare_vllm.py` runs a teacher-forced compare with near-tie allowances.
  - `long_decode.py` scores long decodes.
  - `fakequant_hf.py` and `int8_weight_error.py` reproduce quantization on CPU, to separate quantization error from
    TPU error.
  - `tf_mismatch_detail.py` details each mismatch.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production. It is reusable for any HF model. 9/9 oracle prompts passed 2 h after first light
  [reported].
- **Incidents**: qwen B14 (W8A16 int8 truncated instead of rounding); qwen B15 (W8A16 failed the gate 1/9, and CPU
  fake-quant showed that quantization was the cause).
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory"; `notes/METHODOLOGY.md` §1.

## TOOL-q27-suites: batch, long-context, MTP, layer-reference and validation-matrix suites

- **What**: The suites:
  - **batch**: batch-N vs batch-1 greedy, with near-tie classification, and a lookup of the HF gap at a position.
  - **longctx**: passkey, chunk invariance, T-PREFIX (prefix cache), prefix diagnostics, prefill TTFT and an HF
    long-context reference.
  - **mtp**: speculative vs non-speculative classification (near_tie, fragile, BAD), plus unit tests.
  - **reference**: a numpy reference spec and golden tensors.
  - **validate**: `run_matrix.sh` runs one config per worker across all suites.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production.
- **Incidents**:
  - qwen B5: prefix caching corrupted concurrent requests, because every request shared one GDN state slot.
  - qwen B6: stock MTP silently corrupts output.
  - qwen B7 and B8: logprobs with speculative decoding.
  - qwen B13: batch nondeterminism at bf16 near-ties.
  - qwen A15: chunked-prefill "invariance" failed on exact bit hashes, which is expected bf16 behavior.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-glm-reference: unsharded reference, FP64 independent restatement and floors

- **What**:
  - `model.py` and its siblings are an op-by-op pure-JAX reference, unsharded.
  - `independent.py` restates the HF modeling in FP64 NumPy and shares no code with the engine.
  - `oracle_run.py` cross-validates production against the reference, with per-prompt floors recorded in `floors.json`.

  The numerical conventions are written down in `VALIDATION.md`.
- **Path**: GLM `tests/reference/{model,independent,oracle_run,attention,dsa,moe,norm,linear}.py`,
  `tests/reference/VALIDATION.md`, `tests/models/glm_moe_dsa/floors.json` @ `main 005cd6b3`.
- **Maturity**: production (GLM release).
- **Caveats**: Synthetic-weight health flags were explicitly **not** accepted as correctness. Real-weight parity was
  the gate that killed D5, fused reductions and MTP.
- **Incidents**:
  - glm #9: the HF reference silently ran sparse attention.
  - glm #27: three weeks of chasing bitwise parity with a legacy engine that was itself not exact.
  - glm #28: observing a tensor changed the program.
  - glm #32: the synthetic-weight generator made replicas unequal.
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §11; `notes/METHODOLOGY.md` §3 #26.

## TOOL-glm-integrity: golden manifest and offline ground-truth leaf sums

- **What**:
  - `assemble_golden_manifest.py` assembles the golden manifest.
  - `ground_truth_sum.py` computes per-leaf sums offline, straight from the safetensors in GCS, with an fp8 dequant
    that is bit-exact. Compare them with on-device checksums to catch corrupted loads.
- **Path**: GLM `scripts/{assemble_golden_manifest.py,ground_truth_sum.py}` @ `05981732^`.
- **Maturity**: production (July 2026).
- **Incidents**: glm #1 (the "engine lottery": the loader silently zeroed half of a fused FP8-dequantized tensor); glm
  #2 (torchax zero-copy alias raced the host free); qwen D1.
- **Evidence**: `notes/playbook-src/glm.md` incident 1 and "Tooling inventory".

## TOOL-glm-exact-ab: on-hardware exactness A/B scripts

- **What**: They run on-hardware A/Bs of DCP rows (live and score), MoE compute rows and the MoE all-gather candidate,
  each against a reference.
- **Path**: GLM `scripts/{dcp_live_rows_exact,dcp_score_rows_exact,moe_compute_rows_exact,moe_allgather_exact}.sh` @
  `05981732^`.
- **Maturity**: research (single campaign).
- **Incidents**: glm #4 (DCP block size multiplied twice); glm #5 and #6 (the pageloop family of v4 lowering defects).
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-array-compare: bitwise array comparer (max ULP) and independent re-check

- **What**: `arrays.py` compares arrays bitwise and reports the max ULP. W20 [private notes: glm-5.x] re-checks the claim
  independently.
- **Path**: HE [private notes: glm-5.x]; W20 [private notes: glm-5.x].
- **Maturity**: research.
- **Incidents**: glm #10 (an ad-hoc comparator claimed "bitwise identical", and the claim had to be retracted).
- **Evidence**: `notes/METHODOLOGY.md` §3 #8.

## TOOL-qt-tiny-oracle: tiny-config deterministic oracles and semantic probes

- **What**:
  - Deterministic tiny-config fixtures against pinned Transformers, and component parity.
  - `verify_ple_u64_hash.py` checks exact uint64 multiply and XOR under x64-off.
  - `characterize_pytorch_topk_compat.py` and `verify_qsa_topk_tie_semantics.py` compare top-k tie semantics between
    PyTorch and JAX.
- **Path**: QT [private notes: qwen-flash-v6e].
- **Maturity**: research. The tiny-oracle pattern is proven. **The surrounding evidence machinery is an
  anti-pattern**: about 100 JSON declarations and 470 scripts, and the full model never ran.
- **Incidents**:
  - qwen A1: process anti-pattern.
  - qwen A2: 64-bit hash multipliers were truncated to 32 bits.
  - qwen A4: top-k tie semantics differ.
  - qwen A5: `JAX_DEFAULT_MATMUL_PRECISION=highest` changes sparse selections.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory"; `notes/k4-qwen.md`.

## TOOL-mxu-replicate-gates: same-input packs, instance batteries and serving twins

- **What**:
  - Same-input packs are replayed across instances and TPU generations, then scored.
  - `instance_battery_compare.py` compares instance batteries and ignores volatile keys.
  - `serving_twin.py` compares token ids pairwise between serving arms.
  - `run_serv01.sh` runs the serving arms with abort checks.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production. B3 found 0 differences in 14.9M [reported].
- **Incidents**:
  - mxu #13: "done" markers were set on invalid serving arms, because only the row count was checked.
  - mxu #17: validation was scored against the wrong generation's model.
  - mxu #18: labels were swapped by `sort_keys` JSON ordering.
  - mxu #30: Pallas arms never rounded logits to bf16.
- **Evidence**: `notes/playbook-src/mxu.md` "Tooling inventory".

## TOOL-xgen-pin: pure-JAX forward harness with a component ladder

- **What**: A pure-JAX Llama-3.1-8B forward with a component ladder: matmul, then norms, then transcendentals. It uses
  plain and hashed executables, with the gates XI, X0, XO and XG. It runs on v4 too. Its rows can be resumed.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: research. It backed a pre-registered result.
- **Caveats**: Instrumented runs are not the run you are debugging: debug callbacks change fusion (qwen A6). Compare
  plain and instrumented executables.
- **Evidence**: `notes/k5-mxu.md` §1.3.

## TOOL-ulp-matched-null: ulp-histogram-matched noise injection and margin-binned flip scorer

- **What**: Calibrates a near-tie token gate. `_perturb` adds +-d ulp to every linear / expert output with the
  probabilities of a measured per-layer ulp-difference histogram (`np_diff_hist` measures it, `np_perturb_hist` is the
  numpy mirror), keyed by `fold_in` per row, layer and projection so the noise is reproducible. The flip rate per
  reference top-2 margin bin under this null is the expected noise floor; a real change is judged against it with a
  matched-null ratio band [0.8, 1.25] (TOST, 90 % CI), exact-tie classes and cluster bootstrap by prompt
  (`score_order_isolation.py`). Margins from served trajectories come from `capture_traj_margins.py`
  (`prompt_logprobs`; top-1 = served token >= 98 % rule, measured 99.6 %).
- **Path**: ART [private notes: mxu-numerics] (`_perturb` L628, `np_diff_hist` L242, `np_perturb_hist` L258),
  [private notes: mxu-numerics], statistics in
  [private notes: mxu-numerics]
  - **Maturity**: research; backed pre-registered results (ORDER-ISO, XGEN-PIN HN).
- **Measured calibration** (Llama-3.1-8B, v6e, 177,916 positions): +-1-ulp null flips 23 % of exact ties, 10.9 % at
  margin (0, 0.125], 0.32 % at (0.125, 0.5], 0 above 0.5; order change vs matched null ratio 1.02 (90 % CI 0.94-1.12),
  91.5 % of differing linear outputs 1 ulp apart: reduction-order noise behaves like random 1-ulp noise.
- **Caveats**: The bins are in logits for a bf16 head; with an f32 head re-derive them in ulps at the logit magnitude.
  Deeper, MoE or FP8/FP4 models need their own histogram (routing flips amplify).
- **Incidents**: [num-002](../incidents/numerics-parity/002-near-tie-flips-misjudged.md),
  [num-009](../incidents/numerics-parity/009-logit-head-dtype-creates-or-removes-ties.md).
- **Evidence**: `flip.<arm>.by_xla_margin` in ART [private notes: mxu-numerics];
  [private notes: mxu-numerics reproduction evaluation] §2.2, §3.

## TOOL-ergo-parity: Ergo oracle, stream oracle and TPU gate scripts (production)

- **What**:
  - `reference/naive.py` is a torch CPU oracle, ported from the SGLang Ergo naive reference (Apache-2.0, PR #54467).
    Its modes are `sglang`, `engine` (every rounding point of the design) and `fp32`.
  - `reference/stream.py` streams the real checkpoint one layer at a time and never holds all the weights.
  - `reference/mxfp.py` holds the MXFP4 and MXFP8 numpy helpers.
  - `scripts/tpu/` holds the L0b to L5 gates: `rounding_gate`, `replica_gate`, `gate_mxfp4`, `gate_attention`,
    `gate_cache_write`, `layer_parity`, `prefill_parity`, `decode_parity` and `serve_smoke`.
  - `scripts/oracle_precompute.py --shard k/n --shard-upload` / `--merge-shards`: the stream oracle split by sequence
    over idle pod hosts, provenance-checked merge ([PP-sharded-cpu-oracle-merge-from-run-tree](../proven-paths/sharded-cpu-oracle-merge-from-run-tree.md)).
  - `scripts/tpu/variant_parity.py` (plain + `spec: true` mode) and `scripts/tpu/mxfp8_probe.py` (gate-only probe
    programs; see [num-022](../incidents/numerics-parity/022-placement-dependent-compile-numerics-probe-hides-divergence.md)
    before trusting a probe).
- **Path**: `ergo-tpu-v4-64/ergo_tpu/reference/{naive,stream,mxfp}.py`, `scripts/tpu/*.py`,
  `scripts/oracle_precompute.py`, runbook `docs/ORACLE-SHARDING.md` (@ d77cd83).
- **Maturity**: used on the pod (2026-12-03/04: L3/L4 seals, rsB, ho24, hop certification).
- **Evidence**: module docstrings; `ergo-tpu-v4-64/docs/DESIGN.md` §9; `notes/r1-tpu-results.md`.

## TOOL-u6-mxfp4-bytes: ranged-read MXFP4 layout check on real checkpoint bytes

- **What**: Small curl ranged-GET scripts.
  - `hdr.py` reads only safetensors headers from HF.
  - `cmp.py` and `cmp2.py` dequantize sampled MXFP4 rows and compare them with a separately published bf16
    checkpoint.
  - `scales.py` inspects the E8M0 scales.
- **Path**: `ergo-private/notes/u6-scripts/{hdr,cmp,cmp2,scales}.py` (notes, not a repo).
- **Maturity**: research. They are one-off scripts.
- **Result**: They settled the MXFP4 layout on real bytes [measured 2026-12-02]:
  - shape `[E,out,in]`;
  - the low nibble holds the even K;
  - the E8M0 bias is 127, and the observed scales are 99..126.
- **Caveats**: They fetch from HF over HTTP. Keep them header-only or ranged, and never download whole shards.
- **Evidence**: `notes/LESSONS.md` §1 #1-2; `notes/u6-critic.md`.
