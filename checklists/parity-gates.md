# Checklist: parity gates (G0..G10)

Last updated 2026-12-02. Generalized from the Ergo ladder (`ergo-private/notes/METHODOLOGY.md` §2.0-2.1), which was
assembled from what worked and failed in GLM-5.x, DeepSeek-V4/V4.1, Qwen3.8-27B, qwen-flash-v6e, mxu-numerics and the Lowerprint
harness study. It is a ladder, not a ritual: skip a rung only when you can say why it cannot fail for your model, and
write that down. Path keys: `notes/` = `ergo-private/notes/`.

Gate mechanics (all gates):
- Pass criteria and tolerances are committed **before** the data (pre-registration; gate tools refuse a dirty gates doc;
  amendments numbered before affected data) (`notes/LESSONS.md` §8.64; [private notes: mxu-numerics]).
- Tolerances come from a **measured** rounding floor (e.g. "2x bf16 floor + 1e-3"; a fixed 0.05 bar failed against a
  measured 0.075 floor) (`notes/LESSONS.md` §8.78).
- Each gate has a positive control (must fail) and a negative control (must pass); judges exit 0 PASS / 1 FAIL /
  2 INVALID and assert `n_compared == expected` (one judge printed ALL_EQUAL with 0 comparisons, another passed at
  787/992) (`notes/LESSONS.md` §1.13).
- One gate JSON per gate in `runs/<UTC>-<sha>-<cfg>/`, with the gates-doc sha, device kind, hosts, boot ids, versions.
- Goldens re-recordable only by an owner-approved command from an anchor commit.
- Numbers on wrong outputs are worthless: no perf work before G8.

| Gate | Where | What runs | Pass criteria (adapt numbers to your model) | Precedent |
|---|---|---|---|---|
| **G0 contracts** | PC | quality authority, near-tie contract, speed gates, stop rules committed; run-sheet template | committed, clean, sha in every receipt | GLM lost weeks to 4 authority pivots (`notes/LESSONS.md` §8.1) |
| **G1 oracle trusted** | CPU | reference port **and** an independent FP64 restatement importing none of your code; tiny config rebuilt from the release `config.json`; fixtures with non-unit norms, router bias that changes top-k, nontrivial gates | oracles agree to ~3e-6 rel (fp32) end-to-end; every listed mutation caught (activation swap, RoPE pairing, missing norm, dropped scale, window off-by-one); import-isolation test | shared-function blind spot (sigmoid->softmax passed) (`notes/LESSONS.md` §8.3-8.4); V4.1 two oracles at 2.7e-6 (§8.7) |
| **G2 CPU semantics** | CPU (shard_map over N fake devices, Pallas interpret) | per-op teacher-forced harness (candidate gets oracle inputs per op) with self-test and mutants; tiny e2e; window/chunk geometry (T in {65, 511, 512, 513, 1030, 4097}, decode across the boundary, last chunk < window, prefill(A)+decode(B) == forward(A+B), slot reuse after EOS); **device-varied execution** (distinct per-chip values, one chip's flag flipped); multi-process gloo rehearsal of init / per-host load / votes | fp32 tiny ~exact; 2e-5 mutants FAIL, 2e-6 pass; every vote trips with one bad chip | CPU tests gave every fake chip the same value: an axis-narrowed vote passed ~950 tests (`notes/LESSONS.md` §8.23, §8.26) |
| **G3 program contract** | CPU AOT against the target topology | capture **every program the production start-up path builds** (incl. weight repack/decode); jaxpr/HLO census on a depth-reduced, real-width model; `memory_analysis()` per program; location-free fingerprints | collectives by scope x axis x count = design budget; expected Pallas custom-call count per layer (fallback = FAIL); no bf16 all-reduce; no weight-sized all-gather in forward programs; no `[T, vocab]` buffer in serving prefill; no "Involuntary full rematerialization"; every numerics flag changes the program; all programs admitted with >= 5 GiB headroom | census cut CPU-missed device faults 41 % -> 25.6 %; CPU AOT == slice 98/98 (`notes/LESSONS.md` §8.22-8.25, §8.27-8.29, §8.70-8.71) |
| **G4 kernel gates** | TPU, one chip per process, production megacore setting | interpret-mode OOB sweep on CPU first; on TPU: identity x = I per tile config; all codes of any sub-byte format (+ NaN codes rejected by byte value); empty expert group stores exact zeros; attention/KV kernels at boundary lengths (511/512/513, 1023-1025, max-1, max), odd/even slots, last batch item | bit-exact vs an XLA oracle that accumulates in the same K order (rows >= 8); zero core halts; each case in its own process with timeout; a per-M tile table built from passing configs | v4 Pallas wrong values for some 256-wide tiles; unwritten aliased windows not zero; OOB at kv_len % 512 halted the core ([../hardware/tpu-v4.md](../hardware/tpu-v4.md#4-pallas--mosaic-quirks-on-v4-all-seen-all-cost-time)) |
| **G5 fleet smoke (model-free)** | all hosts | preflight; topology capture -> pinned topology file; code/env fingerprint consensus; dependent collective chain (one op per layer, HLO op-count assertion) = per-token comm floor; one-bad-chip vote probe; tiny program r1 vs r2 bitwise | all hosts agree on digests; every vote scenario -> all chips see invalid; r1 == r2 bitwise | stale code on 7/8 hosts; v4 determinism measured for per-core devices ([../hardware/tpu-v4.md](../hardware/tpu-v4.md) §5), the megacore config still needs an r1 == r2 check (`notes/LESSONS.md` §3.6, §8.20) |
| **G6 one real layer per role** | target hardware | one real layer of each role (dense, sliding, global, MoE, first/last): oracle dumps -> fp32 parity mode and bf16 mode; same-input swap test vs a dense-XLA backend; router top-k set equality + k-th/(k+1)-th margin; per-layer max\|x\|, RMS, nonzero count; `memory_analysis` vs plan; bf16-grid check on claimed-bf16 tensors | fp32 per-op < 1e-5 incl. MoE (use a split-lhs fp32 mode for quantized GEMMs: MoE rel 2e-3 -> 2e-6); bf16 within the measured per-op floor; top-k sets equal except margin-0 ties | real-weight parity is the gate; synthetic weights faked speedups twice; finite-only checks passed a total failure (`notes/LESSONS.md` §1.9-1.10, §8.8, §8.11-8.12) |
| **G7 full prefill** | full slice | full model teacher-forced vs a layer-streamed oracle (prompts <= ~2k tokens, oracle on idle hosts under a RAM cap); window-crossing lengths; small multiple-choice smoke with distinct margins; error vs layer index plot | top-1 and NLL within the G0 contract | whole-model parity through the production loader caught a shard reorder (cos 0.25) and a dropped x1.5 scale (`notes/LESSONS.md` §8.10) |
| **G8 decode** | full slice | fp32 decode == re-prefill; bf16 decode vs re-prefill; every generated token scored vs oracle (near-tie threshold in bf16 ulps at the logit magnitude); chunked == whole; decode across ring/window wrap | fp32 exact (32/32 x3 in V4.1); bf16 mismatches only at classified near-ties (near_tie / fragile / BAD = 0) | chunked prefill without cross-chunk history: MMLU 88.7 -> ~25 (`notes/LESSONS.md` §8.6, §8.13) |
| **G9 serving + determinism** | full slice | serving matrix conc1/conc8/shuf8/stag8/conc32 (engine == offline decode; request isolation); separate-process repeat bitwise (X0); plain vs instrumented (XO); 0 compiles after READY in 3 consecutive clean runs; 1-2 h soak (HBM within +-1 %); golden canary | 0 live compiles; isolation holds; pre-declared token gate for bf16 | the serving matrix found a cross-request leak single-request tests missed (`notes/LESSONS.md` §8.19); live compiles caused multi-host core halts (§3.3) |
| **G10 quality** | full slice | task subset sized by eval cost (thinking models: > 39K tokens per hard item); passkey/needle without `ignore_eos`; canonical JSON per benchmark + raw per-item jsonl + methodology JSON | pre-declared bars, n and CI on every rate; fidelity table vs the model card (reproduced / substitute / unspecified) | GLM GSM8K 740/770 reported as a partial evaluation with limitations (glm-tpu README) |

Notes that apply across gates:
- **CPU is the semantic oracle, not the TPU numeric oracle**: CPU rounding depends on M; CPU bitwise equality did not
  transfer to TPU for restructured collectives (`notes/LESSONS.md` §1.11).
- **Never gate on long greedy equality** across engines or hardware (correct engines differ on 45-72 % of 512-token
  completions; continuous batching 29.6 % exact) (`notes/LESSONS.md` §8.16).
- Expect oracle mismatch from RMSNorm/softmax row sums and native exp/rsqrt, not the GEMM; localise with per-layer
  sharding-invariant checksums first (`notes/LESSONS.md` §8.14; [private notes: mxu-numerics] `hash2`).
- XLA elides f32->bf16->f32 round trips: force required roundings and count rounding converts per layer in the compiled
  HLO (`notes/LESSONS.md` §1.3-1.4).
- Pad decode rows to >= 8 in every parity test (M < 8 takes a different dot path) (`notes/LESSONS.md` §1.7).
- Re-run a short golden after any reboot, libtpu, jax or engine change; an engine upgrade needs a fixed-prompt token
  replay old vs new plus a deliberately bad config that must be refused (`notes/METHODOLOGY.md` §4).
- When stuck, build the missing detector (first failing tensor boundary, smallest real tensor, offline recompute, replay
  only the disputed op on TPU) instead of trying variants (`notes/LESSONS.md` §7.7-7.8).
- Infra failures (device count, backend init, lost inputs, disk) are tagged INFRA and never scored as outcomes
  (`notes/k2-glm-research.md` L156-159).
