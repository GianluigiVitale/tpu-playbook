# Case study: Qwen3.8-27B on TPU v4, one replica per v4-8 host

Status: **shipped** (validated fleet on 2026-10-04; last private commit 2026-10-11). Written 2026-12-02.
The fastest success in the owner's history: first light about 1 h after bootstrap, a validated server in about 12 h.

Source keys:
- `PS` = `ergo-private/notes/playbook-src/qwen.md` (section B = this project, B1-B19; proven paths 1-10, 13)
- `K4` = `ergo-private/notes/k4-qwen.md` §1; `H2` = `ergo-private/notes/h2-moe-qwen.md`
- Repo: local clone [private notes: Qwen3.8-27B] (57 commits, 2026-10-03..10-11). Key docs:
  `README.md`, `docs/STATUS.md` (state table + dated record), `docs/PERF.md`, `docs/ANALYSIS.md` (route choice,
  acceptance tests, contradictions table, critic), `docs/upstream/gdn-v3-v4-halt.md`.

## Goal

Run Qwen3.8-27B (dense 27B hybrid: 48 Gated DeltaNet + 16 gated full-attention layers, MTP head, vision tower) correctly
and fast on TPU v4 with an OpenAI-compatible endpoint. No public v4 run of any `qwen3_5`-architecture model existed on
2026-10-03. [`README.md`]

## Hardware and stack

- Hosts of `YOUR_TPU_NAME` used as independent v4-8 machines: **one TP=4 replica per host** (4 chips), up to 7 replicas
  behind a router. Single-host mode needs explicit env overrides (a single host of a multi-host slice otherwise hangs
  15 min: "Worker failed to join a slice", `PS` B1).
- Stack: stock `vllm-tpu==0.30.0` + the `q38` overlay (anchored, idempotent patches to installed tpu-inference/vLLM);
  venv in `/dev/shm/q38` (uv copy mode); bf16 weights synced from the bucket.

## Architecture of the solution

- **Route A**: stock serving stack + small overlay. Overlay = `(file, anchor, replacement)` edits marked `# [q38]`; a
  missing anchor is a hard error; new modules copied in; the patch-set hash keys the compile cache. At [private commit]: 22 named
  patches over 16 tpu-inference files + 1 vLLM patch + 1 new module (`PS` rounds this to "16 patches + 1 module").
  [`q38/patch_tpu_inference.py` `PATCHES`/`VLLM_PATCHES`/`NEW_FILES`]
- v4 fixes in the overlay: RPA v3 had no v4 tiles; GDN v3 VMEM budget; GDN v3 pipeline write-after-read DMA race that
  halted the v4 core; prefix caching sharing one GDN state slot under the single-host "uni" executor; structured-output
  bitmask row order; MTP verify windows (fp32 JAX GDN recurrence + post-sampling state commit); `--language-model-only`
  warm-up crash. [`README.md`]
- Fleet: `scripts/fleet.sh` (one replica per host) + `q38/router.py` (least-outstanding-requests proxy).
- Profiles in `scripts/serve_v4.sh`: `throughput` (prefix caching + fast decode knobs, 131k ctx, 64 seqs) and `latency`
  (MTP k=3 + async scheduling, 8 seqs); `MAXLEN=262144` for long context.

## Timeline and turning points (all 2026-10-03 unless noted; from `git log`, `K4` §1a)

| Time / date | Event | Evidence |
|---|---|---|
| 15:23 | Bootstrap: research notes, v4 probe script | [private commit] |
| 16:21 | **First light**: stock vllm-tpu 0.30.0 + RPA v4 tiles + GDN v4 VMEM budget | [private commit] |
| 17:20 | Correctness harness 9/9 vs HF transformers fp32 (teacher-forced) | `K4` §1a |
| 18:03 | 7 parallel investigator reports merged into `docs/ANALYSIS.md` + adversarial critic; contradictions table (8 research claims wrong, settled on metal); acceptance tests T-CORR/BATCH/MTP/LONG/PREFIX/SOAK/QUANT/PERF declared with numeric pass rules; explicit switch trigger to a from-scratch engine | [private commit]; `ANALYSIS.md` §1.6, §3.3, §4.1 |
| 18:04-22:08 | Parallel lanes, one per host and branch: long context (w5), MTP (w3), perf (w6), GDN-halt root cause (w2), API (w1). GDN core halt root-caused in hours by DMA removal bisection | `PS` B4; `results/2026-10-03-gdn-halt/` |
| 22:22-22:25 | Merge of all lanes; validation matrix: 7 workers, one serving config each, full suite on each | `tests/validate/run_matrix.sh` |
| 2026-10-04 | Fleet: 7 replicas, 12,921 tok/s at c448; MTP logprobs crash fix; W8A16 study (opt-in only, fails 1/9 quality gate) | [private commits] |
| 2026-10-11 | Last change: optional `WEIGHTS_DIR` | [private commit] |

## Final numbers (bf16 unless stated)

| Metric | Value | Label | Evidence |
|---|---|---|---|
| Correctness vs HF fp32 | 9/9 prompts teacher-forced; 30 long-decode seqs, ~17.9k tokens, 0 tokens > 0.3 nats (worst 0.16) | reported | [private commits]; `PS` proven 3 |
| Single stream, one replica | 53 tok/s (b1 step 18.65 ms after tuning, from 21.87 ms) | reported | `README.md`; `docs/PERF.md` |
| 64 concurrent, one replica | ~2,000 tok/s | reported | `README.md` |
| MTP k=3 + async | 108 tok/s single stream (2.29x), lossless per token vs HF fp32 | reported | [private commits] |
| Fleet, 7 replicas | 12,921 tok/s at c448; TPOT median 32 ms; TTFT median 1.0 s; 0 errors; linear scaling | reported | [private commit] |
| Long context | 262,144 tokens; passkey 15/15 at 32k/128k/250k; 250k prefill ~72 s | reported | [private commit] |
| Prefill | 8k prompt TTFT 0.97 s; prefix-hit TTFT ~0.05 s | reported | `README.md` |
| W8A16 (opt-in) | c1 52.9 → 82.9 tok/s, weights 12.78 → 7.12 GiB/chip, KV +52%; fails 1/9 quality gate | reported | [private commit] |
| b1 step anatomy | 11.18 ms weight streaming (12.93 GB at ~1.15 TB/s, the v4 roofline), 2.23 ms for 128 all-reduces, 1.39 copies, 1.35 small fusions | reported | `docs/PERF.md` §2 |

## What made it work

- First light before any oracle work; oracle immediately after; then parallel lanes on separate hosts merged once.
- Stock stack + anchored overlay instead of a fork or a new engine.
- HF fp32 on CPU as reference with a near-tie rule (2 bf16 ulps, 0.25 nats); every generated token scored.
- Acceptance tests and a route-switch trigger written before data; claims labeled METAL / SRC / CPU / CLAIM / EST.
- Never spanning hosts with one 27B model: replicas scale linearly.
- Kernel micro-test harness on one chip at per-shard shapes, one process per case (`timeout 400`), since a halted
  process cannot use the TPU again.

## What went wrong (all fixed or contained)

- GDN v3 kernel: compile-time VMEM OOM (11.44 vs 11.20 MiB) and a DMA write-after-read core halt (`PS` B3, B4).
- Prefix caching corrupted concurrent requests (one shared GDN state slot) (`PS` B5).
- Stock MTP speculative decoding silently corrupted output; GDN SPEC mode halted v4 (`PS` B6); MTP + logprobs crashes (B7, B8).
- Structured output: bitmask rows in sorted request-id order → HTTP 500 at ≥2 concurrent JSON requests (`PS` B9).
- Compile cache never reused: log lines leaked into the cache key; in-place patching poisoned the uv cache via hardlinks
  (`PS` B11, B12).
- W8A16 int8 truncated instead of rounding (`PS` B14); `setsid ... & $!` is not the router's PID (`PS` B16).
- One engine crash under concurrency was never formally root-caused; most likely
  [serve-002](../incidents/serving-api-engine/002-prefix-caching-shared-gdn-state-slot.md) (shared GDN state slot) plus
  [serve-005](../incidents/serving-api-engine/005-mtp-logprobs-misaligned-rows-kill-api.md) (MTP logprobs rows), both fixed (`PS` B19).

## Top lessons

1. Get first light on the stock stack, then the oracle, then parallel lanes. This is the fastest pattern on record.
2. Third-party claims about v4 support are often wrong ("RPA v3 runs on v4", "≥0.29 fixes MTP"); measure on metal.
3. Spec decoding pays when (verify round cost / ordinary step) is well below the accepted length: Qwen 2.29x
   (weight-streaming bound), GLM MTP 0.95-1.02x (verify ~1.7x step), Ergo DSpark 2.02x on a collective-bound step
   (verify 1.55-1.8x, L 3.4; [draft-model page](../proven-paths/draft-model-spec-decode-collective-bound-moe-v4.md)).
4. Token padding taxes every collective: all-reduce 26.7 µs at bucket 64 vs 17.3 µs at bucket 16.
5. On v4, XLA fusing an s8 operand into the dot beats hand-written Pallas int8 (160 GB/s) by far; dequant-then-dot loses.
6. The profiler inflates the inter-step gap (0.73 → 4.24 ms); derive host overhead as TPOT minus device step.
7. Per-request side tensors must follow the batch's row order; test by permuting request ids.
8. A dense model that fits one host should be replicated per host, not sharded across hosts.

## Links

Incidents (by title; grep the title in `incidents/` or use [../INDEX.md](../INDEX.md); `PS` Bn = working-notes number): single host of multi-host v4-64 hangs 15 min (B1); RPA v3 has no v4 case
(B2); GDN v3 VMEM OOM (B3); GDN v3 core halt, DMA WAR race (B4); prefix caching shared one GDN state slot (B5); stock
MTP corrupts output (B6); prompt_logprobs + spec decoding kills the engine (B7); MTP logprobs misalignment (B8);
structured-output bitmask order (B9); `--language-model-only` crash (B10); in-place patching poisoned uv cache (B11);
compile-cache key polluted by log lines (B12); batch nondeterminism at bf16 near-ties (B13); W8A16 truncation (B14);
W8A16 quality gate 1/9 (B15); router PID (B16); shared pod hazards (B17); agent worktrees committed as gitlinks (B18);
concurrency crash never formally root-caused, most likely serve-002 + serve-005 (B19).

Proven paths (source `PS` "Proven paths" 1-10, 13): stock stack + anchored overlay; replica per host + router; HF fp32
correctness harness; validation matrix one config per worker; decode-step profile before tuning; W8A16 via XLA; lossless
MTP on a recurrent-state model; 262k on 4 chips; kernel micro-test harness; bisection by DMA removal; parallel investigators
+ critic.

Dead ends: GDN decode tile ≥2 on stock v4 (until split-window fix); prefix caching on the uni executor (until hooks
overlay); stock MTP on 0.28/0.30; Pallas int8-widening matmul on v4; W8A16 RTN with MSE clipping; prefix-cache multiplier
tuning at long MAXLEN.

Toolbox candidates (in the clone): `q38/patch_tpu_inference.py`, `q38/router.py`, `q38/gdn_window.py`,
`scripts/serve_v4.sh`, `scripts/fleet.sh`, `tests/correctness/*`, `tests/batch/*`, `tests/longctx/*`, `tests/mtp/*`,
`tests/api/*`, `tests/perf/{bench_serve.sh,profile_decode.py,xplane_summary.py}`, `tests/microtests/*`,
`tests/validate/run_matrix.sh`.

Related: [qwen-flash-v6e.md](qwen-flash-v6e.md) (the contrasting stalled port), [../hardware/tpu-v4.md](../hardware/tpu-v4.md),
[../ops/shared-pod.md](../ops/shared-pod.md).
