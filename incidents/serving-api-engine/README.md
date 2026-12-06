# incidents/serving-api-engine/

Scope: serving engines (vLLM-TPU, the tpu-inference fork, custom JAX engines): scheduler, KV cache/paging, chunked prefill,
MTP/speculative decoding, samplers, logprobs, structured output, OpenAI-compatible API, health/readiness signals.

One file per incident (`<NNN>-<slug>.md`, template [`templates/incident.md`](../../templates/incident.md)). Duplicates across
projects are merged: one file lists every occurrence of the same root cause. Built 2026-12-02 from
`ergo-private/notes/playbook-src/{deepseek,glm,mxu,ops-infra,qwen}.md`, the k/h/u dossiers and LESSONS.md, with shas
checked in the original repos.

Search: `grep -l "symptom:wrong-output" *.md`, or grep the exact error text (`Should not schedule a request that does
nothing`, `non-addressable`, `EngineDeadError`, `grammar rejected tokens`, `StageMissingLayer`).

| id | title | symptom tags | one-line rule |
|---|---|---|---|
| [001](001-cross-request-leak-unpaged-prefill.md) | At concurrency 8 one request answered with another request's content (DSV4.1) | wrong-output, silent-failure | Gate request isolation (conc1 vs conc8/shuffled/staggered, fp32) before claiming batched serving. |
| [002](002-prefix-caching-shared-gdn-state-slot.md) | Prefix caching on: concurrent garbage ("WeWeWe") and chip halts; all requests shared one GDN state slot | wrong-output, crash, silent-failure | Hybrid models: batch-N vs batch-1 test with prefix caching ON, and check "dual block pools" in the log. |
| [003](003-mtp-spec-decode-garbage-no-state-rollback.md) | MTP spec decoding ~3x faster but garbage (no recurrent-state rollback) | wrong-output, silent-failure, crash | Never accept a spec-decoding speedup without token-level comparison to non-spec and an fp32 reference. |
| [004](004-prompt-logprobs-with-spec-decode-kills-engine.md) | One prompt_logprobs request under spec decoding killed the engine | crash | Reject unsupported request features in the API process; engine-core exceptions are a DoS. |
| [005](005-mtp-logprobs-misaligned-rows-kill-api.md) | MTP + logprobs: -1 ids reached the detokenizer, API died (HTTP 500 for all) | crash | Test spec + logprobs at high concurrency; assert (token, logprob) alignment per step. |
| [006](006-structured-output-bitmask-row-order.md) | HTTP 500 at >= 2 concurrent JSON-schema requests (bitmask rows in sorted-id order) | crash, wrong-output | Index every per-request side tensor in batch row order; test structured output concurrently. |
| [007](007-prompt-logprobs-multihost-fetch-and-oom.md) | prompt_logprobs crashed multi-host (non-addressable fetch), then its [T, vocab] gather OOMed | crash, oom-hbm | Replicate inside a compiled program before `device_get`; never build `[T, vocab]` in serving prefill. |
| [008](008-chunked-prefill-dropped-cross-chunk-attention.md) | MMLU 60/25 vs 88.7: chunked prefill attended only within the chunk | wrong-output, silent-failure | Test chunked == whole with last chunk < window; bisect config knobs runner-vs-runner before blaming numerics. |
| [009](009-dp-scheduler-per-rank-kv-starvation.md) | "Should not schedule a request that does nothing!" then 40 min silent spin | hang, silent-failure | Size KV per DP rank; fail at startup if the longest request cannot fit one rank. |
| [010](010-dcp-block-size-double-multiplied-kv-corruption.md) | dcp=2 needle answers None beyond 1024 tokens (block size x dcp twice) | wrong-output, silent-failure | Assert engine-vs-device tokens per block-table entry; test the engine-built block table. |
| [011](011-kv-block-size-unit-mismatch-admission.md) | max_model_len refused: admission used 16-token pages, TPU uses 128 | crash | Pin `block_size` whenever you pin KV blocks; read back effective blocks and dtype. |
| [012](012-kv-cache-budget-miscounted.md) | KV budget allocated twice / undercounted; gates passed only at gmu 0.05 | oom-hbm, wrong-output | A gate that passes only at tiny gmu is a bug report; count every holder array and its real sharding. |
| [013](013-cache-fits-but-serving-program-ooms.md) | Cache allocation fit, serving program OOMed on fragmentation (8 chats, mbt 128) | oom-hbm, crash | Capacity tests compile and run the full serving programs at target batch after cache allocation. |
| [014](014-health-probe-not-on-serving-engine.md) | Health probe healthy, engine dead: probe ran in another process; /health 200 is not ready | silent-failure | Health runs on the serving instance; readiness = one real completion with content and stop reason. |
| [015](015-health-flags-green-on-garbage-tokens.md) | Health flags green while decode emitted token 0 / all zeros | wrong-output, silent-failure | Health flags check magnitudes and token sanity, never metadata or finiteness alone. |
| [016](016-done-markers-on-aborted-empty-arms.md) | Runs with hundreds of aborts/empty outputs (or 0 results) marked DONE | silent-failure, data-loss | Completeness checks validate content (finish reasons, empties), never row counts. |
| [017](017-batched-serving-not-batch-invariant.md) | Greedy outputs change with batch composition; quantized v6e serving has 2 stable outcomes | drift, parity-mismatch | Measure the same-config twin floor per precision; excuse only measured near-ties; gate isolation in fp32. |
| [018](018-sampler-rng-depends-on-batch-rows.md) | Samples changed when a retry used fewer rows (RNG drawn per chunk) | drift, wrong-output | Key sampling randomness on (request seed, absolute position) only. |
| [020](020-engine-defaults-silently-changed.md) | Served config not as assumed: 1 device of 8, flipped defaults, different backend | wrong-output, drift, silent-failure | Pin and record every numerics/placement knob; diff effective config after every stack bump. |
| [021](021-previous-engine-still-holds-tpu-hbm.md) | Second engine failed at init: previous engine still held the TPU/HBM | crash, chip-held, oom-hbm | One engine per process, one TPU process per host (flock), release gap before the next. |
| [022](022-language-model-only-vit-warmup-crash.md) | `--language-model-only` crashed at warm-up (StageMissingLayer(vision_tower)) | crash | Precompile exactly the stages that are loaded; check text-only warm-up skips the vision tower. |
| [023](023-runner-pads-buckets-instrumentation-mismatch.md) | Instrumentation "wrong shapes": runner pads buckets (-1 rows) and renumbers slots | parity-mismatch | Compare serving-runner internals by logical request/position, expecting padding and slot permutation. |

Filed elsewhere (related, not duplicated here): vLLM-TPU teardown hang
([mh-010](../multihost-launch-runtime/010-engine-teardown-hang-holds-tpu.md)), unscoped EngineCore reaper
([mh-013](../multihost-launch-runtime/013-unscoped-kill-hit-wrong-process.md)), leaked EngineCore holding a chip
([mh-011](../multihost-launch-runtime/011-orphaned-process-holds-chip-after-stop.md)); batched-serving core halt from an
out-of-bounds `pack_new_kv` read ([ker-001](../kernels-pallas-mosaic/001-oob-read-ahead-core-halt-at-kv-block-boundary.md));
bf16 logits head quantizing logprobs to 1/8 logit ([num-009](../numerics-parity/009-logit-head-dtype-creates-or-removes-ties.md));
gates passing with zero comparisons ([proc-006](../process-agents-evaluation/006-fail-open-gates.md)).
