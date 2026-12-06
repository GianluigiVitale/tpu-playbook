# incidents/loading-checkpoints-memory/

Scope: checkpoint download/conversion, FP8/FP4/MXFP4 packing and requantization, silent weight corruption at load,
gcsfuse vs streaming vs ranged GETs, host-RAM budgets (user.slice cap, earlyoom), tmpfs (`/dev/shm`) persistence,
HBM fit and fragmentation, load time.

One file per incident (`NNN-<slug>.md`, template [../../templates/incident.md](../../templates/incident.md)). Duplicates
across projects are merged into one entry that lists every occurrence. Sources mined 2026-12-02:
`ergo-private/notes/playbook-src/*.md`, `notes/{k1..k7,h1..h3,u1..u6,m1}-*.md`, `LESSONS.md`, `METHODOLOGY.md`,
checked against the original repos (glm-tpu, the GLM paper repository and its worktrees, deepseek-v4-port, the tpu-inference fork,
qwen-flash-v6e, Qwen3.8-27B, mxu-numerics, study-a, co-tenant project).

| id | title | symptom tags | rule |
|---|---|---|---|
| [001](001-fused-fp8-indexer-weight-zeroed-at-load.md) | "Engine lottery": a fused FP8-dequantized weight arrived half zero on some launches | wrong-output, nan, silent-failure | Per-instance failure with clean dumps: hash the full final state (loaded + derived) against source ground truth before building a fix. |
| [002](002-t2j-zero-copy-alias-freed-before-h2d.md) | t2j zero-copy view freed before the async H2D copy (NaN/garbage at load, flaky DSV4 dequant crash) | nan, crash, silent-failure | Never free or reuse a host buffer handed to JAX until the device copy is done; measure the flaky-crash base rate before A/B. |
| [003](003-resize-on-non-resizable-storage-crash.md) | "Trying to resize storage that is not resizable" in weight cleanup | crash | Free host weight storage through a guarded helper; mmap/numpy-backed storage is not resizable. |
| [004](004-raw-weight-extraction-ignored-loader-shard-reorder.md) | Raw weights pulled from the engine ignored the loader's shard reorder (attn cos 0.11) | parity-mismatch, wrong-output | Weights taken "raw" from the engine must undo every loader transform (fusion, shard reorder, transpose, scales). |
| [005](005-requant-knob-and-empty-ignored-layers-corrupted-weights.md) | Requantize knob and empty `ignored_layers` corrupted native FP8 weights | wrong-output, parity-mismatch, silent-failure | A config requant is not a dequant; read checkpoint headers for what is really quantized and check per-layer cosine. |
| [006](006-load-integrity-guards-misfired.md) | Integrity guards misfired (e8m0 NaN scan, mtime cache key, crash under torchax modes) | crash, silent-failure | Test guards with planted faults per exotic dtype, key caches by content, test under the same interception regime as production. |
| [007](007-partial-or-stale-weight-cache-served-silently.md) | Partial or stale per-host weight cache would serve garbage silently | wrong-output, nan, silent-failure | Assert params - loaded = empty and pack/meta/source-rev at load; uninitialized weights do not crash. |
| [008](008-checkpoint-shard-acquisition-failed-traceback-lost.md) | Checkpoint download died on one shard with a bare AssertionError, then a truncated body | crash, data-loss | Byte-range resumable downloads, per-shard size + SHA-256 vs LFS, completion marker last, keep full tracebacks. |
| [009](009-model-bucket-emptied-checkpoints-reidentified.md) | Model bucket prefix emptied; checkpoints re-identified by byte size | data-loss | Keep model ids, revisions and sizes/hashes in git next to the results. |
| [010](010-quantized-checkpoint-format-rejected-by-vllm-tpu.md) | FP8/INT8 checkpoints crash vLLM-TPU at load depending on quant format | crash | Use compressed-tensors dynamic/per-channel FP8; check the MoE quant scheme exists before planning cells. |
| [011](011-int8-requantizer-truncates-instead-of-rounding.md) | Load-time int8 requantizer truncated instead of rounding (2x error, -2 % bias) | drift, parity-mismatch | Grep quantizers for `astype(int)` without `round`; measure error and bias on real weights first. |
| [012](012-bf16-dequant-before-sharding-exceeds-host-ram-and-hbm.md) | Every host loaded the whole bf16 checkpoint (387/400 GB, Ray kill); bf16 plan exceeds HBM | oom-host, crash | Compute bytes per host and per chip for each dtype; keep weights compact on host, expand on device after sharding. |
| [013](013-gcsfuse-model-load-unusably-slow.md) | Model load through gcsfuse: 17 min/shard, 70 min-2 h, or init timeout | slow, hang | Never load or pack weights through gcsfuse; copy or stream with ranged GETs from a same-region bucket. |
| [015](015-runai-streamer-unknown-f8-e8m0-dtype.md) | Run:ai streamer KeyError 'F8_E8M0' on every scale tensor | crash | Check the loader's dtype map covers every exotic dtype and byte-compare streamed tensors to a local read. |
| [017](017-kernel-oom-on-shared-cpu-hosts.md) | False "host kills" from a host-wide OOM counter; a 1.33 TB test process thrashed a host | oom-host, slow, silent-failure | Host-global counters are shared state; cap per-process memory for test suites and record host load with each result. |
| [018](018-hbm-fragmentation-not-capacity.md) | 128K OOM with 5.54 GiB free: fragmentation, not capacity | oom-hbm, crash | Read "largest contiguous region"; right-size persistent pools and shrink buffers instead of hunting copies. |
| [019](019-replicated-dense-weights-exhaust-hbm.md) | HBM cap (909 > 836) and 5-shot OOM from dense weights replicated x32 | oom-hbm, crash | Budget replicated weights x chips; shard at load AND consume sharded (no replicated in_spec). |
| [020](020-xla-copies-undonated-or-shared-state-compile-oom.md) | Prefill compile 0.5-0.7 GiB over HBM: XLA kept a second copy of the cache | oom-hbm, crash | Donate multi-GB state at the outermost jit; write shared caches before reading them (or order with optimization_barrier). |
| [021](021-auto-sized-kv-pool-fills-chip.md) | Eval dies after 16 min: auto-sized KV pool ate the headroom | oom-hbm, crash, hang | Size the KV pool explicitly in every eval/gate run; relaunch the whole cluster after any HBM OOM. |
| [022](022-engine-hbm-not-released-within-process.md) | Second engine in one process exceeds the HBM cap by 0.03 GiB | oom-hbm, crash | One engine configuration per process; HBM is not reliably returned in-process. |
| [023](023-torch-xla-bridge-retains-first-call-inputs.md) | torch_xla bridge pins first-call inputs (one KV cache per shape) -> HBM0 exhausted | oom-hbm, crash | Under torch_xla log HBM after each new shape; release bridge refs or recycle the process. |
| [025](025-executor-reset-allocates-new-kv-before-freeing-old.md) | Executor `reset` allocated a new KV state while the old one was alive -> OOM on the full model | oom-hbm, crash | Free (and drop every ref to) a multi-GB state before re-allocating it; log HBM per phase. |
| [026](026-full-model-load-8x-slower-than-estimate.md) | Full-model load 622-651 s vs 80 s estimate (~145 MB/s per host); open | slow | Measure end-to-end per-host load GB/s before planning; keep a per-host cache. |
| [027](027-probe-program-refused-by-activation-admission-reserve.md) | Probe program refused by memory admission (temp 2.24 GB > 1.5 GB reserve); run INVALID | oom-hbm, crash | Give diagnostic programs their own admission reserve, sized from their memory_analysis. |

## Filed elsewhere (same scope, root cause in another layer)

- Host RAM runaway froze one v4 worker (274 GB load), pod lost: [ops-pod-infra/001](../ops-pod-infra/001-host-ram-runaway-freezes-worker.md)
- Maintenance reboot wipes tmux, gcsfuse mounts and `/dev/shm`: [ops-pod-infra/005](../ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md)
- Cross-region model copies cost tens of dollars/day: [ops-pod-infra/011](../ops-pod-infra/011-cross-region-egress-cost.md)
- `/tmp/golden.json` aged out on some hosts, load crash looked like a TPU wedge: [multihost-launch-runtime/008](../multihost-launch-runtime/008-one-host-missing-file-looks-like-tpu-wedge.md)
- KV cache budget miscounted (double allocation, replicated arrays, chip-0-only budget): [serving-api-engine/012](../serving-api-engine/012-kv-cache-budget-miscounted.md)
- Cache fits but the serving program OOMs (DSV4 `RuntimeProgramAllocationFailure`, GLM 8 conversations): [serving-api-engine/013](../serving-api-engine/013-cache-fits-but-serving-program-ooms.md)
- `[T, vocab]` prompt-logprob / full-logits buffers OOM: [serving-api-engine/007](../serving-api-engine/007-prompt-logprobs-multihost-fetch-and-oom.md)
- GSPMD all-gathers of weights / caches into the peak: [collectives-sharding-perf/011](../collectives-sharding-perf/011-implicit-spmd-resharding-all-gathers-and-full-replication.md)

## Leads not filed (source too thin to write an incident)

- `device_put` / `make_array_from_callback` "process_allgather-OOMed under multi-host Ray"; replaced by
  `jax.make_array_from_process_local_data`. Only source: [private notes: Qwen3.8-27B]
  §8 item 5 citing `pr2324-diff.md` §3, which was not found locally. UNVERIFIED.
- Expert-format choice on v4 (fp4 SWAR vs int8 vs headroom, >= 5 GiB rule): a decision, not an incident; see
  `ergo-private/notes/playbook-src/deepseek.md` §30 and `proven-paths/mxfp4-in-kernel-decode-gmm-fp4.md`.

Search: `grep -l "symptom:oom-hbm" *.md`, `grep -n "Generalizable rule" -A2 *.md`.
