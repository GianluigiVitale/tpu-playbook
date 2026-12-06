# incidents/collectives-sharding-perf/

Scope: mesh mapping onto the physical topology, collective latency (ICI vs DCN), psum counts, expert/tensor/pipeline
parallel choices, load imbalance, decode latency budgets, host overhead, throughput regressions, profiling (xprof) findings.

One file per incident (`<NNN>-<slug>.md`, template [`templates/incident.md`](../../templates/incident.md)). Duplicates
across projects are merged into one entry that lists every occurrence. Mined 2026-12-02 from
`ergo-private/notes/` (`playbook-src/*.md`, `k1..k7`, `h1..h3`, `u1..u6`, `m1-collectives-measured.md`,
`LESSONS.md`, `METHODOLOGY.md`), spot-checked against the GLM paper repository, the DeepSeek-V4 and Qwen3.8-27B project repositories, the tpu-inference fork.

Search: `grep -l "symptom:slow" *.md`, `grep -l "layer:collectives" *.md`.

| id | title | symptom tags | one-line rule |
|---|---|---|---|
| [001](001-tp32-decode-bound-by-tiny-global-combines.md) | TP-32 decode stuck at ~3.4 tok/s: 75 tiny 32-chip MoE combines per token | slow | (collectives per token) x (latency) is the decode floor; keep per-layer collectives inside one mesh axis. |
| [002](002-dcn-psum-latency-floor-caps-decode.md) | 24 chips over DCN: 40 MoE psums x 1.3-1.5 ms cap decode at ~6.5 tok/s | slow | Never span one latency-bound model across DCN; a DCN psum is ~100x a 4-chip ICI psum. |
| [003](003-collective-latency-estimate-3x-optimistic.md) | Planned 13 us/collective; measured ~13-56 us warm, ~31-88 us cold on v4-64 | slow | Microbench collectives per axis, payload and device mapping on the exact slice; put the hot axis inside one host. |
| [004](004-pipeline-parallel-pp8-2x-slower-single-stream.md) | PP8 decoder 2x slower than WS32; "permute time" was waiting | slow | Pipeline parallel cannot cut single-stream latency; separate wire time from wait time; reject meshes by bound. |
| [005](005-host-overhead-dominates-decode-step.md) | Host prep, sampling, syncs and thread pools ate the token budget | slow | Keep the decode loop and sampling on device; host overhead = TPOT minus device step; batch-sweep for host-bound. |
| [006](006-sparse-attention-lost-to-dense-at-256k-decode.md) | Sparse DSA decoded 1.8x slower than dense at 256K | slow | Measure the collective floor and attend share first; with context parallelism sparse decode wins evaporate. |
| [007](007-profiler-name-illusion-fewer-allreduce-events.md) | Fewer profiler "all-reduce" events, more physical reductions | slow | Count collectives from optimized HLO by kind x axis x bytes, never from profiler names. |
| [008](008-hundreds-of-tiny-same-axis-psums-per-token.md) | Collectives 52 % of the step: hundreds of tiny psums per token | slow | Stack same-axis reductions into one psum; measure removals in the full step; validate restructured collectives on TPU. |
| [009](009-moe-combine-psum-is-straggler-wait.md) | Routed-expert psum 238-374 us vs 27 us wire: straggler wait | slow | A collective slower than an equal-size one on the same axis is waiting on a straggler; log max-routes-per-owner. |
| [010](010-decode-token-bucket-padding-taxes-collectives.md) | Token-bucket padding slowed decode 1.6x to 2-10x | slow | Sweep the decode bucket per model and topology; default knobs to validated values and record them per run. |
| [011](011-implicit-spmd-resharding-all-gathers-and-full-replication.md) | GSPMD silently all-gathered a 315 MB weight per step, the KV cache, and full logits | slow, oom-hbm, crash | Fix stored shardings at load; HLO census fails on weight all-gathers >= 4 MiB and full replicates. |
| [012](012-contraction-dim-sharding-adds-bf16-partial-allreduces.md) | Head-TP split a contraction dim: hidden bf16 partial all-reduces, 1.4x error | parity-mismatch | Never shard a contraction dim by accident; fail the census on any bf16 all-reduce. |
| [013](013-narrowed-collective-axis-invisible-on-cpu.md) | Health vote narrowed to one axis passed ~950 CPU tests, split on TPU | silent-failure | CPU equality cannot validate a collective's axis set; assert replica groups in HLO, test with every axis >= 2. |
| [014](014-parallel-degree-must-divide-architectural-groups.md) | Head-TP capped at 8 by o_groups; 24 Engram columns do not divide 32 | oom-hbm | Tabulate architectural group sizes vs mesh axes before choosing TP/EP degrees. |
| [015](015-vllm-ran-on-one-device-of-eight.md) | 8 TPUs visible, vLLM ran on 1 device | parity-mismatch, silent-failure | Print and assert the actual mesh at startup; visible is not used. |
| [016](016-batched-decode-slower-than-single-sequence.md) | Batched decode (16 seqs) 2.3x slower than single-sequence | slow | Do not assume batching helps a comm-bound multi-host MoE; measure batch 1/8/16 on the real engine. |
| [017](017-synthetic-weight-timings-invalid.md) | Synthetic-weight speedups invalid (unequal replicas, empty-owner bug) | wrong-output, silent-failure | Synthetic weights must respect replication; confirm every speedup on real weights. |
| [018](018-host-sync-and-profiler-distort-timings.md) | Wall clock said 1.1x, device time 2.3-5.7x | slow | Time with profiler device time or a slope inside one program; never wall clock around a synced call. |
| [019](019-xla-scalar-gathers-dominate-sparse-prefill.md) | Scalar gathers at 0.5 GB/s dominated a 10.36 s sparse prefill step | slow | Replace scalar/narrow gathers with sorts, one-hot reductions or row fetches. |
| [020](020-fixed-per-step-overhead-copies-casts-tiny-ops.md) | ms per step lost to hidden copies, whole-pool casts, stale padding, tiny ops | slow | Classify the step into matmul/collective/copy/small-op; gate copy bytes per step ~= 0 and an op budget. |
| [021](021-prefill-implemented-as-decode-per-token.md) | Long prefill at 32-45 tok/s: decode step called per prompt token | slow | Build token-batched, layer-major prefill from day 1. |
| [022](022-faster-kernels-no-end-to-end-gain-when-collective-bound.md) | Kernel 1.4-4.3x faster at the core, 1.000x end to end | slow | Know each component's share of the step before optimizing a kernel. |
| [023](023-mtp-no-speedup-on-latency-bound-step.md) | MTP accepted 71-99 % of drafts but gave 0.95-1.02x | slow, drift | Model verify-step cost on the real step before building speculative decoding. |

Related categories: numerics of reductions and batch invariance in [`../numerics-parity/`](../numerics-parity/);
launch-id races and multi-host halts in [`../multihost-launch-runtime/`](../multihost-launch-runtime/);
gather/HLO lowering in [`../compiler-xla-compile/`](../compiler-xla-compile/).
