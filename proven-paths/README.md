# proven-paths/

Approaches that worked, each with numbers labeled [measured] / [reported] / [estimate], the hardware and software it
was verified on, when it does not apply, and evidence pointers (`repo @ sha`, doc path). Template:
[../templates/proven-path.md](../templates/proven-path.md). One file per approach. Numbers below are copied from the
pages; "reported" means taken from the project's own logs/docs, not re-run for this playbook.

These are not a procedure. Read the "When to use" section of a page before applying it: several paths only hold for one
regime (e.g. speculative decoding pays only when the verify round costs well below the accepted length in ordinary steps;
one replica per host only when the model fits a host).

## Bring-up and correctness

| page | what | headline number | hw | projects |
|---|---|---|---|---|
| [first-light-on-existing-serving-stack](first-light-on-existing-serving-stack.md) | full model on the existing vLLM/tpu-inference stack first; rewrite only what measurements condemn | GLM-5.2 correct on 32 chips on day 2; Qwen first light ~1 h, validated ~12 h | v4-64 | glm, deepseek-v4, qwen27b |
| [anchored-overlay-on-stock-vllm-tpu](anchored-overlay-on-stock-vllm-tpu.md) | pinned stock vllm-tpu + idempotent anchored patches, no fork | 22 patches over 16 tpu-inference files + 1 vLLM patch + 1 module, unsupported -> production in ~2 days | v4-8 | qwen27b |
| [parity-ladder-op-to-real-weights](parity-ladder-op-to-real-weights.md) | per-op fp32 -> module -> mini model -> real layers via production loader; floor-relative criteria | native layers cos >= 0.99995 vs bf16 floor 0.999946; V4.1 per-layer <= 1.2e-6 | v4-64 | deepseek-v4/v4.1 |
| [hf-fp32-oracle-score-every-token](hf-fp32-oracle-score-every-token.md) | HF fp32 CPU oracle, teacher-forced + every generated token scored, near-tie rule | 17.9k tokens, 0 > 0.3 nats | v4-8 | qwen27b, deepseek-v4.1 |
| [sharded-cpu-oracle-merge-from-run-tree](sharded-cpu-oracle-merge-from-run-tree.md) | fp32 CPU oracle split by sequence over idle hosts; provenance-checked merge from the run's own source tree | 13/13 bitwise vs single-host; seals rsB, ho24, hop | v4-64 hosts | amazon-ergo |
| [pre-declared-gate-from-reference-noise](pre-declared-gate-from-reference-noise.md) | two oracles agree first; gate bar = reference's own fp8-vs-fp32 noise, committed before TPU runs | oracles agree 2.7e-6; Gate Q1 PASS 616-623/636-641 | v4 (24 chips) | deepseek-v4.1 |
| [fail-closed-load-integrity](fail-closed-load-integrity.md) | per-leaf state checksums vs golden manifest; refuse to serve | 2-for-2 catches, 0 false positives; stale worker refused in ~75 s (fingerprint guard) | v4-64 | glm |
| [determinism-pair-and-offline-dumps](determinism-pair-and-offline-dumps.md) | two engines same inputs bitwise; bank dumps, analyse offline | 0 bits differ run-to-run for one program; lottery root cause found offline | v4-64, v5e, v6e | glm |
| [kernel-microtests-and-removal-bisection](kernel-microtests-and-removal-bisection.md) | one-chip per-shard micro-tests, one process per case; bisect halts by removing DMAs | GDN v3 core halt root-caused in hours | v4-8 | qwen27b |
| [serving-validation-matrix](serving-validation-matrix.md) | one serving config per worker: concurrency, prefix, MTP, JSON, long ctx | found shared state slot, mis-ordered bitmask, cross-request leak | v4 | qwen27b, deepseek-v4.1 |
| [cpu-lowered-program-fingerprints-and-aot](cpu-lowered-program-fingerprints-and-aot.md) | lower/AOT-compile TPU programs on CPU, fingerprint, prove refactors identical | 9/9 programs, 1,062/1,062 kernels identical; CPU AOT == slice 98/98 incl. memory_analysis | cpu, v5e, v6e, v4 AOT | glm |

## Loading, compile, launch

| page | what | headline number | hw | projects |
|---|---|---|---|---|
| [native-checkpoint-streamed-on-device-dequant](native-checkpoint-streamed-on-device-dequant.md) | native fp8/fp4 ckpt streamed by ranged reads, sharded first, dequant per shard on TPU | 3.5 min at 12.3 GiB/s; host RAM 169-205 GB vs 530 GB bf16 | v4-64 | deepseek-v4 |
| [per-host-packed-weight-cache](per-host-packed-weight-cache.md) | per-host /dev/shm cache from ranged GCS reads, sha-sealed, own slots only | 58 GB/host in 198-237 s; materialize 47-48 s/host | v4 | deepseek-v4.1, glm |
| [persistent-compile-cache-all-hosts](persistent-compile-cache-all-hosts.md) | per-host persistent cache keyed by sha of versions+code+args+env | cold 1,615 s -> warm 25 s; TTFT 213 -> 30 s | v4 | deepseek, qwen27b, mxu |
| [precompile-everything-no-live-compiles](precompile-everything-no-live-compiles.md) | real-layout precompile per bucket + live-compile detector | live serving compiles 9 -> 0; n=200 with 0 halts | v4-64 | deepseek-v4 |
| [single-host-processes-on-multihost-slice](single-host-processes-on-multihost-slice.md) | bounds env vars to run a host or a chip of a slice independently | one-host replicas on the v4-64; v5litepod-16 as 4 independent instances, even with a sibling host down | v4-64, v5e-16 | qwen27b, mxu |
| [pod-hardening-and-idempotent-bootstrap](pod-hardening-and-idempotent-bootstrap.md) | OOM/disk hardening at boot, bootstrap from GCS by sha, boot_id checks | rehydration 8 m 18 s on v4 | v4-64, v5e, v6e | spot-automation, glm |
| [same-region-buckets-and-staging](same-region-buckets-and-staging.md) | refusing same-region bucket helper; resumable HF->GCS with sha; header-only census | ~70 MB/s cp (runbook estimate); 185.5 GB staged in ~11 min | all | mxu, qwen-flash-v6e |

## Sharding, collectives, perf

| page | what | headline number | hw | projects |
|---|---|---|---|---|
| [mesh-mapping-feature-axis-intra-host](mesh-mapping-feature-axis-intra-host.md) | feature axis on the 4 chips of a host, expert axis across 8 hosts | feature psum 13.1 us, expert 23.0 us at 4 KiB [measured 2026-12-02] | v4-64 | amazon-ergo, glm |
| [ws32-2d-all-chips-every-layer](ws32-2d-all-chips-every-layer.md) | expert=8 x feature=4, all 32 chips on every layer (native JAX/Pallas) | 122.6 vs PP8 245.6 ms/token at 2K (130.4 at 8K); release 13.57 tok/s, GSM8K 740/770 | v4-64 | glm |
| [fewer-larger-collectives](fewer-larger-collectives.md) | stack same-axis reductions, pack flags, replicate instead of per-step all-gather, small buckets | grouped MoE -13.6 ms (-11.3 %); T=16->2 ITL 239 -> 151 ms | v4-64 | glm, deepseek-v4.1, qwen27b |
| [glm-decode-perf-ladder-d1-d10](glm-decode-perf-ladder-d1-d10.md) | D1 grouped experts, D8 resident bf16, D10, D4 host loop, prefill row pooling | ~14.3 tok/s; prefill 138.85 tok/s; row pooling 3.87x (balanced only) | v4-64 | glm |
| [on-device-decode-loop](on-device-decode-loop.md) | uniform bank sampler, one readback per step/chunk | +5.44 % (13.32 -> 14.05 tok/s) | v4-64 | glm, deepseek-v4.1 |
| [gather-free-selection](gather-free-selection.md) | sort / one-hot / wide rows instead of scalar gathers; small top_k | scalar gather 0.5 vs 440 GB/s; sparse prefill 6.1x; DSA sort 11.4x | v4-64 | glm |
| [step-breakdown-before-tuning](step-breakdown-before-tuning.md) | XPlane category breakdown, slope microbench, device time | Qwen b1 21.9 -> 18.65 ms | v4, v6e | qwen27b, glm, mxu |
| [w8a16-xla-fused-int8-dot-v4](w8a16-xla-fused-int8-dot-v4.md) | int8 weights as a plain XLA dot (fused `convolution(bf16,s8)`) | 2.0x at M=8-64; c1 52.9 -> 82.9 tok/s; opt-in (1/9 quality fail) | v4-8 | qwen27b |
| [mxfp4-in-kernel-decode-gmm-fp4](mxfp4-in-kernel-decode-gmm-fp4.md) | MXFP4 experts packed in HBM, decoded per tile (gmm_fp4 fp4_bf16) | 352 us vs bf16 436 us (m=16, E=16); 1.01-1.15x int8 | v4 | deepseek-v4.1 |
| [lossless-mtp-weight-streaming-bound](lossless-mtp-weight-streaming-bound.md) | MTP with fp32 verify recurrence + post-sampling commit | 47 -> 108 tok/s (2.29x), lossless vs HF fp32 | v4-8 | qwen27b |
| [draft-model-spec-decode-collective-bound-moe-v4](draft-model-spec-decode-collective-bound-moe-v4.md) | separate draft model (DSpark), taps +1 rule, on-device spec round, K per context | Ergo b1 45.6 -> 92.1 tok/s (2.02x) at 2K, 1.63x at 32K; production defaults 101.8 tok/s at 2k (1.99x) [measured] | v4-64 | amazon-ergo |
| [mxfp8-fused-moe-epilogue](mxfp8-fused-moe-epilogue.md) | relu^2 + MXFP8 qdq in the up-kernel epilogue, bitwise equal | b1 -5.9 %, b16 -6.8 % [measured] | v4-64 | amazon-ergo |
| [decode-glue-bundle-qdq-rowgather-onesort-slots](decode-glue-bundle-qdq-rowgather-onesort-slots.md) | Pallas MXFP8 input qdq + row-gather DMA + one-sort sampler + SMEM slot planner, one A/B; certified vs CPU oracle | b1 20.90 -> 18.93 ms (-9.4 %), b16 -8.5 % [measured] | v4-64 | amazon-ergo |
| [lane-table-rope-roll](lane-table-rope-roll.md) | interleaved RoPE with lane tables + rolls, no minor-dim-2 arrays, bitwise | b6 -0.57 ms, b16 -0.79 ms, b1 flat [measured] | v4-64 | amazon-ergo |
| [replica-per-host-fleet-with-router](replica-per-host-fleet-with-router.md) | one TP=4 replica per host + least-outstanding router | 12,921 tok/s at c448 (7 replicas), linear | v4-64 | qwen27b |
| [long-context-gates-and-kv-sizing](long-context-gates-and-kv-sizing.md) | passkey/needle gates w/o ignore_eos; KV sized per rank; VMEM-tiled windows | GLM 128K 77/77; V4.1 needle 12/12 to 126K; Qwen 262K 15/15 on 4 chips | v4 | glm, deepseek, qwen27b |

## Other workloads, determinism, process

| page | what | headline number | hw | projects |
|---|---|---|---|---|
| [vllm-tpu-serving-v5e-v6e](vllm-tpu-serving-v5e-v6e.md) | stock vllm-tpu recipe incl. 70B/Mixtral, Ray TP=16 on v5e-16, resumable matrix controller | 70B cold compile 13-18 min; 132 GB load in ~90 s; 180 cells (v6e 60+30 large, v5e 90) | v5e, v6e | study-a, mxu |
| [pinned-order-deterministic-serving](pinned-order-deterministic-serving.md) | order-pinned matmuls, fixed row sums, fixed-order all-reduce, patched RPA | 177,916/177,916 positions identical on v4/v5e/v6e; costs 1.45-1.73x/step | v4, v5e, v6e | mxu |
| [mxu-probing-and-bit-exact-emulator](mxu-probing-and-bit-exact-emulator.md) | black-box MXU arithmetic probes and a bit-exact CPU emulator | 34,603,008/34,603,008 outputs on 3 generations | v4, v5e, v6e | mxu |
| [instance-replicate-gate](instance-replicate-gate.md) | bitwise battery on every new instance before pooling data | 0 of 14,942,208 outputs differ across instances | v4, v5e, v6e | mxu |
| [spot-small-slices-watcher](spot-small-slices-watcher.md) | small spot QRs, autonomous watcher + promotion, zones by pod life | 249.1 h over 84 pods; longest 70.2 h | v5e, v6e | spot-automation, mxu |
| [pre-registration-and-numbers-ledger](pre-registration-and-numbers-ledger.md) | predictions/gates committed before data; every number from committed JSON; categorical fix criteria | several thousand ledger entries; null fixes rejected unambiguously | any | mxu, glm |
| [parallel-lanes-and-adversarial-review](parallel-lanes-and-adversarial-review.md) | one host + branch per lane, merged once, independent review tagging claims | DeepSeek-V4.1 P0-P4 in ~2 days | v4 | deepseek-v4.1, qwen27b, glm |

Related: [../dead-ends/](../dead-ends/) for what did not work, [../incidents/](../incidents/) for how failures were
diagnosed, [../case-studies/](../case-studies/) for per-project timelines.

Sources: `ergo-private/notes/playbook-src/*.md` ("Proven paths"), `ergo-private/notes/k1..k7-*.md`,
`h1..h3-*.md`, `u1..u6-*.md`, `m1-collectives-measured.md`, `LESSONS.md`, `METHODOLOGY.md`; commit shas spot-checked
against the project repos on 2026-12-02. Ergo pages added 2026-12-03..05 come from the port's private notes
(`ergo-private`, not public); their private-history shas cannot be checked publicly.
