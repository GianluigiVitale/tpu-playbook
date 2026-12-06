# dead-ends/

Ideas that were tried and abandoned, with the measured reason, the cost, and the conditions under which they would be
worth revisiting. Template: [../templates/dead-end.md](../templates/dead-end.md). Check here before trying something
that "should obviously work". A dead end is often specific to a regime (v4's 16 MiB VMEM, a collective-bound step, the
shared pod's firewall): read "Revisit only if" before dismissing an idea for your case.

Verdicts: **dead** = do not retry; **dead-on-this-hw** = fails on the hardware/config named; **parked** = conditions to
revisit are listed. All numbers are [reported] from the source projects unless the page says otherwise.

## Infra, pod and storage

| page | tried | result | verdict | revisit if |
|---|---|---|---|---|
| [simulate-maintenance-event-single-worker-reboot](simulate-maintenance-event-single-worker-reboot.md) | reboot one frozen v4 worker with `simulate-maintenance-event --workers=0` | whole slice restarted (8 workers dark), QR deleted and re-queued | dead | Google ships per-worker reset |
| [whole-checkpoint-in-one-host-ram](whole-checkpoint-in-one-host-ram.md) | pre-converted bf16 ckpt per host; 274 GB ckpt on w0 | host RAM OOM; w0 thrash, unreachable, pod lost | dead | never; stream + shard + per-host budget |
| [gcsfuse-model-loading](gcsfuse-model-loading.md) | weights / listings through gcsfuse | 4 MB/s; 1,045 s/shard; 5.7x amplification; wedged shells | dead (parked for parallel eager reads on v6e) | quick one-off v6e reads only |
| [ssh-key-revival-on-full-disk-pod](ssh-key-revival-on-full-disk-pod.md) | key/metadata/OS Login fixes for "Server refused our key" | nothing worked; root cause full boot disk; pod recreated | dead | never first; guard disk space |
| [hot-attach-data-disk](hot-attach-data-disk.md) | `tpu-vm attach-disk` on a running VM | backend internal error | dead | Google supports hot-attach |
| [large-spot-slices-and-on-demand-v6e](large-spot-slices-and-on-demand-v6e.md) | v6e-32 / v5e-64 spot, on-demand v6e, EU v5e-4, zone-US-east | 0/746 landings; refused; mean life 0.5 h | dead (as of 2026-10) | quota/capacity changes |
| [ray-multihost-on-v4-pod](ray-multihost-on-v4-pod.md) | vLLM + Ray across the 8 hosts | firewall blocks ports; ~60 % flaky builds; ~3.3 tok/s GLM | dead on this pod | own firewall; else SPMD executor |
| [tpu-process-bounds-subslice](tpu-process-bounds-subslice.md) | `TPU_PROCESS_BOUNDS=1,2,3` for a 24-chip sub-slice | ICI fault probing foreign hosts | dead on shared pod | you own the whole slice |
| [compile-cache-shared-across-hosts](compile-cache-shared-across-hosts.md) | copy rank 0's cache to followers; shared GCS cache; torch_xla cache | 0 hits; every hit recompiled; mixed caches | dead | portable cache entries documented |

## Loading, compile, runtime

| page | tried | result | verdict | revisit if |
|---|---|---|---|---|
| [moe-requantize-bf16-on-v4](moe-requantize-bf16-on-v4.md) | `MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` | numerically wrong on v4 | dead | upstream semantics change + bit-exact check |
| [share-binary-between-hosts-as-halt-fix](share-binary-between-hosts-as-halt-fix.md) | `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` as halt/race fix | GLM retracted same day (kernel OOB); DSV4 race persisted | dead as a fix | never |
| [dummy-input-precompile](dummy-input-precompile.md) | precompile buckets with dummy inputs | layouts differ, live compiles remain; SIGSEGV at large buckets | dead | never; precompile with real outputs |
| [aliasing-donation-to-fix-fragmentation](aliasing-donation-to-fix-fragmentation.md) | sharding pins, inner donation, KV alias for 128K at dcp=1 | inert by construction | dead | copy is in the outermost executable |
| [observing-the-production-program](observing-the-production-program.md) | debug/hidden callbacks, layer instrumentation, interpreter/barrier arms | changed the program; OOM/SIGSEGV; ~29 GB/chip copy | dead as evidence | never; offline dumps instead |
| [stock-tpu-inference-attention-on-v4](stock-tpu-inference-attention-on-v4.md) | stock RPA v3 on v4 | `Unsupported tpu_version=4`; tiles overflow 16 MiB VMEM | dead-on-this-hw | upstream v4 case; else overlay tiles |
| [quantized-checkpoint-paths-vllm-tpu](quantized-checkpoint-paths-vllm-tpu.md) | runtime FP8, INT8 FusedMoE, legacy/static FP8, flax_nnx + compressed-tensors, "jetpack" | unsupported / errors; 75 rows for a phantom backend | dead on 0.20.0 | per-release re-check |
| [stock-vllm-tpu-030-mtp-and-prefix-cache-on-hybrid](stock-vllm-tpu-030-mtp-and-prefix-cache-on-hybrid.md) | stock MTP and prefix caching on a GDN hybrid | corrupted output at "3x"; one shared state slot; chip halt | dead on stock 0.30 | release fixes hybrid coordination |

## Performance

| page | tried | result | verdict | revisit if |
|---|---|---|---|---|
| [pipeline-parallel-single-stream-decode](pipeline-parallel-single-stream-decode.md) | PP8 / PP16 for batch-1 decode | 245.6 ms vs 130.4 ms (WS32); early variant 58.8 s/body | dead for latency | many sequences in flight |
| [faster-attention-kernel-on-collective-bound-step](faster-attention-kernel-on-collective-bound-step.md) | faster Pallas decode; sparse DSA at 256K | 1.000x end to end; dense 1.8x faster than sparse | dead-on-this-hw | step no longer collective-bound |
| [batched-decode-on-comm-bound-pod](batched-decode-on-comm-bound-pod.md) | max_num_seqs=16 on DSV4 32 chips | 13.9 vs 31.5 tok/s (2.3x slower) | dead-on-this-hw (that engine) | on-device loop, non-serialized prefill |
| [mtp-on-collective-bound-step](mtp-on-collective-bound-step.md) | GLM MTP R2/R3 | 0.95-1.02x; long outputs diverged | dead-on-this-hw | step weight-streaming bound |
| [hierarchical-collectives-dcn-floor](hierarchical-collectives-dcn-floor.md) | hierarchical psum / RS+AG on DCN; 50 tok/s target | no gain; f32 == bf16 latency; ceiling ~12.5 tok/s | dead-on-this-hw | one ICI slice |
| [xla-level-psum-variants-ici-v4-64](xla-level-psum-variants-ici-v4-64.md) | hier / barrier-pinned / recursive-doubling chip psum on v4-64 ICI (Ergo) | flat fastest; b16 56.6 -> 72-99 ms; cost is straggler wait | dead-on-this-hw | expert load balanced; then custom Pallas AR |
| [moe-allgather-replacement-and-live-row-psum](moe-allgather-replacement-and-live-row-psum.md) | MoE all-gather replacement; live-row psum | 290.76 ms regression; physical reductions 391 -> 466 | dead | never judge by profiler names |
| [cpu-bitwise-decode-rewrites](cpu-bitwise-decode-rewrites.md) | fused feature reductions, local LSE merge, global-max attention | 0 tokens / 17/29 tokens / token diff at index 5 | dead under exact-token contract | statistical contract + full-step gain |
| [packed-fp8-software-conversion-v4](packed-fp8-software-conversion-v4.md) | packed FP8 -> bf16 conversion (D9) | ~2.5x slower; floor 43 of 46 us per 3 MB | dead-on-this-hw | native FP8 hardware |
| [upstream-fused-ep-moe-kernel-v4](upstream-fused-ep-moe-kernel-v4.md) | public fused EP MoE kernel | 35.39 MiB VMEM vs 16 (no compile); 0.0155 off at EP=1 on v6e | dead-on-this-hw | v5e/v6e, or re-tiled <= 8 MiB |
| [router-onehot-select-at-b16](router-onehot-select-at-b16.md) | bitwise one-hot select of router weights instead of a gather (Ergo glue2) | exact on CPU and standalone; b16 decode not bitwise in-program (7/16 lanes) | dead-on-this-hw | oracle certification replaces bitwise gate and a single-flag gain shows |
| [hot-expert-replicas-at-b16-after-placement](hot-expert-replicas-at-b16-after-placement.md) | 8 hot-expert replicas per layer on top of rs1 placement | b16 -0.35 ms (< 0.5 ms floor), b1 +0.18 ms | no-go | holder choice in an SMEM prologue; batch >> 16 |
| [upstream-tpu-inference-sweep-collective-bound-moe-v4](upstream-tpu-inference-sweep-collective-bound-moe-v4.md) | mine upstream tpu-inference for a collective-bound MoE on v4 | mostly not applicable; 2 small glue levers survived | mostly-not-applicable | see page |
| [pallas-int8-widening-and-dequant-then-dot](pallas-int8-widening-and-dequant-then-dot.md) | Pallas int8 widening; upstream quantized_matmul; XLA dequant-then-dot; W8A8 Mosaic | 160 GB/s; 30 GB/s; slower than bf16; no compile | dead-on-this-hw | Mosaic int8 / v4 tables upstream |
| [rejected-pallas-tile-and-grid-levers](rejected-pallas-tile-and-grid-levers.md) | unowned-slot grids, 2048x512 tiles, N512 panels, decode_cache, flags | all slower or neutral; p99 regressions | dead at measured shapes | other shapes / 128 MiB VMEM |
| [blocked-prefill-and-loop-recompute-for-memory](blocked-prefill-and-loop-recompute-for-memory.md) | blocked prefill / fori_loop recompute for a 5-shot OOM | OOM persisted (weights were the problem); loop 3.6x slower | dead for that OOM | attention activations dominate HBM |
| [eight-concurrent-32k-conversations-glm](eight-concurrent-32k-conversations-glm.md) | 8 concurrent 32K chats on GLM-5.3 | OOM at decoder compile | dead-on-this-hw | smaller KV / fewer programs |
| [synthetic-weight-speed-numbers](synthetic-weight-speed-numbers.md) | speed/correctness on synthetic or random weights | unequal replicas; unwritten output slots; invalid e2e bars | dead as final evidence | early timing with checks only |

## Numerics, process, research

| page | tried | result | verdict | revisit if |
|---|---|---|---|---|
| [zero-tolerance-bitwise-parity](zero-tolerance-bitwise-parity.md) | bitwise / sub-0.01 parity gates (qwen-flash-v6e fixture; GLM vs legacy engine) | qwen-flash-v6e never ran the full model in 7 days; GLM ~3 weeks no result | dead as a gate | never; oracle + near-tie + FP64 adjudication |
| [matmul-precision-highest-as-fix](matmul-precision-highest-as-fix.md) | global `JAX_DEFAULT_MATMUL_PRECISION=highest` | failed fresh confirmation; broke Mosaic | dead as fix | diagnostic only |
| [long-greedy-equality-as-gate](long-greedy-equality-as-gate.md) | long greedy equality across runs/hw/backends | 29.6 % exact under batching; ~55-72 % differ across stacks | dead as a gate | bit-pinned mode |
| [per-probe-evidence-bureaucracy](per-probe-evidence-bureaucracy.md) | declarations, sealed receipts, reviewers around every run | wall time went to wrappers/sealers, not the model | dead at that weight | keep lightweight provenance |
| [from-scratch-engine-before-bring-up](from-scratch-engine-before-bring-up.md) | from-scratch JAX model on v4-8 before using the existing path | plan overturned by an audit: the upstream path already existed | dead as first step | after bring-up + measured bottleneck |
| [upstream-pr-as-delivery-path](upstream-pr-as-delivery-path.md) | ship via upstream tpu-inference PRs | unmerged after ~3 months (`ready` label, fork network) | parked | maintainer sponsor |
| [libtpu-flags-to-change-mxu-order](libtpu-flags-to-change-mxu-order.md) | libtpu/XLA flags to reproduce another generation's order | no flag changed M >= 8 order | dead | libtpu exposes order controls |
| [xprof-utilization-and-v5e-counters](xprof-utilization-and-v5e-counters.md) | XProf utilization/MXU %, v5e counters and power | 122/122 empty counters; 60/60 no power meter | dead on those VMs | new xprof / counter protos |
| [mxu-drift-mechanism-hypotheses](mxu-drift-mechanism-hypotheses.md) | FTZ, col16, famA at large K, ORDER-ISO, moonshots, judge noise | each falsified (pre-registered) | dead | new hw/libtpu arithmetic |
| [fit-reduction-order-to-xla-row-sums](fit-reduction-order-to-xla-row-sums.md) | fit a summation order to XLA's f32 RMSNorm/softmax row sums | 0 candidate orders reproduce them; v4 vs v5e differ with identical HLO | dead | XLA exposes its row-reduction tree; else `fixed_sum` |
| [full-order-pinning-in-production](full-order-pinning-in-production.md) | bitwise cross-generation pinning as the serving default | works (177,916/177,916) but 1.73x / 1.54x / 1.45x per decode step (v4/v5e/v6e) | dead as default | bitwise identity is a hard requirement |

Related: [../proven-paths/](../proven-paths/) for what replaced these, [../incidents/](../incidents/) for the diagnoses.

Sources: `ergo-private/notes/playbook-src/*.md` ("Dead ends" sections and incidents), `ergo-private/notes/h1..h3-*.md`,
`k1..k7-*.md`, `LESSONS.md` §5b; commit shas spot-checked against the local repos on 2026-12-02.
