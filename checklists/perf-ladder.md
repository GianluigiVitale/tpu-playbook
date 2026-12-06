# Checklist: perf ladder

Last updated 2026-12-02. Start only after parity gate G8 ([parity-gates.md](parity-gates.md)). Generalized from
`ergo-private/notes/METHODOLOGY.md` §2.2 and the measured levers in `notes/LESSONS.md` §5. Path keys: `notes/` =
`ergo-private/notes/`. Label every number [measured]/[estimate]/[unverified].

## Step 0: classify the step (before any lever)

- [ ] Batch sweep 1 / 8 / 32: if tok/s grows about linearly with batch, the host is the limit, not the device (a co-tenant
      ran 7-25x below plan for this reason) -> on-device loop first (`notes/LESSONS.md` §8.72).
- [ ] Decode step by **slope**: (T(72) - T(8)) / 64, min of 3; host overhead = TPOT - device step, never from a profiled
      gap (the profiler inflated an inter-step gap 0.73 -> 4.24 ms) (`notes/LESSONS.md` §8.44, §8.46).
- [ ] Device time from traces, not `block_until_ready` (adds ~138 us/call and hid a 2.83x device-time gap)
      (`notes/LESSONS.md` §6.16).
- [ ] Category table from one 2-3-step trace on **one host** (collectives incl. waits / custom calls / gathers / fusions /
      sort / copies / control) (`notes/LESSONS.md` §6.11-6.12; trace budget 320 MiB raw/host).
- [ ] Floors: collective chain on the real mesh (v4-64: ~13-38 us per axis, ~53-56 us all-32 warm (~31-47 / ~63-88 us first run),
      [../hardware/v4-64-pod.md](../hardware/v4-64-pod.md#4-measured-collectives)); weight-streaming roofline
      (v4 bf16 ~1.12-1.16 TB/s measured).
- [ ] Warm vs cold separated (first-run collectives ~2x); headline tok/s profiler-free, slowest host, first token excluded,
      >= 2 repeats; TTFT, cold load and compile reported separately.

## Lever order (largest measured precedents first)

| Lever | Measured precedent | Evidence |
|---|---|---|
| Keep the decode loop on device; uniform random bank placed once per request | GLM: +4.3-5.4 % (votes 3 -> 2); V4.1 vLLM had ~68 ms host vs 78-80 ms device per token | `notes/LESSONS.md` §5a.1, §8.39 |
| Fewer collectives per layer; stack same-axis reductions; pack flags into an existing exchange | grouped MoE 10 collectives + 27 launches -> 2 + 2: -13.6 ms (-11.3 %), ~2x the isolated estimate; 8 psums -> 1: 2.0 -> 1.0 ms; 1,341 -> 741 psums/step | `notes/LESSONS.md` §5a.3-5a.4, §6.4 |
| Fuse mesh axes when the math allows (A/B on your mapping) | true for the e8f4 cold run (one 32-way psum 63 us < expert + feature in sequence 84 us); with the feature axis inside one host a two-stage psum was faster in a micro-bench (21.7 vs 46.2 us at 4 KB) and equal in-program ([DE-xla-level-psum-variants-ici-v4-64](../dead-ends/xla-level-psum-variants-ici-v4-64.md)) | `notes/m1-collectives-measured.md`; `notes/r1-tpu-results.md` W2 |
| Pad decode rows to 8; smallest decode bucket; psum only live rows | bf16 M=1 13.31 vs M=8 12.03 ms; b1 token bucket T=16 -> 2: 239 -> 151 ms; padding taxes collectives (17.3 us at 16 rows vs 26.7 at 64) | `notes/LESSONS.md` §5a.7, §8.44 |
| MoE straggler: log max-routes-per-owner | combine psum = 27 us wire vs 238-374 us observed, ~30 ms of a 70 ms step | `notes/LESSONS.md` §5a.6 |
| Kill per-step copies and op count | `lax.scan` over stacked weights copied ~3.7 ms/call (v6e); ~11k small fusions = 22 ms (V4.1); a narrow table relaid out every step 0.25 ms; f32 pool cast 1.5 ms/step | `notes/LESSONS.md` §5a.8, §5a.11-5a.12 |
| Replicate explicitly instead of per-step weight all-gather | 315 MB, 2 x 2.9 ms per step; +0.44 GiB/chip | `notes/LESSONS.md` §5a.9 |
| Row gathers / sort / one-hot instead of scalar gathers | 0.5 GB/s vs 440 GB/s; DSA chain 23.2 -> 2.0 ms | `notes/LESSONS.md` §5a.10 |
| Cap host thread pools | 240 threads -> 16: host 50 -> 1.6 ms/step | `notes/LESSONS.md` §3.18 |
| Persistent compile cache keyed by versions + code + model args + compile env | cold 1,615 s -> warm 25 s; TTFT 213 -> 30 s; a wrong-profile cache silently cost 12.3 quality points | `notes/LESSONS.md` §3.13 |
| Prefill: >= 512 rows per expert panel; bound global-layer loops by real length, not max_ctx | 1,024-row calls 3.87x vs 128 on balanced routes, 1x on concentrated; DSV4 step scaled with max_ctx | `notes/LESSONS.md` §8.43, §8.46 |
| Speculative decoding only when the step is weight-streaming bound | Qwen MTP 2.29x (47 -> 108 tok/s); GLM MTP 0.95-1.02x | `notes/LESSONS.md` §8.48 |

## Mesh and kernel decisions

- [ ] Alternative meshes are closed by **bounding from one-layer timings** before building (GLM: 2D expert x feature
      122.6 ms vs PP8 245.6 ms; 206 ms of PP8 were stage waits) (`notes/LESSONS.md` §8.42).
- [ ] Kernel tuning: validate correctness at every timed shape first (identity gate), v4 megacore ON, per-M tile table; no
      upstream v4 tile tables exist, build your own (`notes/LESSONS.md` §8.49).
- [ ] Every kernel win is confirmed **end-to-end on the full slice** (DSV4 attention kernel 1.4-4.3x at the core = 1.000x
      end-to-end while collective-bound) (`notes/LESSONS.md` §5b).
- [ ] Small-M dense GEMMs stay on XLA unless an A/B shows otherwise (Pallas ~5x XLA at M <= 64; +126 % on a Llama-8B
      prefill) ([../hardware/v6e.md](../hardware/v6e.md#2-numerics-and-kernels)).

## Decision rule per lever

- [ ] Predicted gain written before the run.
- [ ] Interleaved A B A ... A within one attempt, quiet hosts (record 1-min loadavg of all hosts, discard runs above ~20;
      `nice -10`); a pristine run under co-tenant load was 5.4x slower; identical runs spread 0.92-1.05
      (`notes/LESSONS.md` §8.45).
- [ ] Call a change only beyond max(5 %, 2x pristine spread) **and** only if it recurs in a second attempt.
- [ ] Report p99 with p50 (bounded buffers: -44 % median, p99 1.9 -> 3.3 ms) (`notes/LESSONS.md` §8.47).
- [ ] Re-run parity (G8 short form) after every shipped lever; one change per step.
- [ ] Log every lever shipped / rejected / killed with reason and number in a ledger (sha, config, date).

## Measured nulls (do not retry without new evidence)

PP8 for batch-1 decode; MTP on GLM; hierarchical psum / RS+AG (f32 == bf16 latency); fused feature reductions (zero
tokens on TPU); LSE-merge decode; upstream fused EP MoE (35.39 MiB VMEM on v4); 2048x512 tiles; packed FP8 conversion
(2.5x slower); `JAX_SHARE_BINARY_BETWEEN_HOSTS=1`; vLLM+Ray multi-host for GLM (~3.3 tok/s); `fori_loop` blocked recompute
(3.6x slower); compiler flags and tile retiles neutral at fixture scale (0.971-1.029 vs pristine spread)
(`notes/LESSONS.md` §5b; `notes/k2-glm-research.md` L103-105). See [../dead-ends/](../dead-ends/).
