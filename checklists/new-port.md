# Checklist: new port (before writing model code)

Last updated 2026-12-02. Each item names the precedent that justifies it, so you can judge whether it applies. Path keys:
`notes/` = `ergo-private/notes/`.

What consistently worked: first light early (Qwen3.8-27B ~1 h), oracle right after, real weights through the production
loader early, one real layer per layer role, parallel lanes merged once with an adversarial review, numeric gates written
before data, perf only after correctness. What consistently cost weeks: changing the correctness authority mid-project,
sub-ulp chases below the measured floor, tests whose geometry cannot fail, trusting CPU equality for TPU, trusting agent
"PASS", kernel wins that vanish end-to-end (`notes/METHODOLOGY.md` §1.1).

## A. Learn from what exists (30 min)

- [ ] Read the closest [case study](../case-studies/) (dense? MoE? MLA / sparse attention? FP8 / MXFP4 weights? serving
      engine or native JAX?) and grep `incidents/` for the model's features and your target generation.
- [ ] Audit existing work before building on it: DSV4's inherited port was ~22 % real, ~50 % scaffolding; "nobody has
      ported this" and "a passing UnitTest means it works" were both wrong (`notes/playbook-src/deepseek.md` incident 3).
- [ ] Check [../toolbox/](../toolbox/) and `notes/METHODOLOGY.md` §3 (39 tools with source -> target paths) before writing a
      loader, launcher, parity harness, waiter or census.

## B. Day-1 contracts (commit before any real-weight run; frozen by sha)

- [ ] **Quality authority** chosen once: oracle (fp32 on the *dequantized* release weights, never your bf16 copy), the
      statistical contract (e.g. p90 |dlogprob| bar) and the task suite. GLM lost weeks to 4 authority pivots
      (`notes/LESSONS.md` §8.1, §1.1).
- [ ] **Near-tie contract** for router top-k and sampler (threshold from an independent FP64 reference, fixed in
      advance) (`notes/LESSONS.md` §8.2).
- [ ] **Speed gates** with an anchor (GLM-5.3 on the same pod: 13.57 tok/s, ~67 ms model-only) and an "accept and finish"
      exit (`notes/METHODOLOGY.md` §2.0).
- [ ] **Stop rules**: sub-ulp localisation time-boxed to 1 day; a failing config is never rerun unchanged; 3 documented
      attempts then owner decision; every perf lever has a predicted gain written first. qwen-flash-v6e never ran its full
      model after a week of sub-ulp work (`notes/playbook-src/qwen.md` A).
- [ ] Route choice with a numeric **switch trigger** (e.g. "if stock engine + overlay is not at X by day 2, go native")
      (`notes/LESSONS.md` §8.67).

## C. Fit and layout on paper

- [ ] HBM per chip from `bytes_limit` (v4: 30.75 GiB), **>= 5 GiB headroom**; weight format decided by a compiled
      `memory_analysis()` first, speed second (`notes/playbook-src/deepseek.md` incident 30; [../hardware/](../hardware/)).
- [ ] Host RAM per host: checkpoint bytes each host will hold during load vs 400 GiB and the `user.slice` cap; never a
      whole checkpoint on one host; engines that load the full model on every host before sharding are out
      (`notes/playbook-src/deepseek.md` incident 8; `notes/playbook-src/ops-infra.md` incident 7).
- [ ] Native dtypes of the target: v4 has no fp8/fp4/int4 MXU -> in-kernel per-tile decode, never whole-matrix dequant
      ([../hardware/tpu-v4.md](../hardware/tpu-v4.md#1-chip-at-a-glance)).
- [ ] Mesh from measured topology and collective latency, not assumptions; one model instance across hosts only if it
      cannot fit one host (Qwen3.8-27B served one replica per v4-8 host; cross-host TP reintroduced GLM's failures)
      ([../hardware/v4-64-pod.md](../hardware/v4-64-pod.md); `notes/u2-other-repos.md` L113).
- [ ] Count collectives per layer per token and multiply by the measured floor (~35 us x 64 layers ~ 2.2 ms per
      collective-per-layer) before promising a tokens/s number.
- [ ] Prefill design is token-batched, never decode-per-token (GLM's 256K prefill took 8,152 s that way)
      (`notes/METHODOLOGY.md` §2.0).

## D. Reference and fixtures

- [ ] Two independent oracles that agree (e.g. port of the reference engine + an FP64 NumPy restatement importing none of
      your code; agreement ~3e-6 rel fp32) before either is trusted (`notes/LESSONS.md` §8.3, §8.7).
- [ ] Fixtures that can fail: non-unit norm weights, router bias that changes top-k, nontrivial gates; a mutation list each
      test must catch (`notes/LESSONS.md` §8.4).
- [ ] Geometry that exercises windows and chunk boundaries (e.g. T in {65, 511, 512, 513, 1030, 4097}; last chunk < window)
      (`notes/LESSONS.md` §8.5-8.6).
- [ ] Real weights through the production loader early (shard reorder and dropped scale factors only show there)
      (`notes/LESSONS.md` §8.10).

## E. Environment and process

- [ ] Versions pinned and recorded (jax, jaxlib, libtpu, engine fork sha, Python 3.12); env from a hashed lock
      (`notes/LESSONS.md` §7.3).
- [ ] Repo layout: `runs/<UTC>-<sha>-<cfg>/` immutable; receipts (JSON) in git, raw data in the bucket; goldens tar + sha in
      the bucket, re-recordable only by an owner-approved command.
- [ ] CPU path first: tests with `JAX_PLATFORMS=cpu`, cpu32 shard_map, CPU AOT against the target topology, 8-process gloo
      rehearsal of distributed init ([parity-gates.md](parity-gates.md) G1-G3).
- [ ] Chip-time window requested from the slice owner with pilot-measured chip-hours (or 2x the estimate) ([../ops/shared-pod.md](../ops/shared-pod.md)).
- [ ] Then [pre-launch.md](pre-launch.md) before the first pod run.
