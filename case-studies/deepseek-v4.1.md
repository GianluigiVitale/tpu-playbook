# Case study: DeepSeek-V4.1-Flash (MXFP4) on 24 v4 chips

Status: **phases P0-P4 done** 2026-10-25..26 (about 2 days); correctness gates passed; decode speed far below the owner
target (≥50 tok/s per request); a 32-chip ICI runbook was prepared and never run. Written 2026-12-02.
Closest precedent for MXFP4 experts on v4 (Amazon Ergo reuses its `gmm_fp4` kernel and harness ideas).

Source keys:
- `PS` = `ergo-private/notes/playbook-src/deepseek.md` (incidents #29-#45 are this campaign)
- `K3` = `ergo-private/notes/k3-deepseek.md` (§0, §1.2-§1.6, §2); `H2` = `ergo-private/notes/h2-moe-qwen.md`
- Private project repository: a port branch (head 2026-10-26) and two fix branches.
  Docs under [private notes: deepseek-v4-port], harness under
  [private notes: deepseek-v4-port]. Model code in the private `tpu-inference` fork.

## Goal

Port DeepSeek-V4.1-Flash-1017 to the v4 pod quickly with verified correctness against the official model, then reach a
high single-request decode rate (owner target ≥50 tok/s).

## Model, hardware, stack

- Model: 40 layers + 3 MTP layers, 384 routed experts in **MXFP4** (kept packed), Engram tables. [`K3` §0]
- Hardware: workers w0-w5 of `YOUR_TPU_NAME` only (24 chips) because w6/w7 were in use by other work; run as **6 one-host slices
  joined over DCN** (megascale), `TPU_PROCESS_BOUNDS=1,1,1`.
- Stack: tpu-inference v0.32.0, jax/jaxlib 0.11.2, libtpu 0.0.48, tokamax 0.0.17.dev20261015, vLLM `273a04964ed9`.
  [`PS` header]

## Architecture of the solution

- Experts stay MXFP4 in HBM and are decoded inside a Pallas grouped matmul (`gmm_fp4`, integer-bit nibble decode, int32
  containers); bit-exact and 1.01-1.15x of int8 speed. Engram tables live in host RAM (Plan A′: 20.18 GiB weights/chip,
  7.14 GiB headroom measured). Plan B′ (int8 experts) rejected by the ≥5 GiB headroom rule. [`PS` #30]
- **Ray-free SPMD executor** (`executors/spmd_multihost_executor.py`, `TPU_MULTIHOST_BACKEND=spmd`): rank 0 broadcasts
  worker calls through the JAX coordination-service KV store, using only already-open ports. [`PS` #33]
- Per-host packed weight cache built by GCS JSON-API ranged reads (32 streams, coalesced spans, next-layer prefetch),
  stored in `/dev/shm`, sha256-verified; materialize by mmap + copy. [`K3` §2]
- Activation quantization replicated from the official model (`DSV41_ACT_QUANT=all`); per-host persistent compile cache.
- Work organized as parallel **lanes** (one fork branch + one host + one REPORT per lane), each phase closed by an
  adversarial read-only REVIEW tagging every claim [V]/[E]/UNVERIFIED/CONTRADICTED, then numbered decisions D1..Dn.

## Timeline and turning points

| Date | Event | Evidence |
|---|---|---|
| 2026-10-25 | Kickoff handover ([private commit]). P0 lanes: env, kernels, rebase, hook, oracle. Pallas on v4 returned wrong values for some 256-wide tiles (97% wrong at K=5120/N=2304, bk=bn=256): every kernel now gated by a bit-exact identity check, tiles ≥512 | [private commit]; [private notes: deepseek-v4-port]; `PS` #29 |
| 2026-10-25 | Expert format decided by compiled `memory_analysis()` vs `bytes_limit` first, microbench second → MXFP4 packed (Plan A′) | [private notes: deepseek-v4-port] D1; `PS` #30 |
| 2026-10-25 | P1/P2: KV allocated twice + 53.8 GB decode temporaries; gates passed only at gmu 0.05 (bug, not config) → fixed | fork commit; `PS` #31 |
| 2026-10-26 | `TPU_PROCESS_BOUNDS=1,2,3` probed ICI links toward w6/w7 (`ICI fault`, EXIT 134 on 6/6): switched to DCN multi-slice; launchers refuse other topologies | `PS` #32 |
| 2026-10-26 | Ray ports blocked by the pod firewall → SPMD executor | `PS` #33 |
| 2026-10-26 | P3: concurrent requests leaked content between requests (unpaged prefill at batch>1) → hard-refuse max_num_seqs>1, then paged batch + request-isolation gate (56/56 fp32) | `PS` #36 |
| 2026-10-26 | P4 noise lane: bf16 gap to official was missing activation quantization, not bf16 rounding. Gate Q1 PASS 623/636 with a pre-declared bar | [private notes: deepseek-v4-port], `GATE.md`; `PS` #37 |
| 2026-10-26 | P4 perf: 1.9 → 6.5 tok/s b1 after host fixes; ceiling ~12.5 tok/s on DCN (40 latency-bound psums/step) | [private notes: deepseek-v4-port]; `PS` #42 |
| 2026-10-26 | 38-item two-verifier audit: head-TP contraction split, gates passing with 0 comparisons, shipped tree ≠ HEAD, loader not checking completeness → two fix branches | [private notes: deepseek-v4-port]; `PS` #38-#41 |

## Final numbers (24 v4 chips, 6 DCN slices)

| Metric | Value | Label | Evidence |
|---|---|---|---|
| fp32 per-layer parity vs official | ≤1.2e-6 | reported | [private notes: deepseek-v4-port] |
| Decode == re-prefill (fp32) | 32/32 x 3 prompts | reported | [private notes: deepseek-v4-port] |
| bf16 greedy vs official fp8 | 146/148 positions | reported | [private notes: deepseek-v4-port] |
| Gate Q1 (pre-declared) | PASS 616-623 / 636-641 with ACT_QUANT=all; FAIL without | reported | [private notes: deepseek-v4-port] |
| Long context | 128K fits (7.86 x 128K KV/chip at gmu 0.85); needle 12/12 to 126K | reported | [private notes: deepseek-v4-port] |
| Prefill at 128K | ~250 tok/s (126K prompt TTFT ~8 min) | reported | same |
| Decode b1 | 6.5 tok/s (ITL 151 ms ≈ 80 ms device, of which 55-66 ms DCN psums, + ~68 ms host) | reported | `REPORT_perf.md`; `K3` §0 |
| Decode b64 | 112 tok/s aggregate | reported | [private notes: deepseek-v4-port] |
| Per-host cache build | 58 GB/host in 198-237 s; load of all weights 47-48 s/host | reported | [private notes: deepseek-v4-port] |
| Compile cache per host | hits 114-117/121; TTFT 213 s → 30 s | reported | [private notes: deepseek-v4-port]; `PS` #35 |
| DCN all-gather smoke | 24 x 64 MiB in 554 ms (~2.7 GiB/s/chip) | reported | `p2-bringup` |
| `gmm_fp4` vs int8 | 1.01-1.15x of int8 time, bit-exact | reported | `PS` #30 |

## What made it work

- Two independent oracles first (official `inference/model.py` and HF agree to 2.7e-6 in fp32), then a per-op
  teacher-forced harness with mutant self-tests ([private notes: deepseek-v4-port]).
- fp32 parity mode for the MXFP4 GMM (split lhs): MoE rel 2e-3 → 2e-6 (`p3-gaps`).
- Pre-declared quality gate built on the reference's own fp8-vs-fp32 noise (pair p99 3.07 logit).
- Parallel lanes with an adversarial REVIEW per phase and a final two-verifier audit; every log carries host,
  commit+dirty, env and `# EXIT`.
- Lessons imported from GLM (observability toolkit under [private notes: deepseek-v4-port]).

## What failed or limited it

- Topology: 6 one-host slices over DCN make every MoE psum latency-bound (1.3-1.5 ms each); 50 tok/s needs a 32-chip ICI
  slice + async decode + on-device sampling (runbook [private notes: deepseek-v4-port], never run, owner-gated).
- Host overhead: Engram numba pool with 240 threads (50 ms/step) until capped to 16; prep/dispatch ~28 ms, sampling/sync
  ~40 ms.
- bf16 serving is not batch-invariant (isolation 14-19/56 bitwise in bf16 vs 56/56 fp32) (`PS` #43).
- Gates and judges that passed with zero comparisons until the audit (`PS` #39).

## Top lessons

1. Microbenchmark the collective latency floor first: (collectives per step) x (latency) bounds tokens/s before any kernel work.
2. Decide weight format by compiled `memory_analysis()` against `bytes_limit`, then by microbench; on v4 use int32
   containers for sub-byte weights in Pallas.
3. Never trust a new Pallas kernel or tile config on v4 without a bit-exact identity check.
4. Replicate the reference's activation quantization; measure its own noise before setting a bar; declare the bar first.
5. Every gate fails closed: assert comparison count, run a mutant through it once.
6. A sub-slice of a pod cannot form an ICI mesh; trying touches hardware you do not own.
7. Compile caches are per-process on multi-host: every host writes its own.
8. Sharding a contraction dim silently adds a reduction you do not control; validate on a config with every layer type.
9. Plans under-count dense/replicated weights by ~2x (P0 plan 1.7-3.4 GiB/chip vs 5.92 measured).

## Links

Incidents (by title; grep the title in `incidents/` or use [../INDEX.md](../INDEX.md); `PS` #n = working-notes number): Pallas wrong values for some 256-wide tiles (#29); expert-format choice (#30); KV 2x
over-allocation and 53.8 GB temporaries (#31); `TPU_PROCESS_BOUNDS=1,2,3` probed foreign ICI links (#32); Ray ports
blocked → SPMD executor (#33); EngineCore fork after OpenMP threads (#34); compile cache 0 hits on followers (#35);
cross-request content leak (#36); missing activation quantization (#37); head-TP contraction split (#38); gates passing
with zero comparisons (#39); shipped tree ≠ HEAD (#40); loader not checking all params loaded (#41); DCN latency floor
(#42); bf16 not batch-invariant (#43); `pkill -f` killed the agent's own ssh shell (#44); indexer top-k overlap 1.0 did not
discriminate at short T (#45).

Proven paths (source `PS` "Proven paths", `K3` §2): V4.1 lane + adversarial-review method; official-code oracle; pre-declared
quality gate; per-host packed cache via ranged reads; per-host compile cache; SPMD executor over coordination-service KV.

Dead ends: Upstream Pallas mHC and explicit-add Sinkhorn as decode wins (same ITL, different tokens); hierarchical / rs_ag
collectives to beat the DCN psum floor; 50 tok/s per request on 6 DCN slices; Plan B′ int8 experts at EP=24; copying rank 0's
compile cache to followers.

Toolbox candidates: [private notes: deepseek-v4-port] (job queue and chain shell scripts: `q6.sh`, `chain*.sh`, `jobs*.txt`, `st.sh`), [private notes: deepseek-v4-port]; fork `executors/spmd_multihost_executor.py` and perf tools `scripts/dsv41_p4p/` (perf_step,
trace_summary, hlo_dcn, coll_chain, flight_summary, api_perf; not in the project repository, per [private notes: deepseek-v4-port] §0); `gmm_fp4` (public reference copy at
`ergo-tpu-v4-64/tests/fixtures/third_party/gmm_fp4.py`).

Related: [deepseek-v4.md](deepseek-v4.md), [amazon-ergo.md](amazon-ergo.md), [glm-5.x.md](glm-5.x.md),
[../hardware/v4-64-pod.md](../hardware/v4-64-pod.md).
