# Case study: DeepSeek-V4-Flash on TPU v4 via vLLM + tpu-inference

Status: **end goal met** 2026-06-20 (faithful Base-table reproduction + long context on 32 chips); publication docs to
2026-07-06; last code commit [private notes: deepseek-v4-port] (2026-07-05). Written 2026-12-02.

Source keys:
- `PS` = `ergo-private/notes/playbook-src/deepseek.md` (incidents #1-#28 are this campaign; #29-#45 are V4.1)
- `K3` = `ergo-private/notes/k3-deepseek.md`; `H2` = `ergo-private/notes/h2-moe-qwen.md`
- Private project repository (harness, docs, benches); model/kernel code is in the private `tpu-inference` fork. Key docs: a handoff, a research log, numbered
  design docs, a technical report (best single summary) and a one-page serving recipe with landmines, added 2026-07-06
  ([private notes: deepseek-v4-port]).

## Goal

Run DeepSeek-V4-Flash correctly on the shared v4-64 pod and reproduce the published Base benchmark table; owner raised
the bar mid-project to "100% = faithful table + long context" ([private notes: deepseek-v4-port]). Speed was secondary.

## Model, hardware, stack

- Model: 284B total / 13B active MoE; MLA + attention sink + sliding window 128 + compressed attention (HCA/CSA) + mHC;
  FP4 experts, FP8 elsewhere. [reported, `K3` §0]
- Hardware: `YOUR_TPU_NAME`, 8 hosts x 4 chips = 32 chips, 32 GiB HBM/chip, 16 MiB VMEM per core.
- Stack: vLLM LKG `a30addc7` + tpu-inference torchax path (fork), jax/jaxlib 0.10.1, libtpu 0.0.41, transformers 5.12,
  torch 2.10+cpu; Ray multi-host. [`PS` header]

## Architecture of the solution

- Finish the existing (incomplete) upstream DSV4 path in a fork instead of writing a new engine (decided by the
  existing-work audit, [private notes: deepseek-v4-port], private commit 2026-06-13).
- Native FP4/FP8 checkpoint streamed from a same-region bucket with the run:ai streamer, **dequantized to bf16 on the TPU
  per shard** (bit-exact vs `convert.py`); host RAM kept at 169-205 GB.
- Faithful recipe: head-TP (`DSV4_SHARD_ATTN=1`, attn_dp=8), `enforce_eager=False`, chunked mbt 256 + `DSV4_DECODE_CACHE=1`
  (prefill through the history-reading decode path), max-seqs 1, `--num-gpu-blocks 64`. Long context: model=8/attn_dp=4,
  max_len 33024, `DSV4_DECODE_COMP_BLOCK=512`. [`PS` proven; `serving_recipe.md`]
- Pallas decode kernel (bit-for-bit vs an XLA TP=1 reference) behind env flags whose OFF path is byte-identical.
- Serving race "closed by construction": every serving-time program precompiled on real layouts (0 live compiles).

## Timeline and turning points

| Date | Event | Evidence |
|---|---|---|
| 2026-06-13 | Existing-work audit: upstream DSV4 MLA `forward()` was a logged no-op; ~22% correct / 50% scaffolding. Pivot to finishing the fork path | [private commit]; `PS` #3 |
| 2026-06-13..15 | Per-op parity vs HF in fp32 and bf16; whole-model parity **through the production loader** caught a fused-weight shard reorder (cos 0.11/0.25 → 1.0), dropped `routed_scaling_factor` and hash routing | `PS` #4, #5; `K3` §1.1 |
| 2026-06-15/16 | Native-checkpoint load: bf16 pre-converted ckpt OOMs host RAM; gcsfuse load 70 min-2 h; switched to run:ai streamer (3.5 min) + on-TPU dequant | `PS` #8, #10 |
| 2026-06-17 | Pallas decode kernel 1.4-4.3x faster at the core, **1.000x end-to-end** (decode is comm/MoE-bound, ~61.2 ms/step) | `RESEARCH_LOG` 2026-06-17; `PS` #21 |
| 2026-06-17..19 | "Different launch id" halt on worker-3 (keystone race), misdiagnosed three times; root cause = live backend compiles during serving; fixed by precompiling on real layouts (compiles 9→5→2→1→0) | `docs/15-worker3-multihost-race-blocker.md`; `PS` #14, #15 |
| 2026-06-19 | MMLU 25-65 vs 88.7 blamed on head-TP numerics; real cause: chunked prefill dropped cross-chunk attention. `DSV4_DECODE_CACHE=1` → MMLU 91.5 (n=200) | `docs/16-chunked-prefill-history-fix.md`; `PS` #16 |
| 2026-06-20 | 8K+ scoring wedge: per-rank KV-block starvation under DPScheduler; KV sized per rank → passkey 100% to 32K. End goal met | [private commit]; `PS` #17 |
| 2026-07-05 | Decode context parallelism `DSV4_DCP` + chunked resumable generation driver | [private commit] |

## Final numbers (32 v4 chips)

| Metric | Value | Label | Evidence |
|---|---|---|---|
| Loglikelihood Base table | MMLU 91.0/91.5 (published 88.7), MMLU-Redux 89.5 (89.4), CMMLU 89.5, C-Eval 89.0, MMLU-Pro 75.0, WinoGrande 78.0; 8/10 rows within 1.96σ | reported | [private notes: deepseek-v4-port] |
| Generation | GSM8K 92, HumanEval 81, MATH 63, TriviaQA 76.5 | reported | same |
| Passkey | 100% at 8K/12K/16K/32K (54/54 + 36/36) | reported | `RESEARCH_LOG` LATEST-9/10 |
| Decode step, b1, max_ctx 2048 A/B | ~61.2 ms/step (16.3 tok/s) | reported | `RESEARCH_LOG` 2026-06-17 |
| Steady single-seq generation (later config) | ~31.5 tok/s; `max_num_seqs=16` 13.9 tok/s (2.3x slower) | reported | `RESEARCH_LOG` (~L1910); `PS` #23 |
| Weight load | 3.5 min, 211-218 s/host, 12.3 GiB/s aggregate (vs gcsfuse 70 min-2 h) | reported | techreport §4 |
| Warm vs cold compile | 38 min cold → 13 min with persistent XLA cache | reported | `RESEARCH_LOG` LATEST-7 |
| Native single-layer parity | layer-0 whole-layer cos 0.999949-0.999955 vs bf16 floor 0.999946; whole mini model cos 0.999891 | reported | `docs/RESEARCH_LOG.md` (~L2352, ~L2601); `HANDOFF.md` (~L1835, mini model) |

The two decode numbers come from different configs and dates and were not reconciled in the sources.

## What made it work

- Audit of "existing work" first; it overturned two plan premises before any code.
- Parity ladder with the production loader in the loop (op parity alone missed three real bugs).
- Floor-relative criteria (engine vs the reference's own bf16-vs-fp32 floor) and runner-vs-runner diffs instead of
  runner-vs-HF on ill-conditioned random tokens.
- Native checkpoint kept compact in host RAM; dequant on TPU per shard.
- An `ExecutableCompileObserver` hooked at `backend_compile_and_load` (not the lowering cache) to count compiles per step.
- Rule set in [private notes: deepseek-v4-port]: serialize TPU access, subagents never touch the TPU, "FIX don't PATCH", ≥3 genuinely
  different attempts before calling something a wall, honest nulls.

## What cost the most

- Keystone multi-host race: ~3 days, 15+ pod runs, 13-38 min per cold warmup (`PS` #14).
- Chunked-prefill misattribution to head-TP numerics: ~2 days (`PS` #16).
- A VM reset reverted pushed work via a bucket rsync that clobbered the git clone (`PS` #6).
- Flaky FP8-dequant crash at load (~60% of builds), later unified with GLM's torchax zero-copy race (`PS` #19).

## Top lessons

1. A passing load-only unit test proves "loads and emits tokens", nothing more; check upstream "support" against source.
2. Run whole-model parity through the production (quantized) loader early.
3. On multi-host serving, any compile after warmup is a potential hang; count backend compiles per serving step and
   precompile on real layouts, not dummies.
4. When accuracy depends on a config knob, bisect the config with a runner-vs-runner diff before suspecting numerics.
5. With DP-pinned scheduling, size the KV pool per rank; turn "spins forever" into a startup error.
6. Kernel microbench wins can be invisible end-to-end when decode is collective/MoE-bound; measure end-to-end first.
7. Batched decode on 32 chips was slower than single-sequence for this path; do not assume batching helps.

## Links

Incidents (by title; grep the title in `incidents/` or use [../INDEX.md](../INDEX.md); `PS` #n = working-notes number): MLA v2 Pallas VMEM OOM in q_nope transpose (#1); fp8 matmul rejected by Mosaic on
v4 (#2); "nobody has ported this" / passing UnitTest means it works (#3); fused-weight split ignored loader shard reorder
(#4); routed_scaling_factor and hash routing silently dropped (#5); VM reset reverted pushed work (#6); single-host jax
init hangs on a multi-host pod (#7); 32-chip load host RAM OOM with pre-converted bf16 ckpt (#8);
`MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` numerically wrong (#9); gcsfuse file-cache thrash (#10); DSV4_* env vars never
reached Ray workers (#12); keystone "different launch id" race (#14, #15); chunked prefill dropping cross-chunk attention
(#16); per-rank KV starvation wedge (#17); long-context VMEM wall in decode kernel (#18); HBM OOM wedges the whole pod
(#20); Pallas decode 1.000x end-to-end (#21); batched decode slower (#23); benchmark harness bugs that looked like model
errors (#27); HellaSwag gap unresolved (#28).

Proven paths (source `PS` "Proven paths"): bring-up ladder; floor-relative criteria; native checkpoint + on-device dequant;
faithful Base reproduction recipe; persistent XLA cache; per-rank KV sizing; dual-convention eval diagnostic ([private commit]).

Dead ends (source `PS` "Dead ends"): JAX model from scratch on a v4-8; pre-converted bf16 checkpoint; requantize to bf16;
gcsfuse with cache < model; dummy-input precompile; `JAX_SHARE_BINARY_BETWEEN_HOSTS=1` alone; Pallas decode kernel for
end-to-end speed; batched decode for throughput; recycling worker-3; v5e/v6e branches (never started, not failed).

Toolbox candidates (private project repository): `parity/dsv4_*_parity.py`, `parity/dsv4_prompt_logprobs_chunk_parity.py` +
`dsv4_plp_diff.py`, `parity/dsv4_comp_tiling_vmem_test.py`, `scripts/mh_test.py`, `scripts/build_vllm_lkg.sh`,
`bench/dsv4_bench.py`, `bench/dsv4_gen_bench.py`, `bench/dsv4_longctx.py`, `bench/bulk_generate.py`; fork
`ExecutableCompileObserver` (`DSV4_OBSERVE_COMPILES`).

Related: [deepseek-v4.1.md](deepseek-v4.1.md) (successor), [glm-5.x.md](glm-5.x.md) (same fork and pod),
[../hardware/v4-64-pod.md](../hardware/v4-64-pod.md).
