---
id: INC-ker-2026-06-13-vmem-oom-borrowed-tiles
title: "Ran out of vmem ... of 16.00M": kernels and tile defaults from v5e/v6e-era code overflow v4's 16 MiB VMEM
date: 2026-06-13 / recurring (last seen 2026-10-26)
project: deepseek-v4, glm-5.x, qwen3.8-27b, deepseek-v4.1
tags: [symptom:crash, layer:kernel, hw:v4, hw:v4-8, hw:v4-64, stack:pallas, stack:mosaic, stack:tpu-inference]
status: mitigated
---

# Borrowed kernel tiles overflow v4's 16 MiB VMEM

## Context
v4 has 16 MiB VMEM per TensorCore (`jax/_src/tpu_info.py`; v5e/v6e have 128 MiB per `notes/playbook-src/qwen.md` §B2). Occurrences:
1. DeepSeek-V4-Flash, 2026-06-13, v4-8, jax 0.10.1 / libtpu 0.0.41: upstream MLA v2 kernel, `prepare_q_nope_inputs`
   transposes `ql_nope[128,384,512]` with hardcoded `xpose_pipeline(n_tile=128, m_tile=32)`.
2. GLM-5.2, 2026-07-08, v4-64: MLA decode kernel on the gate-off DCP path, KV page = block_size 512 x dcp 4 = 2048 tokens.
3. GLM-5.2 greenfield, 2026-09-19/20, v4-64: public tpu-inference fused EP MoE kernel adapted to EP32.
4. Qwen3.8-27B, 2026-10-03, v4: GDN v3 mixed tile 128.
5. DeepSeek-V4.1, 2026-10-25/26, one v4 chip, jax 0.11.2 / libtpu 0.0.48: `gmm_fp4` and P0 benchmark tile sweeps.

## Symptom
```
RESOURCE_EXHAUSTED: Ran out of vmem. Used 24.45M of 16.00M vmem. Exceeded by 8.45M.      (1)
RESOURCE_EXHAUSTED: Allocation (size=17301504) would exceed memory                       (2)
```
(3) compile failed on all 8 hosts, needing 35.39 MiB vs 16 MiB; (4) tile 128 always fails (PER_SEQ VMEM OOM);
(5) P0: 38 configs failed to compile (VMEM OOM or block not divisible by 128); P1: tm=512 with down tn=1024, and fp4
tk=5120 at tm >= 64, fail. In (1) the audit had predicted a block-size NotImplementedError instead.

## Root cause
Tile/block defaults and scratch layouts were sized for v5e/v6e VMEM. (1) double-buffered `bf16[32,128,512]` windows =
24.45 MiB. (2) the gathered 2048-token page needs a 16.5 MB buffer. (3) compiler layout padding, temporaries and spills
(4.99 MiB of spill slots) on top of a declared 10.2 MB scratch. In (5) raising `vmem_limit_bytes` to 30 MiB changed
nothing [reported].

## How it was attacked
- What worked: run the upstream kernel tests on v4 itself; reproduce on one chip (VMEM per core is the same on the
  sub-cube and the pod); bounded real-geometry admission compile on all hosts before any numerical trial (3); per-config
  sweeps that record compile failures as data (5).
- Dead ends: raising `vmem_limit_bytes` (5); trusting the declared scratch estimate (3, see 008).

## Fix
- (1) `_xpose_tiles()` shrinks to (min(n,64), min(m,16)) only when `device_kind == "TPU v4"`; other chips byte-identical
  ([private notes: deepseek-v4-port]). 3 configs still hit `17.18M of 16.00M` (bkv_p=8, page 128): choose v4-sized blocks at model level.
- (2) use the DCP kernel path whose local page stays ~512 tokens (~4.5 MB buffer) [reported].
- (3) rejected at memory admission; no redesign attempted.
- (4) tile 64 at VMEM fraction 0.9 or tile 32 at 0.7 (see 008).
- (5) a per-M tile table built only from configs that compiled and passed the identity gate.

## Cost
Under one session each for (1), (4), (5); (3) cost the fused-EP experiment (no numerical or latency trial ran) [reported].

## Generalizable rule
Assume every Pallas kernel borrowed from v5e/v6e-era code (tpu-inference, Tokamax, MaxText) has tiles sized for 8x more
VMEM. Run a VMEM admission compile on v4 at every bucket before planning around it, gate shrunk tiles on
`device_kind`, and keep a per-shape v4 tile table built from configs that both compile and pass the identity gate.

## Evidence
- [private notes: deepseek-v4-port] "Blocker 1"
- GLM RESEARCH_LOG 2026-07-08 18:20 and "(later)" entries ([private notes: glm-5.x])
- [private notes: glm-5.x] "Public fused EP MoE"
- [private notes: Qwen3.8-27B] T6
- [private notes: deepseek-v4-port] item 3 (private commit)
- `ergo-private/notes/playbook-src/deepseek.md` §1; `notes/playbook-src/glm.md` §35; `notes/u4-vllm-tpu-state.md` §4;
  `notes/LESSONS.md` §2 item 4
- Related: [008 estimator under-count](008-vmem-estimators-under-count-scoped-vmem-on-v4.md),
  [009 RPA v3 no v4 case](009-rpa-v3-notimplementederror-tpu-version-4.md),
  [010 VMEM grows with context](010-vmem-wall-from-context-sized-untiled-operand.md), [hardware v4](../../hardware/tpu-v4.md)
