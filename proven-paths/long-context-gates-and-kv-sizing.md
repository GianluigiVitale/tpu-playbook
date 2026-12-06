---
id: PP-long-context-gates-and-kv-sizing
title: Long context (32K-262K) on v4 - passkey/needle gates without ignore_eos, KV pools sized per rank by construction, VMEM-tiled attention windows
projects: [glm-5.x, deepseek-v4, deepseek-v4.1, qwen3.8-27b]
tags: [layer:serving, layer:kernel, layer:evaluation, hw:v4-64, stack:vllm, stack:pallas]
last-verified: 2026-10-26 on 24 v4 chips (DeepSeek-V4.1); 2026-10-03 on v4-8 (Qwen3.8-27B); 2026-07-25 on v4-64 (GLM-5.2)
---

# Long-context gates and KV sizing

## When to use
Claiming a context length. "It allocated" is not "it retrieves": gate each length with passkey/needle retrieval at the
real max_model_len, and benchmark perf at the real capacity (8K -> 128K capacity cost +10 % on GLM).

## Recipe
- Passkey/needle at several depths and lengths; test WITHOUT `ignore_eos` (a needle passed with `ignore_eos` while the text
  after the passphrase was junk).
- Size KV pools correct-by-construction per rank: DeepSeek DP scheduler gave each rank `num_blocks // dp_size` (8 blocks
  = 8192 tokens) and an 8192-token prompt needs 9 -> wedge that looked like a hang. Formula used:
  `dp_size * ceil((max_len+1)/1024) * max_seqs` blocks.
- Tile long attention windows for 16 MiB VMEM: 4D array with a leading block axis, block multiple of 128, lane-broadcast
  pad mask (removed `Used 18.62M of 16.00M` at 16,640 tokens).
- Chunked prefill must read cross-chunk history (DeepSeek bug: MMLU 60 -> 95 at n=20 after the fix).
- On TPU OOM at long context, read "largest contiguous region": fragmentation, not capacity, was the 128K wall at dcp=1
  on GLM; fix by shrinking buffers (fp8 KV, DCP, block size), not by aliasing
  ([dead end](../dead-ends/aliasing-donation-to-fix-fragmentation.md)).
- Context parallelism for decode (DCP) needs DCP-aware block tables (GLM bug: block size multiplied by the DCP factor twice).

## Numbers
| model / setup | result | label | date | evidence |
|---|---|---|---|---|
| GLM-5.2 dense 128K passkey (DCP) | 77/77 = 100 % (Wilson LB ~95.3 %), run_id 124 | reported | 2026-07-10 | [private notes: glm-5.x] |
| GLM-5.2 sparse DSA 128K | 77/77 zero misses (runs 293-314) | reported | 2026-07-25 | [private notes: glm-5.x] |
| GLM-5.2 256K | smoke 4/4, dcp=8 works | reported | 2026-07-26 | [private notes: glm-5.x] |
| DeepSeek-V4 32K | 100 % passkey at 8K/12K/16K/32K (54/54 + 36/36); max_len 33024, `DSV4_DECODE_COMP_BLOCK=512` | reported | 2026-06/07 | [private notes: deepseek-v4-port] LATEST-9/10 |
| DeepSeek-V4.1 128K | fits (7.86 x 128K KV/chip at gmu 0.85); needle 12/12 to 126K; L4k 16/16, L16k 15/16 vs official | reported | 2026-10-26 | [private notes: deepseek-v4-port] |
| DeepSeek-V4.1 long prefill | ~250 tok/s at 128K (3.7 s per 1024-token chunk); 126K prompt TTFT ~8 min | reported | same | same |
| Qwen3.8-27B 262K on 4 v4 chips | passkey 15/15 at 32k/128k/250k (250k prefill ~72 s); 946k KV tokens; ~28.3 of 30.75 GiB used | reported | 2026-10-03 | [private notes: Qwen3.8-27B] |
| Qwen chunk-size invariance | 512/2048/8192: top-1 identical, spread <= 5e-4; 8k chunks no faster than 2048 | reported | same | same |

## Pitfalls
- Sparse prefill chunk 2048 hit a compile-time HBM OOM at >= 64K (GLM incident 14); `lax.cond` reserves arena memory for
  both branches (fork incident D4).
- Bit-hash invariance of cache rows across chunk sizes fails by design in bf16 (Qwen A15): gate on tokens/logprobs.
- A 131,072-token "capacity check" never completed at ~14 tok/s: run capacity checks separately from quality checks.

## Evidence
- `ergo-private/notes/playbook-src/glm.md` "Proven paths"; incidents 4, 12, 14
- `ergo-private/notes/playbook-src/deepseek.md` incidents 16-18; `ergo-private/notes/k3-deepseek.md` §2, §3 items 8, 15
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 8
