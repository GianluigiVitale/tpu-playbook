---
id: PP-persistent-compile-cache-all-hosts
title: Persistent XLA compile cache written on every host, keyed by a sha of versions + code + model args + compile env
projects: [amazon-ergo, deepseek-v4, deepseek-v4.1, qwen3.8-27b, mxu-numerics, study-a]
tags: [layer:compiler, layer:launcher, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:vllm]
last-verified: 2026-10-26 on 24 v4 chips (jax 0.11.2, libtpu 0.0.48); 2026-10-04 on v4-8 (vllm-tpu 0.30.0)
---

# Persistent compile cache on all hosts

## When to use
Any engine with minutes-long compiles that is relaunched often. Cold compiles of large models run 10-38 min.

## Recipe
- JAX writes the persistent cache only from process 0: patch `compiler._cache_write` so every host writes its own
  per-host cache (DeepSeek-V4.1 `dsv41_serve.py:591-648`, fork (private branch)).
- `min_compile_time_secs=0` so small programs are cached too.
- Key the cache directory by sha(versions, code/patch-set, model args, compile env). A wrong-profile cache silently cost
  12.3 quality points once. Compute the key without importing the package (log lines leaked into the key and the cache
  never hit, Qwen incident B12).
- Count real hits AND the compile time after a hit: a "hit" that recompiles is a miss.
- vLLM-TPU: `VLLM_XLA_CACHE_PATH=$HOME/.cache/vllm/xla_cache`.
- When capturing HLO dumps, turn the cache off (a cache hit produced a dump with no backbone, Qwen incident A7).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| DSV4 enforce_eager=False warm-up | cold 38 min -> warm 13 min | reported | v4-64, jax 0.10.1, 2026-06 | [private notes: deepseek-v4-port] lines ~129-141 (warm 772 s / 13 min vs cold 2267 s / 38 min) |
| V4.1 per-host cache | cold 1,615 s -> warm 25 s; TTFT 213 -> 30 s | reported | 24 v4 chips, 2026-10-26 | `ergo-private/notes/LESSONS.md` §3 item 13 |
| vLLM-TPU (Llama-8B class) | first compile ~10 min, warm ~90 s | reported | v5e/v6e, vllm-tpu 0.20.0, 2026-06..10 | [private notes: mxu-numerics] TPU rules (a study worktree) |
| ergo-tpu-v4-64 full 64-layer model (compile_startup) | cold 380 s -> warm 45.1 s | measured | v4-64, jax 0.11.2, libtpu 0.0.48.1, 2026-12-02/03 | `ergo-private/notes/r1-tpu-results.md` rows "L3 attempt 1", "L3 attempt 3" |
| Pinned-serving levels | 10-25 min cold, ~2 min warm | reported | v6e, 2026-10 | [private notes: mxu-numerics] §7-§8 |

## Pitfalls
- Copying rank 0's cache to followers gave 0 hits ([dead end](../dead-ends/compile-cache-shared-across-hosts.md)).
- torch_xla / libtpu 0.0.17: cache entries failed to deserialize, every hit recompiled.
- JAX 0.10.1's cache key hashes source locations inside Pallas kernel bodies: 9 of 41 harmless refactors changed the key.
- Do not share one GCS JAX cache across projects (mixes caches, defeats cold-cache HLO dumps).

## Evidence
- `ergo-private/notes/LESSONS.md` §3 item 13, §5a item 13
- `ergo-private/notes/playbook-src/deepseek.md` "Proven paths" (persistent XLA cache); incident 35
- `ergo-private/notes/playbook-src/glm.md` incident 38; `ergo-private/notes/k2-glm-research.md` §2 (log entry)
