---
id: INC-load-2026-10-26-partial-or-stale-weight-cache-served-silently
title: A partial or stale per-host weight cache would serve garbage tokens with no error (uninitialized torch.empty params, stale tile layout)
date: 2026-10-26 (found by audit at [fork commit]) / 2026-10-26 (fork commit)
project: deepseek-v4.1
tags: [symptom:wrong-output, symptom:nan, symptom:silent-failure, layer:loader, layer:storage, hw:v4-64, hw:cpu, stack:tpu-inference, stack:vllm]
status: fixed
---

# A partial or stale per-host weight cache would serve garbage tokens with no error

## Context
DeepSeek-V4.1-Flash on v4 (w0-w5, 24 chips as 6 one-host slices over DCN), tpu-inference v0.32.0, jax 0.11.2 /
libtpu 0.0.48. Weights were pre-packed into a per-host cache in `/dev/shm` (MXFP4 experts repacked for `gmm_fp4`,
201 files per host, manifest with sha256) and materialized at serve time. Found by the post-P4 audit (9 unit lanes +
6 gap lanes, two independent verifiers, CPU-only repros), not by a production failure: the caches in use were complete.

## Symptom
Latent, reproduced on CPU [V in the audit]:
- Item 3: after a partial build (killed in the last layer's write/manifest window, or `build chips` run alone) the
  serve load leaves params as `torch.empty`; `wq_a` was left NaN with no error.
- Item 15: a cache built with a different tile size (`tk/tn`) decodes silently wrong.

## Root cause
- Item 3: `exp/dsv41_serve.py:211` skipped `shared/L*` files not listed in the manifest while chip files were opened by
  path; `build_model` dropped the loaded set (:285), so vLLM's own completeness check was bypassed.
- Item 15: `exp/dsv41_loader.py:668`: `check_sha` off, `src_rev` and pack parameters never compared, one global packed
  meta for all layers, and builds were merged.

## How it was attacked
- What worked: adversarial audit with CPU repros (`loader/r1.py`, `loader-verify/r2.py`, `loader2/stale.py`), each
  finding checked by two verifiers.
- Dead ends: none.

## Fix
Fork commit (2026-10-26, "refuse incomplete or mixed caches and DSV41_MTP=1"): raise if `named_parameters` minus
loaded (excluding routed experts) is non-empty; require every `shared/L*` in the manifest; assert pack / meta / src_rev
at load; per-file integrity. Cross-host manifest comparison is opt-in (`DSV41_CACHE_XHOST_CHECK=1`, off by default);
the w1-w5 caches were not re-checked at fix time [reported, FIX_REVIEW].

## Cost
None in production (caught before harm). Audit cost unknown.

## Generalizable rule
A custom loader must assert completeness (params minus loaded = empty) and integrity (source revision, pack layout,
per-file hash) at load. Uninitialized weights do not crash; they produce garbage.

## Evidence
- [private notes: deepseek-v4-port] items 3, 15; [private notes: deepseek-v4-port], `FIX_REVIEW.md`
- [private notes: tpu-inference fork]
- `ergo-private/notes/playbook-src/deepseek.md` §41; `ergo-private/notes/h2-moe-qwen.md` §1.8; `ergo-private/notes/LESSONS.md` §4 items 2, 12
- Related: [006](006-load-integrity-guards-misfired.md), `proven-paths/per-host-packed-weight-cache.md`,
  `proven-paths/fail-closed-load-integrity.md`, `case-studies/deepseek-v4.1.md`
