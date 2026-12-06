---
id: PP-anchored-overlay-on-stock-vllm-tpu
title: Stock vllm-tpu plus a small, idempotent, anchored patch overlay (no fork)
projects: [qwen3.8-27b]
tags: [layer:serving, layer:kernel, hw:v4-64, hw:v4-8, stack:vllm, stack:tpu-inference]
last-verified: 2026-10-04 on v4-8 hosts of YOUR_TPU_NAME, vllm-tpu 0.30.0
---

# Stock vllm-tpu plus a small, idempotent, anchored patch overlay

## When to use
A model that is "almost supported" by stock vllm-tpu / tpu-inference but fails on your hardware (v4 tiles, missing
hooks, a bug). You want to stay on a pinned release and carry 10-20 surgical edits rather than maintain a fork.
Not for a model whose architecture needs a new engine.

## Recipe
- Overlay = list of `(file, anchor, replacement)` edits applied by a script, each tagged with a marker comment
  (`# [q38]`). Idempotent: re-running is a no-op. A missing anchor is a hard error (the upstream file changed).
- New modules are copied in, not patched.
- The hash of the patch set keys the compile cache (compute it WITHOUT importing the package: log lines once leaked
  into the key and the cache never hit, see [compile cache](persistent-compile-cache-all-hosts.md)).
- Write patched files atomically and set `UV_LINK_MODE=copy`: in-place patches poisoned the uv cache through hardlinks.
- Code: the project's overlay script (private; [private notes: Qwen3.8-27B]).

## Numbers
| metric | value | label | hardware / versions / date | evidence |
|---|---|---|---|---|
| Patches needed from "unsupported on v4" to production | 22 patches over 16 tpu-inference files + 1 vLLM patch + 1 module (the source rounds this to "16 patches + 1 module") | reported | v4-8, vllm-tpu 0.30.0, 2026-10-03/04 | [private notes: Qwen3.8-27B] (header, line 6) |
| Time to validated server | ~2 days to the 7-replica fleet | reported | same | [private notes: Qwen3.8-27B] |
| v4 RPA v3 tiles added by overlay | decode (1,1024,1,1024) ~493 GB/s at 16k; mixed (256,1024,128,512) 345 us vs (64,512,32,256) 448 us (prefill_2048) | reported | same | [private notes: Qwen3.8-27B] §1.2 T4 and table at line ~551; [private notes: Qwen3.8-27B] |

## Pitfalls
- Upstream drift: pin vllm-tpu and tpu-inference exactly; re-run the overlay's anchor check on every bump.
- Overlay does not fix stock features that are broken for your model (stock MTP and prefix caching on GDN hybrids,
  [dead end](../dead-ends/stock-vllm-tpu-030-mtp-and-prefix-cache-on-hybrid.md)); those needed their own patches.
- Upstreaming the same fixes stalled ([dead end](../dead-ends/upstream-pr-as-delivery-path.md)).

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 1; incidents B2, B11, B12
- `ergo-private/notes/k4-qwen.md` §1d item 5
