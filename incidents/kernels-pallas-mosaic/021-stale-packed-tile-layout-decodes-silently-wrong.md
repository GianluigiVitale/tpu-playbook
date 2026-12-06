---
id: INC-ker-2026-10-26-stale-packed-tile-layout
title: A packed expert-weight cache built with a different tile size (tk/tn) decoded silently wrong in the Pallas kernel
date: 2026-10-26 / 2026-10-26
project: deepseek-v4.1
tags: [symptom:wrong-output, symptom:silent-failure, layer:kernel, layer:loader, hw:v4, stack:pallas]
status: fixed
---

# Stale packed-tile layout decodes silently wrong

## Context
DeepSeek-V4.1 on 24 v4 chips. Routed experts are repacked at load time into a kernel-specific layout for `gmm_fp4`
(packing along K for up, along N for down, with packing tiles tk/tn >= 512) and cached on host (`/dev/shm/dsv41/cache`).
Found by the adversarial audit, 2026-10-26.

## Symptom
None at run time: a cache packed with a stale tk/tn loads and runs, and the kernel decodes wrong values [verified by the
audit's repro `loader2/stale.py`].

## Root cause
The packed layout depends on the kernel's tile sizes, but the loader did not enforce cache integrity: `check_sha` off,
`src_rev` and `pack` never compared, one global packed meta for all layers, and partial builds merged
(`exp/dsv41_loader.py:668`).

## How it was attacked
- What worked: an adversarial audit (item 15, "loader-2") with a repro that builds a cache with another tile size.
- Dead ends: none.

## Fix
Serve load refuses incomplete or mixed caches: assert pack/meta/src_rev at load, refuse partial builds over a different
layout, compare manifests across hosts ([fork commit], "audit 3, 15, 16").

## Cost
Unknown; caught before a known bad run.

## Generalizable rule
Any weight cache whose byte layout depends on kernel tile sizes must record the kernel's layout parameters and source
revision, and the loader must refuse a mismatch. Never let a kernel decode bytes whose layout it cannot verify.

## Evidence
- [private notes: deepseek-v4-port] item 15 (private commit)
- [private notes: tpu-inference fork]
- `ergo-private/notes/h2-moe-qwen.md` §1.8; `notes/LESSONS.md` §4 item 12
- Related: [proven path: per-host packed weight cache](../../proven-paths/per-host-packed-weight-cache.md),
  [proven path: fail-closed load integrity](../../proven-paths/fail-closed-load-integrity.md)
