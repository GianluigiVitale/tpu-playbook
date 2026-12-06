---
id: INC-load-2026-07-18-load-integrity-guards-misfired
title: Weight-integrity guards misfired: an e8m0 NaN scan raised instead of counting, a manifest cache key was flaky, a repair guard crashed only on metal
date: 2026-07-18 / 2026-07-24
project: glm-5.x
tags: [symptom:crash, symptom:silent-failure, layer:loader, layer:evaluation, hw:v4-64, hw:cpu, stack:tpu-inference, stack:vllm]
status: fixed
---

# Weight-integrity guards misfired

## Context
Guards added to the GLM-5.2 load path during the engine-lottery hunt
([001](001-fused-fp8-indexer-weight-zeroed-at-load.md)): CPU-side non-finite scan before t2j, post-load scan, golden
manifest byte-sums with repair from a gcsfuse mirror. vLLM + tpu-inference fork with torchax, v4-64, 2026-07-18..24.
Three separate defects in the guards themselves.

## Symptom
1. `GLM_CPU_LOAD_NAN_CHECK`: a planted NaN in an `float8_e8m0fnu` scale tensor (the 0xFF code) was reported as a
   "scan self-check failure", not as a NaN.
2. The golden-manifest parse cache keyed by `(mtime, size)` was flaky within one kernel tick [reported].
3. The wk repair guard passed 12/12 CPU tests but crashed on metal twice (one wasted engine draw each):
```
could not determine the shape of ... UntypedStorage      # inside safetensors get_tensor
```

## Root cause
1. `torch.isinf` raises `NotImplementedError` for `float8_e8m0fnu`; the scan's `except` turned that into a self-check
   failure. (The Ergo dossier phrases it as "a self-comparison `x != x` on e8m0fnu did not work"; the commit message
   below is the primary record.) e8m0 has no Inf encoding; 0xFF is its only NaN.
2. `(mtime, size)` does not change for two writes within one timestamp tick.
3. torchax intercepts with two modes, `XLAFunctionMode` and `XLADispatchMode`; `DisableTorchFunction` (and before it
   `DisableTorchFunctionSubclass`) disables only function modes, so aten calls were still intercepted on metal. The CPU
   tests never ran under torchax's modes.

## How it was attacked
- What worked: planted-fault tests (a NaN at 0xFF); a CPU test running the repair inside `torchax.default_env()`, which
  reproduced the exact metal error (mutation-verified).
- Dead ends: two escape idioms that each failed on metal (`DisableTorchFunctionSubclass()`, then `DisableTorchFunction()`).

## Fix
1. Add e8m0fnu to the no-Inf dtypes, count NaN via `torch.isnan` / byte value (fork commit, 2026-07-18).
2. Key the manifest parse cache by content CRC (fork commit, 2026-07-24, with 12 other review findings).
3. Escape with torchax's own pair `mode_utils.no_dispatch(), torch._C.DisableTorchFunction()` (fork commit,
   2026-07-23; glm-tpu `c438f1c0`, pinned in `cb525a2d`).

## Cost
Two wasted metal draws for (3) [reported]; (1) and (2) unknown.

## Generalizable rule
Test every guard with a planted fault of each exotic dtype (e8m0, e4m3, packed U8) and count NaN by byte value where
the dtype has no arithmetic support. Key caches by content, not mtime. Unit-test code that runs under interception
(torchax function and dispatch modes, import hooks) inside that same regime: passing on bare CPU is not passing.

## Evidence
- [private notes: tpu-inference fork]
- `glm-tpu @ c438f1c0, cb525a2d`; `glm-tpu/docs/17-engine-lottery-postmortem.md @ 05981732^` §3 Phase J
- `ergo-private/notes/k4-qwen.md` §3 item 5; `ergo-private/notes/playbook-src/glm.md` §21; `ergo-private/notes/LESSONS.md` §4 item 1, §8 item 31
- Related: [001](001-fused-fp8-indexer-weight-zeroed-at-load.md), [007](007-partial-or-stale-weight-cache-served-silently.md),
  `proven-paths/fail-closed-load-integrity.md`
