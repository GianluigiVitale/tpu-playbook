---
id: PP-instance-replicate-gate
title: Make TPU instances interchangeable with a bitwise regression battery run first on every new VM, plus an identity log
projects: [mxu-numerics, study-a]
tags: [layer:evaluation, layer:infra, hw:v4, hw:v5e, hw:v6e, stack:jax, stack:vllm]
last-verified: 2026-10-12 on v4, v5e, v6e spot and on-demand instances
---

# Replicate gate: instances are interchangeable only after a battery

## When to use
Pooling results from several VMs (spot instances that come and go, several hosts of a pod run as single hosts, a stack
upgrade). Without it, a silent difference (libtpu version, megacore setting, wrong device kind) pollutes pooled data.

## Recipe
- On each new instance, before any experiment: run a bitwise battery (K <= 256 ground truth, a block map, boundary pairs,
  batch order) and compare to the reference instance ([private notes: mxu-numerics], `scripts/vm_bringup.sh battery`
  in a study worktree). Pool only if it passes.
- Identity log per instance (hostname, device kind, versions, megacore, commit + dirty); every result JSON carries the
  device_kind/config and the scorer asserts it (a v5e run was once scored against the v6e model).
- Re-measure every "floor" on the pinned stack: a v5e "BF16 greedy 10.9 % run-to-run" floor on the June stack became 0/2257
  on the October stack.

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Same-input replay across instances (B3) | 0 of 14,942,208 outputs differ | reported | 2026-10 | `ergo-private/notes/playbook-src/mxu.md` P3 |
| SERV-01 anchor across v6e-4 EU and v6e-8 US | 0/2257 token differences (3 anchors) | reported | 2026-10 | same |
| Stack lock libtpu 0.0.44 vs old pin 0.0.39 | bitwise equal to the June archive | reported | 2026-10-08 | same; [private notes: mxu-numerics] |

## Pitfalls
- A recorded FAIL gate once counted as a pass in a resume script (found by adversarial review, [private notes: mxu-numerics]).
- Windows `core.autocrlf=true` breaks every source-sha check; hash from `git archive <sha>` or an LF clone.

## Evidence
- `ergo-private/notes/playbook-src/mxu.md` P3, P13; incidents 17, 33
- `ergo-private/notes/k5-mxu.md` §1.4, §3 items 7, 12, 15
