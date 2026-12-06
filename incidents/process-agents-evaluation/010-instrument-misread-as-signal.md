---
id: INC-proc-2026-06-18-instrument-misread-as-signal
title: Profiler names, host-synced timers, waiting time and log totals were read as the quantity being measured
date: 2026-06-18 (first seen, DSV4) / open as a class
project: glm-5.x, deepseek-v4, mxu-numerics, qwen3.8-27b
tags: [symptom:slow, symptom:wrong-output, layer:evaluation, layer:collectives, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:xla, stack:pallas]
status: mitigated
---

# Profiler names, host-synced timers, waiting time and log totals were read as the quantity being measured

## Context
Performance and compile-behaviour analysis on v4-64 (GLM, DSV4, Qwen 27B) and v4/v5e/v6e (mxu-numerics). The decision each
time depended on a number taken from an instrument whose meaning was not checked. This entry is the process lesson;
the technical details live in the perf and compiler categories.

## Symptom
| Where, when | Reading | What was really there |
|---|---|---|
| GLM live-row psum candidate, 2026-08-03 | Named `all-reduce` events fell 232 to 157, latency improved 4.65 % | Physical HLO reductions regressed 391 to 466; 231 reductions were reported as `psum` events instead. |
| GLM PP8 plan, 2026-08 | 206.4 ms of a 245.6 ms step in 17 collective-permutes, read as wire time | Each permute is about 0.3 to 0.4 ms of wire; the rest is waiting on the other 7 stages. |
| mxu-numerics pin cost, 2026-10-11/12 | Host timing: 1.11x (v6e median; 1.68x at compute-bound shapes), 1.10x (v4) | Profiler device time: 2.30x at compute-bound shapes and 5.7x at M <= 64 (v6e), 2.83x (v4); about 138 us of fixed host sync per call hid it. |
| DSV4 compile counts, 2026-06-18/19 | Whole-log compile histogram | Init compiles (`jit__allocate` 343x) mixed with serving compiles; "zero recompiles" under ForbidCompile while backend compiles still happened. |
| GLM guard, 2026-07-19 | A 2.7x slowdown read as a signal of the bug | The guard's own per-step snapshots caused it. |
| GLM harness study, Oct 2026 | Step-time differences | Host load 24 to 263 from other sessions; a pristine run under load 352 was 5.4x slower; pristine drift +4 % within 29 minutes on an idle host. |
| Qwen 27B v4 | Inter-step gap under the profiler | The profiler inflated the gap 0.73 to 4.24 ms. |

## Root cause
A proxy was measured instead of the quantity: display names instead of HLO ops, wall clock including host sync instead
of device time, one aggregate log instead of per-phase counts, and timings on hosts loaded by other jobs. Confirmed
each time by a second instrument (HLO count, xprof device time, per-step compile observer, host load log).

## How it was attacked
- What worked: a hardened parser that classifies collectives by HLO, not profiler names; profiler device time next to
  host and pipelined numbers; compile counts per serving step only; per-layer bounds used to reject PP16 without
  building it; `nice -10` and logged load averages for A/B.
- Dead ends: none beyond the readings above.

## Fix
Rejected the psum candidate as a standalone change; promoted WS32_2D (130.4 ms) over PP8; report device time; count
compiles per serving step; A/B rule max(5 %, 2x pristine spread) plus recurrence (`LESSONS.md` §8 #45).

## Cost
Unknown per item. The PP8 plan was built and measured before rejection [reported].

## Generalizable rule
Before reading a delta, check the instrument with an A-vs-A run and a second instrument. Count collectives from
optimized HLO or XPlane ops, time kernels with profiler device time, separate init from serving, and log host load next
to every timing.

## Evidence
- `glm-tpu` RESEARCH_LOG 2026-08-03 16:02 and 2026-08-06 09:36 (`git -C glm-tpu show a7293fd9^:docs/RESEARCH_LOG.md`); `glm-tpu` @ `8a0d6f76`, `75acdc05`
- [private notes: mxu-numerics] 2026-10-12 round-3 results; [private notes: mxu-numerics]
- [private notes: deepseek-v4-port] LATEST-5/6; [private notes: deepseek-v4-port]
- [private notes: glm-5.x decision log]
- `ergo-private/notes/playbook-src/glm.md` §11, §25, §26; `playbook-src/mxu.md` §29; `playbook-src/deepseek.md` §15; `ergo-private/notes/k2-glm-research.md` §3; `ergo-private/notes/LESSONS.md` §8 #44, #45
- Related: [009](009-root-cause-declared-from-one-clean-run.md), [017](017-infra-failures-scored-as-outcomes.md), [../collectives-sharding-perf/](../collectives-sharding-perf/), [../../checklists/perf-ladder.md](../../checklists/perf-ladder.md)
