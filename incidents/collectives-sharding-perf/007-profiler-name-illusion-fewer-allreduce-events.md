---
id: INC-coll-2026-08-03-profiler-name-illusion-fewer-allreduce-events
title: A change cut profiler "all-reduce" events 232 -> 157 and looked faster, but physical reductions rose 391 -> 466
date: 2026-08-03 / 2026-08-03
project: glm-5.x
tags: [symptom:slow, layer:collectives, layer:evaluation, hw:v4-64, stack:xla, stack:tpu-inference]
status: fixed
---

# Profiler "all-reduce" count fell while physical reductions rose

## Context
GLM-5.2 vLLM/tpu-inference TP-32 decode on v4-64, 2026-08-03. Candidate change: a "live-row psum" in the DCP path.

## Symptom
Named `all-reduce` events per step fell from 232 to 157 and device latency improved 4.65 % [reported].

## Root cause
The gate-on run separately reported 231 `psum` events; counted from HLO, physical reductions REGRESSED from 391 to 466
[reported]. Profiler display names are not a stable classification of collective kind.

## How it was attacked
- What worked: classify collectives from optimized HLO / XPlane op kinds, not display names.
- Dead ends: accepting the profiler-name count as the metric.

## Fix
Rejected as a standalone change; a hardened parser now classifies by HLO (`scripts/analysis/parse_xplane.py`).

## Cost
unknown (one candidate evaluation).

## Generalizable rule
Count collectives from optimized HLO or XPlane ops by kind x axis x bytes, never from profiler display names. Pair any
"fewer collectives" claim with the HLO census.

## Evidence
- [private notes: glm-5.x] 2026-08-03 16:02
- `ergo-private/notes/playbook-src/glm.md` §25, dead-ends table ("Live-row psum as a standalone change")
- Related: [008](008-hundreds-of-tiny-same-axis-psums-per-token.md), [001](001-tp32-decode-bound-by-tiny-global-combines.md)
