---
id: INC-xla-2026-11-13-torch-xla-program-reuse-wrong-wiring
title: torch_xla silently reused a compiled program for a differently wired graph (wrong branch on some rows)
date: 2026-11-13 / 2026-11-13 (worked around)
project: other
tags: [symptom:wrong-output, symptom:silent-failure, layer:compiler, hw:v4, hw:cpu, stack:torch-xla, stack:xla]
status: mitigated
---

# torch_xla silently reused a compiled program for a differently wired graph (wrong branch on some rows)

## Context
A torch_xla job on a v4 chip, torch 2.8 / torch_xla 2.8.0.

## Symptom
Some outputs came from the wrong branch of the graph; an end-of-job known-answer check caught it. No error.

## Root cause
A Python-side choice between two same-shaped device tensors that are both in the program got the FIRST call's choice at
every later call: torch_xla produced an equal graph hash for two different IR texts and reused the compiled program.
Reproduced by a short script on torch_xla's CPU plugin (2 of 4 calls wrong; 0 of 4 with `XLA_COMPILATION_CACHE_SIZE=0`)
and on a TPU chip by known answer.

## How it was attacked
- What worked: an exact known-answer check at the end of the job; a minimal CPU repro; known-answer rows on chip.
- Dead ends: none recorded.

## Fix
Select the model on the host, check every row, verify in a fresh process, keep known-answer rows. A detector that diffs
the graphs in an `XLA_SAVE_TENSORS_FILE` dump was proposed; an upstream report to pytorch/xla was left open.

## Cost
Outputs rebuilt [reported].

## Generalizable rule
Under torch_xla, never branch between device tensors in Python inside a compiled step; keep a cheap exact known-answer
check at the end of every long job, run in a fresh process.

## Evidence
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- Related: [load 023](../loading-checkpoints-memory/023-torch-xla-bridge-retains-first-call-inputs.md), [004](004-cache-key-hashes-pallas-source-locations.md)
