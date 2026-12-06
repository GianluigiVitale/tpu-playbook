---
id: INC-proc-2026-12-04-chain-retry-on-any-failure
title: Pod chain scripts retried 20x on any launch failure and burned 40 attempts on a deterministic config error; a script header copied by line number broke after an edit shifted lines
date: 2026-12-04 / 2026-12-04
project: amazon-ergo
tags: [symptom:silent-failure, symptom:cost-spike, layer:agent-workflow, layer:launcher, hw:v4-64, stack:tmux]
status: fixed
---

# Chain scripts: retry on any failure, header copied by line number

## Context
Ergo pod runs are queued by local bash chain scripts (wait for the previous run, `ergo launch`, retry on failure,
next run). Each chain starts with a common header (lock dir, launch helper, wait helper). `ergo launch` validates a
`gate:ladder` gate JSON locally before staging (`ergo_tpu/cli.py`: `check_spec`, raised as `SystemExit("--gate-json:
...")`, e.g. `gate.requires names 'x', which is not a step`).

## Symptom
1. A launch retry loop relaunched up to 20 times on **any** failure. A gate JSON that named a step not in the run
   failed config validation on every attempt; the loop spent 40 attempts on it before anyone looked [reported]. Same
   pattern earlier the same day: 20 retries of a clean-tree guard refusal
   ([mh-021](../multihost-launch-runtime/021-collect-into-repo-dirtied-tree-blocked-launches.md), 09:56-10:16 UTC).
2. A new chain built its header by copying lines 1..N of an older chain script. An earlier edit had shifted those
   lines, so the copy cut a function in half: the chain died with helper functions undefined.

## Root cause
1. The retry loop did not distinguish transient failures (host busy, ssh hiccup) from deterministic ones (config
   validation, guard refusal): a deterministic error fails identically on every retry.
2. Line numbers are not an interface: any edit above the cut moves it.

## How it was attacked
- Worked: read the first failed attempt's launch log instead of the retry count; the validation prefix was there on
  attempt 1.

## Fix
- Fail fast: after a failed launch, grep the launch log for the config-validation prefix (`--gate-json:`) and for guard
  refusals (`working tree is dirty`, preflight refusals) and stop the chain on a match; retry only failures that can be
  transient, and cap retries low.
- Shared header: every chain `source`s one header file (lock, launch and wait helpers) instead of copying lines from
  another script.

## Cost
40 wasted launch attempts on the config error plus 20 on the dirty-tree refusal (~20 min pod idle for the latter, mh-021)
[reported].

## Generalizable rule
A launch retry loop must classify the failure first: config errors and guard refusals are deterministic, so stop and
report on the first one; retry only transient errors. Share script code by `source`-ing a common file, never by copying
a line range.

## Evidence
- [private notes: amazon-ergo] session log 2026-12-04 (local run-chain scripts, not committed): 20 retries per run, 40 attempts on the gate
  JSON config error, header copied by line number
- `ergo-tpu-v4-64/ergo_tpu/cli.py` L225-237 (`--gate-json:` validation prefix), `scripts/tpu/ladder.py` L60-72
  (`check_spec` messages)
- Related: [mh-021](../multihost-launch-runtime/021-collect-into-repo-dirtied-tree-blocked-launches.md),
  [proc-036](036-stopped-chain-child-kept-launching-collided-runs.md),
  [ops/long-jobs-with-agents.md](../../ops/long-jobs-with-agents.md)
