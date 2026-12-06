---
id: INC-proc-2026-10-09-test-order-dependence
title: Test results depended on suite order and parallelism
date: 2026-10-09 / 2026-10-09 (mxu-numerics); open for tpu-inference CPU suite
project: mxu-numerics, glm-5.x
tags: [symptom:wrong-output, symptom:oom-host, layer:evaluation, hw:cpu, stack:jax, stack:tpu-inference]
status: mitigated
---

# Test results depended on suite order and parallelism

## Context
CPU test suites run by agents as gates: mxu-numerics's own suite and the upstream tpu-inference CPU suite run in the GLM
harness study.

## Symptom
- mxu-numerics, 2026-10-09: `tests/test_within_pass_ceiling::test_no_jax_imported` passed alone and failed in the full suite,
  because another test had already imported jax.
- mxu-numerics: a 28-process sharded pytest exhausted host memory.
- GLM harness study: the tpu-inference CPU suite is mostly red on CPU (1,734 of 5,092 pass on the pods); a local WSL
  rerun crashed at 26 to 28 % three times; 20 tests were flaky across identical parent runs (log entries).
- Ergo, 2026-12-04: once the suite ran on the pod hosts, a launcher test that lists tmux sessions behaved differently
  on a host with a live `ergo-*` job session; and concurrent `-n 48` runs on one host lost xdist workers to the OOM
  killer (`node down: Not properly terminated`) ([ops-030](../ops-pod-infra/030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md)).

## Root cause
Tests shared interpreter state, host memory or host-global state (tmux server, OOM counters), so the result depended
on what else ran. Confirmed by running the test
alone vs in the suite.

## How it was attacked
- What worked: running "does not import X" checks in a fresh subprocess; rerunning failures serially before trusting
  them.
- Dead ends: the WSL rerun of the tpu-inference suite (not used).

## Fix
Subprocess isolation for import checks; serial rerun of failures; parallelism capped by memory. Ergo: host-state
tests made hermetic (`TMUX_TMPDIR=tempfile.mkdtemp()`, `ergo-private` (private history ca55afc)); one run per host in a
memory-capped scope, `node down` > 0 = invalid run (ops-030).

## Cost
Unknown.

## Generalizable rule
"Does not import X" checks run in a fresh interpreter, failures are rerun serially before they count, and a flaky or
mostly-red upstream suite is a baseline to diff against, not a gate.

## Evidence
- [private notes: mxu-numerics] 2026-10-09; `RESEARCH_LOG` L83-84, L946 (as cited in `ergo-private/notes/k5-mxu.md` §3 item 19)
- [private notes: glm-5.x decision log]
- `ergo-private/notes/playbook-src/mxu.md` §36; `ergo-private/notes/k2-glm-research.md` §3
- `ergo-tpu-v4-64/tests/launcher/test_launch_cc0.py` L103-104 (private history ca55afc)
- Related: [007](007-tests-that-cannot-fail.md), [006](006-fail-open-gates.md),
  [ops-030](../ops-pod-infra/030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md)
