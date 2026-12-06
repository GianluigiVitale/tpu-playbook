---
id: INC-ops-2026-12-04-cpu-test-suite-on-pod-hosts-oom
title: CPU test suites moved onto the pod hosts ran ~10x faster, but five concurrent -n 48 runs on one host took 270 GB, the OOM killer took xdist workers and the launch preflight refused pod launches
date: 2026-12-04 / 2026-12-04 (one run per host in a memory-capped scope)
project: amazon-ergo
tags: [symptom:oom-host, symptom:silent-failure, layer:evaluation, layer:infra, layer:launcher, hw:v4-64, hw:cpu, stack:jax, stack:tmux]
status: mitigated
---

# CPU test suite on the pod hosts: fast, until it starved the pod

## Context
Ergo port on the shared v4-64 (`YOUR_TPU_NAME`). The CPU test suite (JAX on CPU, 32 fake devices, Pallas interpret) was
run on a developer workstation: the full suite took > 90 min and local pytest temp filled 21 GB
(2026-12-04). The decision was to run tests on the TPU hosts' CPUs instead (240 cores, ~400 GB RAM each). Each pod host
is also a worker of the running pod: rank 0 (w0) gates launches on its load, w6 runs the sharded CPU oracle, and the
`ergo launch` preflight requires >= 120 GB MemAvailable on **every** host.

## Symptom
- Speed was as hoped: checkout shipped to a host's `/dev/shm`, pytest-xdist there: full suite 15-47 min vs > 90 min on
  the workstation [measured].
- Then, with several agents each starting their own run, five concurrent `-n 48` runs landed on one host (w5): 270 GB
  RSS [measured]. The kernel OOM killer took xdist workers:
  ```
  node down: Not properly terminated
  ```
  A run with a downed node is invalid (its tests were not run, or were rerun on a fresh worker under memory pressure),
  but pytest still prints a summary that looks like a result.
- The pod launch preflight saw MemAvailable < 120 GB on that host and refused launches.
- A first cap was not enough: a scope with `MemoryMax=80G` at `-n 32` still OOM-killed 15 workers [measured].
- Separate effect of the same move: a launcher test that lists tmux sessions behaved differently on a host where a live
  `ergo-*` session existed (cache-prepare prune is skipped by design beside a live job).

## Root cause
The hosts are not spare CPU boxes: test runs share host RAM with pod workers, the oracle and co-tenants, under one
`user.slice` cap that also counts tmpfs (the `/dev/shm` basetemp is charged to the same cgroup). Nothing serialized test
runs per host, and xdist memory grows with `-n` (each worker imports JAX and holds its own compiled programs). Host-state
dependence: the test read global tmux state, which a live job changes.

## How it was attacked
- Worked: count `node down` lines in every run log; watch MemAvailable on all 8 hosts during runs; lower `-n` until a
  capped run had zero downed nodes.
- Dead ends: `-n 48` with no cap (OOM, launches refused); `MemoryMax=80G` at `-n 32` (15 workers killed).

## Fix
Remote test runner rules (remote test runner, 2026-12-04):
- One run per host: `flock` on a lock file under `/dev/shm/ergo/test/`, held for the **whole** remote run (not just the
  copy step).
- Host list avoids rank 0 (launch gate) and the CPU-oracle host (w6): w7 / w4 / w5 / w3.
- Each run in `systemd-run --user --scope -p MemoryMax=<min(140G, MemAvailable-130G)> -p MemorySwapMax=0`, so a run
  OOMs inside its own scope and the host keeps >= 120 GB for the preflight; tmpfs basetemp counts against that cap.
- `-n <= 24`; `nice -n 19` and `taskset` to a CPU range.
- The runner reports the `node down` count; a result with node_down > 0 is invalid, never read.
- Venvs differ per host (torch present on w4/w5 only): a per-host add-on `PYTHONPATH` dir (test deps installed with
  `uv pip install --target`, the shared venv is never modified) with duplicates of packages the venv already has
  removed, so the add-on dir cannot shadow venv versions.
- Hermetic host-state tests: `test_launch_cc0` runs tmux with `TMUX_TMPDIR=tempfile.mkdtemp()` (isolated socket dir)
  (`ergo-private` (private history ca55afc)).

## Cost
Pod launches refused while the host was below the preflight floor; invalid test runs re-run [reported, duration not
recorded]. Workstation: 21 GB of disk filled by pytest temp before the move [measured].

## Generalizable rule
Running CPU suites on pod hosts is worth it (~10x), but treat each host as a pod worker first: one test run per host
(flock for the whole run), never on rank 0 or the oracle host, a `systemd-run --user --scope` memory cap that leaves the
launch preflight's floor free (tmpfs included), modest `-n`, and `node down` > 0 = invalid run. Tests that read host
state (tmux, OOM counters, lockfiles) must be hermetic, because a live job on the same host changes their behaviour.

## Evidence
- `ergo-tpu-v4-64/tests/launcher/test_launch_cc0.py` L103-104 (private history ca55afc) ("hermetic: no live ergo-* tmux sessions
  seen")
- [private notes: amazon-ergo] session log 2026-12-04 (workstation > 90 min; w5
  five runs 270 GB; 80G at -n 32 still OOM-killed workers; host list and cap formula); the runner was later committed to the private engine repo as a dev script (not in the public snapshot)
- `ergo-private/notes/u5-pod-inventory.md` (user.slice MemoryMax 387 GB incl. tmpfs)
- Related: [ops-025](025-shared-pod-co-tenants-hold-chips-and-ram.md), [ops-027](027-host-global-state-misattributed.md),
  [ops-001](001-host-ram-runaway-freezes-worker.md), [load-017](../loading-checkpoints-memory/017-kernel-oom-on-shared-cpu-hosts.md),
  [proc-034](../process-agents-evaluation/034-test-order-and-parallelism-dependence.md), [ops/shared-pod.md](../../ops/shared-pod.md)
