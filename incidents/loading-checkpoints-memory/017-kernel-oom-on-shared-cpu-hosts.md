---
id: INC-load-2026-10-15-kernel-oom-on-shared-cpu-hosts
title: Jobs on shared CPU/TPU hosts recorded as "host kills"; one test process grew to 1.33 TB and a host thrashed at load 2,000
date: 2026-10-15 / 2026-10-16 (guard + quarantine; per-process memory still uncapped beyond the cgroup)
project: glm-5.x
tags: [symptom:oom-host, symptom:slow, symptom:silent-failure, layer:infra, layer:evaluation, hw:cpu, hw:v6e, stack:jax]
status: mitigated
---

# Jobs on shared hosts recorded as "host kills"; one test process grew to 1.33 TB and a host thrashed

## Context
GLM harness-evaluation study (GLM paper repository history), October 2026: several agent sessions and runners shared
large CPU hosts (112-180 CPUs, 188-400 GB) and v6e hosts, running D-pytest suites of tpu-inference and a cost-measurement
harness. Two kernel-OOM problems on the same hosts, different mechanisms.

## Symptom
1. 2026-10-15: runner jobs were marked `infra_error` (`host_kill`) and re-queued although nothing had killed them; hostA's
   S1a root held 29 such rows (00:00-11:00Z) [reported].
2. 2026-10-16: memory-cgroup kills of single test processes on several hosts (hostA 26, hostB 14, hostE 21, hostF 78); one
   process on hostE reached 1.33 TB before its kill; hostF thrashed (78 OOM kills from 17:59Z, load up to 2,000 on
   112 CPUs, 15 GB free) and a parent run hit its 3,600 s limit [reported].

## Root cause
1. A deliberate OOM test (`test_user_scope_caps_and_reports_counters`) makes the kernel OOM-kill a process in its own
   1 GiB scope; the kernel OOM-kill counter is host-wide, and the runner read any rise during a job as a host kill
   (`cli.py` `_host_killed`). Other sessions ran that test beside a live runner.
2. Individual tpu-inference test processes with unbounded memory (an early-window test process peaks near 181 GB on its
   own, log entry); several concurrent suites per host. Exact allocating test unknown.

## How it was attacked
- What worked: correlating re-queued rows with the kernel log's OOM events and with other sessions' test runs;
  recording host state (load, free RAM) beside each record.
- Dead ends: none recorded.

## Fix
1. The OOM test skips while a runner CLI is live on the host (`_confirmatory_runner_live`, `test_oom_test_runner_guard`;
   private commit).
2. Records made during the thrash window were quarantined (kept, not used) and re-run on another host; hosts with 188 GB
   took only lighter pairs; at most two D-pytest runs per host.

## Cost
29 false host-kill rows re-queued; one pair's records re-made (19:40Z-20:36Z); hostF withdrawn [reported].

## Generalizable rule
Host-global counters (OOM kills, load average, lockfiles) are shared state on a shared host: attribute them per process
or serialize the tests that move them. Cap per-process memory (cgroup scope) for test suites, and record host load and
free RAM with every measurement so thrash windows can be quarantined.

## Evidence
- [private notes: glm-5.x] (HARNESS-8 OOM test skips beside a live runner), [private commit] (log entry verifier note)
- [private notes: glm-5.x decision log] (2026-10-15), log entry (2026-10-16)
- `ergo-private/notes/playbook-src/glm.md` §41; `ergo-private/notes/k2-glm-research.md` §(infra losses, kernel OOM thrash)
- Related: [ops-pod-infra/001](../ops-pod-infra/001-host-ram-runaway-freezes-worker.md) (TPU host RAM runaway and the
  host OOM-guard script: user.slice cap + earlyoom that prefers killing `python`)
