---
id: INC-mh-2026-10-08-unscoped-kill-hit-wrong-process
title: Pattern-based kills (pkill -f, pgrep reaper, setsid $!) killed a live engine or the agent's own shell
date: 2026-10-08 (first dated; study-a saw it earlier, 2026-05/06, exact day unknown) / fixed per project; last seen 2026-10-26
project: mxu-numerics, deepseek-v4.1, qwen3.8-27b, other (study-a)
tags: [symptom:crash, symptom:data-loss, layer:launcher, layer:agent-workflow, hw:v4-64, hw:v6e, hw:v5e, stack:vllm, stack:tmux]
status: fixed
---

# Pattern-based kills killed a live engine or the agent's own shell

## Context
Cleanup and reaper steps in launch wrappers on shared TPU hosts.
- study-a (v5e/v6e, vllm-tpu 0.20.0), 2026-05/06: `pkill -f "vllm serve"`.
- mxu-numerics SERV-01 on v6e, 2026-10-08: EngineCore reaper in `scripts/run_serv01.sh`.
- Qwen3.8-27B fleet on v4-64, 2026-10-04: `fleet.sh` router stop.
- deepseek-v4-port V4.1 perf lane on w0, 2026-10-26.

## Symptom
- study-a: `pkill -f "vllm serve"` matched its own command line (2 failures); a wrapper that re-execs double-spawned
  two controllers that deadlocked.
- mxu-numerics: SERV-01 qwen-R1 FAILED at 22:13:59Z; the reaper `pgrep -f '^VLLM::EngineCore'`, run by the CPU test
  suite, killed the live engine of another process. R3/R4 arms (464 and 196 `abort` finish reasons) probably died the
  same way.
- Qwen: `fleet.sh` could not stop or find the router; `setsid ... &; $!` is not the router's PID, and the router held
  the caller's stdout.
- V4.1: at 16:18Z all lane processes on w0 vanished; likely `pkill/pgrep -f` matched the agent's own ssh shell (not
  confirmed).

## Root cause
Processes were selected by command-line pattern or by `$!` of a wrapper, not by an identity the job recorded itself.
vLLM renames processes to `VLLM::EngineCore`, which makes patterns match engines that are not yours.

## How it was attacked
- What worked: reading which process each pattern matched; scoping the match.
- Dead ends: PID-file group kills without an ownership check still risk a foreign group after a pid wrap
  (AUDIT item 23, p about 1e-5).

## Fix
- Reap only orphans: `pgrep -P 1 -f '^VLLM::EngineCore'` (mxu-numerics 2ed7ab4).
- Bracket-safe patterns (`pgrep -f '[v]llm serve'`), launch the controller module directly, `setsid`/`killpg`.
- Find the router by command line or a pidfile written by the process itself, confirm by port, detach stdio
  (Qwen [private commit]).
- Kill only recorded PIDs/PGIDs after checking cmdline or start time (pidfd where possible); never `pkill -f`.
- Tests must never run job wrappers on a host with a live TPU job.

## Cost
mxu-numerics: qwen-R1 lost, R3/R4 invalid and rerun on another instance, about 3-4 TPU-h [reported]. Others unknown.

## Generalizable rule
On shared hosts kill only processes you can prove are yours (recorded PID/PGID plus start time or cmdline check, or
ppid=1 orphans of your own job tag). Never `pkill -f`.

## Evidence
- [private notes: mxu-numerics] 2026-10-09
- [private notes: study-a] §8
- [private notes: Qwen3.8-27B] items 9-10
- [private notes: deepseek-v4-port] open problem 5, [private notes: deepseek-v4-port] Rules, [private notes: deepseek-v4-port] item 23
- `ergo-private/notes/playbook-src/mxu.md` #2; `playbook-src/ops-infra.md` #23; `playbook-src/deepseek.md` #44; `playbook-src/qwen.md` B16
- Related: [010](010-engine-teardown-hang-holds-tpu.md), [011](011-orphaned-process-holds-chip-after-stop.md)
