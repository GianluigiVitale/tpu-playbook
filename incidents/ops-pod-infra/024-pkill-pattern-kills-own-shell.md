---
id: INC-ops-2026-05-30-pkill-pattern-kills-own-shell
title: pkill -f / pattern reapers killed the agent's own shell or a live engine
date: 2026-05-30 / open (rule; recurs when broken)
project: deepseek-v4.1, glm-5.x, mxu-numerics, other
tags: [symptom:crash, symptom:silent-failure, layer:launcher, layer:agent-workflow, hw:v4-64, hw:v6e, stack:vllm, stack:tmux]
status: mitigated
---

# pkill -f / pattern reapers killed the agent's own shell or a live engine

## Context
Shared TPU hosts where agents run cleanup over SSH. Occurrences:
- study-a, 2026-05-30: `pkill -f "vllm serve"` self-matched its own command line (2 failures that session).
- glm-tpu (date unknown): `pkill -f` from a shell matched its own eval line (self-kill, exit 144).
- mxu-numerics, 2026-10-08: an unscoped EngineCore reaper in the serving wrapper killed a live engine when
  the CPU test suite ran the wrapper.
- deepseek-v4.1 perf lane, 2026-10-26 16:18Z: all lane processes on w0 vanished; `pkill/pgrep -f` had been used twice
  on the agent's own loops and the pattern also matched its ssh shell.

## Symptom
Processes (or the whole SSH session) disappear with no OOM and no error; DeepSeek: w1-w5 `EXIT 0`, w0 "EXIT missing",
MemAvailable 268 GB, no accel holder left.

## Root cause
`pkill -f`/`pgrep -f` match the full command line of every process of the user, including the shell or `bash -c`
string that contains the pattern; reapers keyed on a process name hit processes they did not start. DeepSeek case:
likely, not confirmed ("cause unknown" in the lane report; the review lists it as a self-reported rule violation).

## How it was attacked
- What worked: correlating the vanish time with the kill commands in the session log.
- Dead ends: suspecting OOM (ruled out by MemAvailable).

## Fix
- Kill only by recorded PID + start time (or own process group / `setsid` + `killpg`), after checking ownership
  (cmdline or start time); PID-file group kills can hit a foreign group after PID wrap (deepseek-v4-port audit item 23).
- If a pattern is unavoidable, make it self-exclusive: `pgrep -f '[v]llm serve'` (study-a).
- Reap only orphans you can prove are yours: EngineCore with ppid 1 ([private notes: mxu-numerics]).
- vLLM renames processes (`VLLM::EngineCore`), so name patterns are unreliable anyway ([private notes: Qwen3.8-27B]).
- To keep a sick process for forensics, `kill -STOP` instead of kill; SIGTERM does not stop libtpu workers.

## Cost
2 failed serves (study-a); a lost perf lane run (DeepSeek); a killed live engine (mxu-numerics) [reported].

## Generalizable rule
On shared hosts never use `pkill -f` or name-based reapers: record PIDs (with start time) of what you launch and kill
only those, verified, and never anything you did not start.

## Evidence
- [private notes: study-a] L161 ("Killing serves")
- `ergo-private/notes/h1-glm-family.md` item 21 (glm-tpu self-kill; source entry not re-located, UNVERIFIED)
- [private notes: mxu-numerics]
- [private notes: deepseek-v4-port] open problem 5, [private notes: deepseek-v4-port] L14, L65 (a private branch)
- `ergo-private/notes/LESSONS.md` §3 #11; `notes/playbook-src/deepseek.md` incident 44; `notes/playbook-src/qwen.md` B16
- Related: [025](025-shared-pod-co-tenants-hold-chips-and-ram.md); [proc-023](../process-agents-evaluation/023-pkill-f-killed-agent-shell.md) (same DSV4.1 event, agent-process view); chip-held cleanup belongs to `incidents/multihost-launch-runtime/`
