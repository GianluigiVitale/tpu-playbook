---
id: INC-proc-2026-10-26-pkill-f-killed-agent-shell
title: An agent's `pkill -f` matched its own ssh shell; an unexplained loss of every lane process on the host may be that
date: 2026-10-26 / 2026-10-26 (rule adopted)
project: deepseek-v4.1 (related: mxu-numerics, qwen3.8-27b)
tags: [symptom:crash, symptom:data-loss, layer:agent-workflow, hw:v4-64, stack:vllm, stack:tpu-inference]
status: mitigated
---

# An agent's `pkill -f` matched its own ssh shell; an unexplained loss of every lane process on the host may be that

## Context
DSV4.1 P4 perf lane on worker w0 of the v4-64 pod, 2026-10-26. The agent cleaned up its own loops between runs with
`pkill -f` / `pgrep -f` patterns.

## Symptom
At 16:18Z all lane processes on w0 vanished (s4 w0 log "EXIT missing"); w1-w5 exited 0, not OOM (MemAvailable 268 GB).
The lane report records the cause as unknown [E] and, separately, a self-reported rule slip: "twice I used pkill/pgrep -f
on my own q6/chain loops; the pattern also matched my ssh shell (only my processes died; no foreign or TPU process
touched)".

## Root cause
Not established. The `-f` pattern matched the full command line of the agent's own ssh shell (which contained the
pattern text); the lane review says the 16:18Z loss "is unexplained and may be that". Treat the link as unverified.

## How it was attacked
- What worked: the lane review listed it as a self-reported rule slip and replaced pattern kills with pid files.
- Related occurrences of the same class: an unscoped process reaper in a CPU test suite killed a live vLLM EngineCore
  (mxu-numerics, fixed by reaping only ppid-1 orphans, `2ed7ab4`); vLLM renames processes to `VLLM::EngineCore`, so
  blanket `pkill` misses or mis-hits them (Qwen 27B `fleet.sh`).
- Dead ends: none recorded.

## Fix
Use pid files with ownership checks (cmdline or start time); never `pkill -f`. PID-file group kills also risk hitting a
foreign group after a pid wraps (AUDIT item 23), so verify before killing.

## Cost
All perf-lane processes on w0 at that moment [reported] (cause unverified); no foreign or TPU process was hit [reported]; time lost unknown.

## Generalizable rule
On shared hosts, kill only pids you recorded, after checking ownership (cmdline and start time); never use
`pkill -f` or pattern-based reapers.

## Evidence
- [private notes: deepseek-v4-port] open problem 5; [private notes: deepseek-v4-port] Rules; [private notes: deepseek-v4-port] item 23
- [private notes: mxu-numerics]; [private notes: Qwen3.8-27B]
- `ergo-private/notes/playbook-src/deepseek.md` §44; `ergo-private/notes/h2-moe-qwen.md` §1.9; `ergo-private/notes/k3-deepseek.md` §3 item 17; `playbook-src/mxu.md` §2; `playbook-src/qwen.md` B16
- Related: [ops-024](../ops-pod-infra/024-pkill-pattern-kills-own-shell.md) (same event, ops view), [021](021-parallel-agents-contended-shared-hosts.md), [../../ops/shared-pod.md](../../ops/shared-pod.md), [../multihost-launch-runtime/](../multihost-launch-runtime/)
