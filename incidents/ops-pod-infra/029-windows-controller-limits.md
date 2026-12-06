---
id: INC-ops-2026-11-11-windows-controller-limits
title: The Windows controller PC silently drops pod work: tunnels die with the agent process, sockets and shells run out, commands get truncated
date: 2026-11-11 (tunnel loss; other items Aug-Oct 2026) / open (design around it)
project: other, glm-5.x
tags: [symptom:silent-failure, symptom:hang, layer:agent-workflow, layer:network, hw:cpu, stack:tmux, stack:gcloud]
status: mitigated
---

# The Windows controller PC silently drops pod work: tunnels die with the agent process, sockets and shells run out, commands get truncated

## Context
The TPU projects in this record were driven from a Windows PC (Git Bash / PowerShell, OpenSSH, gcloud) by agent sessions.

## Symptom
- 2026-11: all 12 SSH tunnel loops to the pod were gone after the agent process restarted.
- One SSH connection per request exhausted ~250 sockets per process.
- GLM harness study (Oct 2026): the workstation refused new shells (`0xC0000142`) for some minutes during red-team agent sessions
  (log entry; the "8 concurrent sessions" figure in `notes/k2-glm-research.md` is not in the source).
- spot-automation: an open `tail -f` handle on a log blocked the writer; detached watchers did not survive a Windows
  reboot; PowerShell re-split multi-line strings passed to native commands; GNU tar read `C:` in `-f C:\...` as a
  remote host; Git-MSYS `ssh.exe` truncates command lines near 8 KB.

## Root cause
PC-side processes are children of the agent/terminal session and die with it; Windows per-process socket and desktop
heap limits; Windows file locking; shell quoting differences between PowerShell, MSYS and Linux.

## How it was attacked
- What worked: moving long-lived loops onto the pod (tmux/nohup) or making them restartable from a file; batching
  requests over one connection.
- Dead ends: none recorded.

## Fix
- Anything long-lived runs on the pod, or is restartable from a state file; waiting is a one-shot background script
  that exits on a state change ([private notes: spot-automation]).
- Batch requests; cap parallel SSH lanes in an 8-host fan-out.
- Read logs with one-shot `tail -n`/`grep`, never `tail -f`; put multi-line context in a file; keep tar archive names
  relative.
- Ship helpers gzip+base64 inside the SSH command line (~5.7 KB) under the 8 KB limit, never via stdin; every remote
  call has a whole-call timeout and the local process tree is killed on timeout ([private notes: spot-automation]).

## Cost
Lost tunnels and stalled remote calls; blocked agent sessions (GLM study) [reported]; hours unknown.

## Generalizable rule
The controller PC is the least reliable part of the system: keep state and long-running loops on the pod or in files,
treat every PC-side process as disposable, and test command transport limits (length, quoting, sockets) once.

## Evidence
- [private notes: glm-5.x decision log] (0xC0000142 entry, cited as log entry in `notes/k2-glm-research.md`)
- [private notes: spot-automation] §15 "Transport", §16, "Current state - 2026-10-21" (`tail -f`)
- `ergo-private/notes/k6-ops.md` §1(d), §1(e); [private notes: shared-pod infra]
- Related: [019](019-proxy-mimics-credential-failure.md), [020](020-gcloud-ssh-plink-hangs-multihost.md),
  `ops/long-jobs-with-agents.md`
