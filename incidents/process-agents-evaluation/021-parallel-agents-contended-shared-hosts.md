---
id: INC-proc-2026-06-02-parallel-agents-contended
title: Parallel agents grabbed the TPU and raced each other on shared hosts, scripts and scratch space
date: 2026-06-02 (first seen, mxu-numerics) / open as a class (rules in place)
project: mxu-numerics, glm-5.x, qwen3.8-27b
tags: [symptom:chip-held, symptom:crash, symptom:wrong-output, layer:agent-workflow, hw:v4-64, hw:v5e, hw:v6e, hw:cpu, stack:jax, stack:vllm]
status: mitigated
---

# Parallel agents grabbed the TPU and raced each other on shared hosts, scripts and scratch space

## Context
Multi-agent workflows (idea debates, forensics, red-team waves, lane workers) running next to TPU jobs on the same
hosts, with shared checkouts and shared scratch directories.

## Symptom
| Where, when | What happened |
|---|---|
| mxu-numerics, 2026-06-02 | An idea-debate workflow of about 80 agents launched its own TPU experiments while the main loop needed the TPU; the hardened 26-bit accumulator re-run was blocked. Runs were damaged twice. |
| mxu-numerics (research-program) | TPU-using agent workflows launched concurrently with experiments grabbed the TPU and crashed the experiment subprocesses. |
| GLM, 2026-07-13 / 07-17 | Draw 3 tagged INFRA: a forensics agent did a `git` checkout on w2 during an engine init (the pin guard caught it). Two agents collided in the shared scratchpad tree (worktree isolation saved both). |
| GLM, 2026-07-22 | `fixval2` was launched while `fixval` draw 4 was mid-ladder; a Ray restart collided with it. |
| GLM harness study, 2026-10-15 | A second agent assigned the same item overwrote a live unit's script on a host (log entry). For some minutes the controller workstation refused new shells (`0xC0000142`) in three of six red-team sessions started together (log entry; the "8 concurrent sessions" figure in `k2-glm-research.md` §3 is unverified). |
| Qwen 27B v4 | A multi-agent workflow committed `.claude/worktrees/wf_*` into the repo as gitlinks. |
| Ergo, 2026-12-04 | Several agents each started a CPU test run on the same pod host: five concurrent `pytest -n 48` runs on w5 used 270 GB, the OOM killer took xdist workers and the pod launch preflight refused launches ([ops-030](../ops-pod-infra/030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md)). |

## Root cause
No single owner per TPU and per job: sub-agents were allowed to run TPU code, shared checkouts and scratch trees had no
isolation, and work items were not claimed atomically. Confirmed by the guards and logs that caught each collision.

## How it was attacked
- What worked: code-pin guards, worktree per agent, explicit CPU-only instructions to sub-agents, host locks.
- Dead ends: relying on agents to notice each other.

## Fix
- Workflow and sub-agents NEVER import jax or touch a TPU; they reason and do CPU work only. One owner per TPU, host
  lock (`flock`) for TPU jobs, serialized TPU workflows under leases.
- One writer per job; a worktree per agent; a code-pin guard.
- `.claude/` in `.gitignore` before running workflow agents in a repo (Qwen [private commit]).
- Cap concurrent agent sessions on the workstation (six started together already broke shell creation for minutes).

## Cost
mxu-numerics: two damaged runs [reported]. GLM: one draw voided as INFRA, one collided ladder [reported]. Others: unknown.

## Generalizable rule
Exactly one owner process per TPU and one writer per job: sub-agents get explicit CPU-only instructions, every agent
works in its own worktree outside tracked paths, and anything touching the pod is serialized behind a lock.

## Evidence
- [private notes: mxu-numerics] 2026-06-02 (PM-2) "Operational lesson"; [private notes: mxu-numerics] TPU rules
- [private notes: mxu-numerics] gotchas (as cited in `ergo-private/notes/k6-ops.md` §2(c))
- `glm-tpu` @ `0dc64484`; RESEARCH_LOG 2026-07-13 01:00, 2026-07-22 00:20
- [private notes: glm-5.x decision log]
- [private notes: Qwen3.8-27B] (added), [private commit] (removed)
- `ergo-private/notes/playbook-src/glm.md` §43; `playbook-src/mxu.md` §22; `playbook-src/qwen.md` B18; `ergo-private/notes/k5-mxu.md` §3 item 10; `ergo-private/notes/k2-glm-research.md` §3
- Related: [ops-030](../ops-pod-infra/030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md), [005](005-idle-agent-contexts-burned-usage-limit.md), [017](017-infra-failures-scored-as-outcomes.md), [../../ops/shared-pod.md](../../ops/shared-pod.md), [../../ops/long-jobs-with-agents.md](../../ops/long-jobs-with-agents.md)
