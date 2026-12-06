---
id: INC-mh-2026-07-09-stale-code-or-env-on-some-hosts
title: Some hosts ran old code or a different env; fixes were "tested" on stale workers
date: 2026-07-09 / 2026-10-26 (guards in place; recurred 2026-07-17, 07-23, 10-26)
project: glm-5.x, deepseek-v4.1, other (co-tenant project)
tags: [symptom:wrong-output, symptom:silent-failure, layer:launcher, hw:v4-64, stack:vllm, stack:tpu-inference, stack:jax]
status: fixed
---

# Some hosts ran old code or a different env; fixes were "tested" on stale workers

## Context
Multi-host runs where each host has its own checkout or staged tree.
- glm-tpu, 2026-07-09: per-host `~/tpu-inference` checkouts on 8 hosts, vLLM + tpu-inference fork.
- glm-tpu, 2026-07-17: a log-forensics agent's `git` commands on w2 left a stale 0-byte `.git/index.lock` during an
  engine init.
- glm-tpu, 2026-07-23: a stale w6 (`index.lock` left by git).
- deepseek-v4-port V4.1, 2026-10-26: `ctl.sh ship` / `serve_gate.sh` over w0-w5 (`/dev/shm` trees).
- co-tenant project, 2026-11: hot code swap under running bash loops.

## Symptom
- glm 07-09: an fp8 build kept failing at `kv_utils.py:204` after the fix. Line 204 was now an iota; the fixed select
  had moved to line 234. Spotted from an MLIR `loc(...)` line-number mismatch.
- V4.1 (found by the 2026-10-26 audit with CPU repros, not observed in a run; past runs were consistent): a host with
  0/60 files gets stamped with the new rev (repro); a bare `serve_gate` run from HEAD would gate the stale `/dev/shm`
  tree `src/p4` ([fork commit]) and attribute it to HEAD defaults; a host with a different `TP_REDUCE` default silently
  diverges (CPU repro).
- co-tenant project: a running bash loop kept executing its old inode after `scp` over the file.

## Root cause
- glm: only worker 0 had the new commits; workers 1-7 were at [fork commit]. Also `git push -q` with no refspec did not
  update a fork branch, so the sync had nothing to pull. Confirmed by per-host `git rev-parse`.
- V4.1 (AUDIT items 4, 5, 13, 14, 21, 22): `ship` had no rc check and stamped `SHIPPED_REV` in a separate ssh; nothing compared
  the shipped tree with HEAD or across hosts; dirty count ignored untracked files that `ship` still sent;
  `${DSV41_ACT_QUANT:-all}` turned an explicit empty value into "all"; launchers overrode caller env and recorded the
  requested, not the effective, value.

## How it was attacked
- What worked: compare a code hash on every host before launch. glm's `GLM_EXPECT_CODE_HASH` guard refuses to start on
  drift; on 2026-07-17 the pin guard caught the w2 git race (draw tagged INFRA), and on 2026-07-23 it turned the w6
  recurrence into a 75 s refusal.
- Dead ends: none; the failure was invisible until a line number disagreed.

## Fix
- glm: explicit `git push origin <branch>`, then `scripts/sync_workers.sh`, then the same hash confirmed on all 8 hosts;
  later `git archive <pin>` staging so editing a checkout mid-run changes nothing (u1 §3).
- V4.1: `set -euo pipefail`, rc checks, extract to `$TREE.new` then `mv`, read back REV and file hash from all hosts,
  refuse unless every host's `SHIPPED_REV` equals HEAD+dirty (untracked counted), fingerprint the env across hosts.
- Harness pattern: scp to `*.new` then `mv`; md5 of every staged and host file; rolling restart at run boundaries; the
  harness version = hash of the code files, recorded per run.

## Cost
glm: one night of invalid experiments (4 fix tests) [reported]. Others unknown.

## Generalizable rule
Every multi-host launch reads back a code hash and an effective-env fingerprint from every host and refuses on any
mismatch; every log header carries host, commit+dirty and env, and the last line is `# EXIT <rc>`.

## Evidence
- `glm-tpu @ 34f2e4c9` (RESEARCH_LOG 2026-07-09 15:20), `@ 5e40bcf1` (2026-07-23), `@ 0dc64484` (2026-07-17 draw-3 INFRA)
- [private notes: deepseek-v4-port] items 4, 5, 13, 14, 21, 22
- [private notes: shared-pod infra] (hot code swap; [private notes: co-tenant project])
- `ergo-private/notes/h1-glm-family.md` item 17; `notes/LESSONS.md` §3 items 6-7
- `ergo-private/notes/playbook-src/glm.md` #7, #43; `playbook-src/deepseek.md` #40
- Related: [018](018-remote-command-strings-fail-at-launch.md), [../../ops/launch-and-recovery.md](../../ops/launch-and-recovery.md)
