---
id: INC-mh-2026-12-04-collect-dirtied-tree-blocked-launches
title: Result collection wrote into the repo, the untracked files made the tree dirty, and the clean-tree launch guard refused 20 launch retries
date: 2026-12-04 / 2026-12-04
project: amazon-ergo
tags: [symptom:silent-failure, symptom:cost-spike, layer:launcher, layer:agent-workflow, hw:v4-64, stack:tmux]
status: mitigated
---

# `collect` into the repo dirtied the tree and blocked launches

## Context
ergo-tpu-v4-64 launches stage a `git archive` of a pinned commit to every host. `ergo_tpu/launcher/stage.py`
`resolve_commit` refuses a dirty tree, and "dirty" includes **untracked** files
(`git status --porcelain --untracked-files=normal`). `ergo collect` copies each run's receipts and gate JSONs to
`--out-root`, default `REPO_ROOT/results` (`ergo_tpu/cli.py:495`), and `results/` is not in `.gitignore`.

## Symptom
```
working tree is dirty (tracked changes or untracked files); commit, or pass --allow-dirty
```
After a `collect`, the next launches of the run chain were refused; 20 launch retries failed before the cause
was found (run chain log, 2026-12-04 09:56-10:16 UTC: `launch mxpid-20261204-095641 try 1..20 failed: StageError:
working tree is dirty`; the chain then gave up on that run, ~20 min of pod idle).

## Root cause
Collected results are untracked files inside the repo; the guard (correctly) counts them as dirty. Same family as
"workflow agents writing notes/ make it dirty" (`notes/r1-tpu-results.md` Notes).

## How it was attacked
- Worked: read the refusal text, `git status --porcelain` showed only new `results/<date>-<rung>/` files.
- Not a fix: `--allow-dirty` ships tracked changes via `git stash create` but not untracked files, and weakens the
  provenance guard for every later launch.

## Fix
Collect results to a directory outside the repo (or add `results/` to `.gitignore` if they are never committed);
keep the guard. Retry logic must not retry a deterministic refusal: a "dirty tree" refusal is not a transient error.

## Cost
20 refused launches (~20 min pod idle), counted in the run chain log.

## Generalizable rule
Any tool that writes run output must write outside the source tree the launcher fingerprints; and a launch chain
should stop, not retry, on a guard refusal.

## Evidence
- `ergo-tpu-v4-64/ergo_tpu/launcher/stage.py:32-42`, `ergo_tpu/cli.py:495`, `.gitignore` @ d77cd83
- `ergo-private/notes/r1-tpu-results.md` "Notes" (`ergo launch` refuses a dirty tree)
- Related: [TOOL-launch-policy](../../toolbox/guards-preflight.md#tool-launch-policy-clean-pushed-allowed-branch-launch-policy),
  [proc-036](../process-agents-evaluation/036-stopped-chain-child-kept-launching-collided-runs.md),
  [proc-038](../process-agents-evaluation/038-chain-retry-on-any-failure-and-line-number-header-copy.md) (same retry
  pattern later the same day: 40 attempts on a config error; fail-fast rule)
