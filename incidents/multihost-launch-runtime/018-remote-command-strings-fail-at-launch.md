---
id: INC-mh-2026-07-19-remote-command-strings-fail-at-launch
title: Remote-launch command strings passed bash -n but failed on the workers (set -u, heredoc separators, literal $VARS)
date: 2026-07-19 / 2026-09-05
project: glm-5.x, amazon-ergo
tags: [symptom:crash, layer:launcher, hw:v4-64, stack:jax]
status: fixed
---

# Remote-launch command strings passed bash -n but failed on the workers

## Context
glm-tpu protected launch wrappers that generate shell programs as strings and run them on 8 workers over ssh,
2026-07 to 2026-09 (hunt launcher, gate-d census and PP16 HLO runs).

## Symptom
Failures only at launch time on the workers: "PP16 HLO OLDPWD prestart failure", "pre-census nounset failure", a
literal `$ARM_ENVS` reaching the launcher's `set -u` eval, `set -u` with a `local` declaration in the tmpfs pack census.
The outer wrapper had passed `bash -n`.

## Root cause
`bash -n` checks only the outer wrapper, not shell programs stored in strings for remote execution. Specific bugs: a
stray command separator after a heredoc, `set -u` with `local`, unexpanded `$ARM_ENVS`, `OLDPWD` unset under nounset.

## How it was attacked
- What worked: extracting every generated worker command and linting it.
- Dead ends: `bash -n` on the generator.

## Fix
Extract every generated worker command and run `bash -n` on it; compile embedded Python heredocs locally; static
wrapper check (`33d3f084`). Commits `c7b54c29`, `4a44f583`, `23f9108d`, `33d3f084`.

## Addendum 2026-12-02 (ergo-tpu-v4-64): exit status lost to early expansion
`ssh host "tmux new ... 'cmd; echo EXIT $?'"` always reported EXIT 0: the outer (local/remote) shell expanded `$?` before
tmux ran the command [measured, first version of `run_single_host.sh`, v4-64 w0]. Fix: escape so tmux's shell expands it
(`echo EXIT \\\$?`, as typed inside the double-quoted ssh string), and test the runner with a deliberate `exit 2` that
must print EXIT 2. Commit `ergo-private @ b6e6152` ("run_single_host: report the real exit code"). Rule: every
runner that reports a status needs a known-failing self-test.

## Cost
unknown (each failure cost one launch attempt).

## Generalizable rule
Lint the generated remote command, not the generator; prefer a stdlib Python helper sent as one argument (as glm-tpu's
`fleet.remote_command` does, 96 KiB cap) over templated shell.

## Evidence
- `glm-tpu @ c7b54c29` (2026-07-19), `@ 4a44f583` (2026-08-31), `@ 23f9108d` (2026-09-01), `@ 33d3f084` (2026-09-05)
- `glm-tpu` GATE_D_LESSONS "Review and run discipline"
- `ergo-private/notes/u1-glm-tpu-methodology.md` §3 item 5; `notes/playbook-src/glm.md` #31
- `ergo-private @ b6e6152`; `ergo-private/notes/r1-tpu-results.md` row "runner exit code"
- Related: [004](004-stale-code-or-env-on-some-hosts.md)
