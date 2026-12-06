---
id: INC-ops-2026-06-13-bucket-restore-clobbers-git-checkout
title: Restoring a VM from the bucket mirror silently reverted pushed work and broke the environment
date: 2026-06-13 / 2026-06-13 (setup.sh fixed); recurred 2026-10-09 (mxu-numerics)
project: deepseek-v4, mxu-numerics
tags: [symptom:silent-failure, symptom:wrong-output, layer:storage, layer:infra, hw:v4-64, hw:v6e, hw:v5e, stack:gcloud, stack:jax]
status: fixed
---

# Restoring a VM from the bucket mirror silently reverted pushed work and broke the environment

## Context
- deepseek-v4 (deepseek-v4-port), 2026-06-13: the dev VM was reset into a v4-64 pod and rehydrated by `setup.sh` from a
  5-minute rsync bucket snapshot.
- mxu-numerics, 2026-10-09: spot v6e-4 instance A preempted (2026-10-08 22:20-22:37Z), repo restored from the gsutil-rsync
  backup on the replacement.

## Symptom
- deepseek-v4: the pushed "GAP A" fix vanished, `~/tpu-inference` became a stale non-editable copy, the venv came back
  with jax 0.9 / libtpu 0.0.39, and the `xla_tpu_use_dynamic_smem_negotiation` flag error returned.
- mxu-numerics: 9 `scripts/*.sh` lost their exec bits and a stale, disabled reaper pattern (`EngineCorX`) came back.
- June v5e (mxu-numerics): restored venv's python symlink dangling (no numpy/jax).

## Root cause
The bucket snapshot included `.git` and was restored on top of the fresh GitHub clone; the venv tarball was cut before
the env migration; rsync to GCS does not keep POSIX modes; uv venvs point to a managed CPython outside the tarball.

## How it was attacked
- What worked: diffing the restored tree against GitHub.
- Dead ends: none recorded.

## Fix
- deepseek-v4-port: `setup.sh` [4/7] restores git folders with `rsync --ignore-existing`; re-cut `vllm-env.tar.gz`
  after every env change; rebuild vLLM with `scripts/build_vllm_lkg.sh` (`~/vllm-build` is outside the synced repos).
- mxu-numerics: restore from git, not from rsync mirrors; revert exec-bit/stale-file damage to HEAD; `uv python install 3.12`
  when the venv symlink dangles.

## Cost
About half a session (deepseek-v4) [reported].

## Generalizable rule
GitHub is the source of truth for code: a bucket snapshot must never overwrite a git checkout. Snapshot environments
by lock hash and re-cut them after any pin change, including the interpreter they point to.

## Evidence
- [private notes: deepseek-v4-port] §2; [private notes: deepseek-v4-port] 2026-06-13 "(3)"
- [private notes: mxu-numerics] 2026-10-09; [private notes: mxu-numerics] §6
- `ergo-private/notes/playbook-src/deepseek.md` incident 6; `notes/playbook-src/mxu.md` incident 12
- Related: [006](006-rsync-delete-from-empty-source.md), [016](016-spot-preemption-loses-work-and-env.md)
