---
id: INC-proc-2026-12-05-short-sha-typo-in-chain-script
title: A hand-typed short commit sha in a queued chain script had one wrong digit; the chain waited 1.5 h behind the lock and then stopped at its first step
date: 2026-12-05 / 2026-12-05 (fixed and relaunched within minutes)
project: amazon-ergo
tags: [symptom:launch-failure, layer:launcher, layer:evaluation, hw:v4-64, stack:bash, stack:git]
status: mitigated
---

# A typo in a short commit sha stopped a queued chain

## Context
Pod chains are bash scripts queued behind `chain.lock`. chain46 (a CPU-oracle mechanism test) was written while
chain45 held the lock, with `C=6c0fca36; C=$(git rev-parse $C)`. The real commit was 6c0fca3**3**.

## Symptom
When chain45 released the lock, chain46 failed at once. `git rev-parse` printed an error but echoed the bad string,
so `C` still held a value. `git archive` failed, the remote `tar -x` got nothing, and the sha check of the staged
`l5_oracle.py` compared '' with the expected sum. It logged "stage w0 sum mismatch '': stop". An empty
`/dev/shm/ergo/src/6c0fca36` was left on w0.

## Root cause
A short sha typed by hand, and no check that `rev-parse` succeeded. `$(git rev-parse X)` does not stop the script when
X is unknown.

## How it was attacked
- What worked: the stage step's sha check (a guard written for a different failure) stopped the chain before any
  oracle work. Fix = full 40-char sha copied from `git rev-parse`, remove the empty dir, relaunch.
- Dead ends: none.

## Fix
In chain scripts, write the full sha (paste from `git rev-parse HEAD`) and guard it:
`C=$(git rev-parse --verify --quiet "$C^{commit}") || { log "bad commit"; exit 1; }`.

## Cost
About 2 minutes after the lock was released [measured]. It would have been a lost night if the chain had not checked
the staged tree's sha.

## Generalizable rule
Never hand-type commit ids into queued automation. Paste full shas and verify them with `rev-parse --verify` before
the first side effect. Checksum checks on staged trees catch more than the case they were written for.

## Evidence
- [private notes: amazon-ergo] session log 2026-12-05 (chain script, "stage w0 sum mismatch")
- Related: [039](039-taskstop-left-chain-script-running.md), [038](038-chain-retry-on-any-failure-and-line-number-header-copy.md)
