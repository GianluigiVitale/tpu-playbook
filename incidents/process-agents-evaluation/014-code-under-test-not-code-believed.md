---
id: INC-proc-2026-07-09-code-under-test-not-code-believed
title: Results came from code other than the code believed: stale workers, unshipped trees, uncommitted producers
date: 2026-07-09 (first seen, GLM) / 2026-10-26 (DSV4.1 ship checks); recurring
project: glm-5.x, deepseek-v4.1, mxu-numerics
tags: [symptom:wrong-output, symptom:silent-failure, layer:agent-workflow, layer:launcher, layer:evaluation, hw:v4-64, hw:v6e, stack:jax, stack:vllm, stack:tpu-inference]
status: fixed
---

# Results came from code other than the code believed

## Context
Multi-host work where each host has its own checkout or shipped tree, and agents launch and report runs. The result
was attributed to HEAD (or to a fix) that the hosts were not running.

## Symptom
| Where, when | What happened |
|---|---|
| GLM, 2026-07-09 (v4-64, per-host `~/tpu-inference` checkouts) | An fp8 build kept failing at `kv_utils.py:204` "after the fix". Only worker 0 had the new commits; workers 1-7 were at [fork commit]. `git push -q` with no arguments had not updated a fork branch. One night of fix tests (4) was invalid. Exposed by an MLIR `loc(...)` line mismatch (the fixed select had moved to line 234). |
| DSV4.1, 2026-10-26 | `ctl.sh ship` had no rc check and stamped `SHIPPED_REV` in a separate ssh, so a host with 0/60 files was labelled with the new rev. `serve_gate` gated a stale `/dev/shm` tree ([fork commit]) while attributing it to HEAD defaults. `${DSV41_ACT_QUANT:-all}` turned an explicit empty value into "all". Launchers overrode caller env and recorded the requested value, not the one used. |
| DSV4.1 lane reviews, Oct 2026 | Test logs written before the tip commit (passes measured on an earlier tree); results produced from an uncommitted tree (`src=<sha>+<hash>`). |
| mxu-numerics, 2026-10-08 | v6e MECH-15 numbers came from an uncommitted inline script; input identity with v5e was "likely, not proven". |
| DSV4 VM reset | rsync-restored copies of the fork and venv were stale (a non-editable dir missing a fix, a pre-migration venv). |

## Root cause
No check that the code (and env) on every host equals the commit the result is attributed to, and no record of what
actually ran. Confirmed by line-number mismatch (GLM), by reading back hashes from all hosts (DSV4.1), and by audit of
log timestamps against commits.

## How it was attacked
- What worked: comparing compiler `loc()` line numbers with the source; adversarial lane reviews tagging claims
  [V] / CONTRADICTED / UNVERIFIED; reading back rev and hash from every host.
- Dead ends: re-running the "fixed" build on stale workers (GLM, one night).

## Fix
- GLM: explicit `git push origin <branch>`, `scripts/sync_workers.sh`, same hash confirmed on all 8 hosts; later a
  code-fingerprint guard (`GLM_EXPECT_CODE_HASH`) refuses to start on drift. On 2026-07-23 it turned a recurrence (a w6
  `index.lock`) into a 75-second refusal (`34f2e4c9`, `5e40bcf1`).
- DSV4.1: `pipefail` plus rc checks, extract to `$TREE.new` then `mv`, read back rev and hash from all hosts, refuse to
  run unless every host's `SHIPPED_REV` equals HEAD, fingerprint env across hosts.
- mxu-numerics: committed producer [private notes: mxu-numerics], re-measured with provenance (`472e666`).
- DSV4: re-clone from GitHub and rebuild instead of trusting restored state.

## Cost
GLM: one night of invalid experiments [reported]. Others: unknown.

## Generalizable rule
Every result log carries host, commit plus dirty flag, the env actually used and an EXIT line; launchers verify one
code hash on every host and refuse otherwise; numbers you will cite come only from committed producers.

## Evidence
- `glm-tpu` @ `34f2e4c9`, `5e40bcf1`; RESEARCH_LOG 2026-07-09 15:20
- [private notes: deepseek-v4-port] items 4, 5, 13, 14, 21, 22, 24; `ergo-private/notes/k3-deepseek.md` §1.2, §3 item 18
- [private notes: mxu-numerics] 2026-10-10 evening
- `ergo-private/notes/playbook-src/glm.md` §7; `playbook-src/deepseek.md` §6, §40; `playbook-src/mxu.md` §35; `ergo-private/notes/LESSONS.md` §7 #3, §8 #58
- Related: [015](015-fix-on-unexecuted-code-path.md), [../multihost-launch-runtime/](../multihost-launch-runtime/), [../../checklists/pre-launch.md](../../checklists/pre-launch.md)
