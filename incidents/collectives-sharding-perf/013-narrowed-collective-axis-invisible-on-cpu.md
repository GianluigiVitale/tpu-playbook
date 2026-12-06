---
id: INC-coll-2026-10-15-narrowed-collective-axis-invisible-on-cpu
title: An all-chip health vote narrowed to one mesh axis passed ~950 CPU tests bitwise and split the vote on TPU
date: 2026-10-15 / 2026-10-16
project: glm-5.x
tags: [symptom:silent-failure, layer:collectives, layer:evaluation, hw:v5e, hw:v6e, stack:jax, stack:xla, symptom:wrong-output, layer:sharding, hw:cpu]
status: mitigated
---

# A narrowed collective axis is invisible on CPU

## Context
GLM-5.x native engine (mesh expert x feature), harness-evaluation study ("Lowerprint", GLM paper repository, Oct 2026)
on spot v5e (2x2, 4x4, 8x2) and v6e-8 (2x4, 8x1). The per-step all-chip health vote is `lax.pmin(health, ("expert","feature"))`.
This fault is the study's opening example, a constructed mutant; whether it ever occurred unprompted in production is unknown.

## Symptom
`("expert","feature")` -> `("expert",)` passed the full CPU suite (~950 tests) with bitwise-identical CPU outputs [measured].
On TPU 2x2 the all-reduce became replica groups `[[0,2],[1,3]]` and the vote split in 4/4 one-invalid-chip scenarios
(`valid=[0,1,0,1]`); on v6e 2x4 in 8/8; at 8x1 it is a no-op (feature axis of size 1) [measured].

## Root cause
On simulated CPU devices every chip reports the same flag, so a reduction over fewer chips gives the same answer; the
lowered collective (replica groups) changed, which only shows on real multi-chip layouts with a non-trivial axis.

## How it was attacked
- What worked: a probe that makes ONE chip report invalid ([private notes: glm-5.x] in the study tree); comparing lowered
  HLO replica groups.
- Measured gate effectiveness: on 156 device-reaching mutants, CPU tests missed 41.0 %; adding census property tests on
  traced programs cut it to 25.6 %; on tpu-inference the CPU suite caught nothing in the collective-axis fault class [measured].

## Fix
Detection, not a code fix: check collective axis scope in lowered HLO (census: scope x kind x axis x count), run a
one-chip-different probe on TPU, and never test with a mesh axis of size 1.

## Cost
unknown.

## Generalizable rule
CPU equality cannot validate a collective's axis set. Assert collective replica groups from lowered HLO and test on a
layout where every mesh axis has size >= 2, with per-chip-varied inputs.

## Evidence
- [private notes: glm-5.x] (log entries)
- `ergo-private/notes/k2-glm-research.md` §2 (log entries); `ergo-private/notes/k6-ops.md` §4
- Related: `incidents/process-agents-evaluation/`, [012](012-contraction-dim-sharding-adds-bf16-partial-allreduces.md)

## Second report of the same event (formerly mh-017)

This event was filed twice in the working notes, once as mh-017 (All-chip health vote narrowed to one mesh axis; chips disagree on whether to proceed). The second report is kept below, unedited apart from heading levels and links.

### Context
The GLM 32-chip engine (expert 8 x feature 4) takes, every decode step, the minimum of all chips' health flags to agree
on whether the step may proceed. In the Lowerprint harness study this one-line change was SEEDED as a fault (it is the
paper's opening example); it was not a production outage. TPU evidence on v5e `2x2`, runs 2026-10-15 (log entry).

```diff
-valid = lax.pmin(ok, ("expert", "feature"))
+valid = lax.pmin(ok, ("expert",))
```

### Symptom
On CPU: all ~950 agent-written unit tests pass with bitwise identical outputs. On a real 4-chip TPU host the all-reduce
becomes replica groups `[[0,2],[1,3]]`; in 4/4 invalid-chip scenarios the vote split (`valid=[0,1,0,1]`): only the bad
chip's group saw the flag. At layout `8x1` the change is a no-op.

### Root cause
Every simulated CPU chip reports the same flag, so a wrong-axis reduction is invisible on CPU and on any layout where
the dropped axis has size 1. Confirmed with a probe that makes exactly one chip report invalid.

### How it was attacked
- What worked: device-varied CPU execution of the production programs on a forced 32-device CPU mesh (`base`,
  `flag@one-chip`, per-device-distinct replicated inputs); a one-bad-chip TPU probe
  ([private notes: glm-5.x]); a lowered-HLO census of collective axis scope.
- Dead ends: CPU equality tests; reduced layouts with feature axis 1.

### Fix
Detection, not a code fix (the fault was seeded): run every vote/stop/health flag under shard_map with each chip in turn
invalid and assert all chips see `valid=0`; check replica groups of every vote collective in lowered HLO.

### Cost
Not applicable (study) [reported].

### Generalizable rule
Any value meant to be identical on all chips (health/stop flags, sampled token, router metadata) must be tested with
per-device-distinct values, plus a one-bad-chip probe on real hardware; CPU equality cannot see a narrowed reduction.

### Evidence
- [private notes: glm-5.x]
- [private notes: glm-5.x decision log] (date 2026-10-16, runs 2026-10-15), log entry
- `ergo-private/notes/k1-glm-main.md` §C2; `notes/k2-glm-research.md` §2; `notes/k6-ops.md` (Lowerprint paper); `notes/LESSONS.md` item 23
- Related: [007](../multihost-launch-runtime/007-host-local-failure-not-propagated.md)
