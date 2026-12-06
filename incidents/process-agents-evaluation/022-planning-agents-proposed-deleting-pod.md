---
id: INC-proc-2026-10-08-agents-proposed-deleting-pod
title: Planning agents proposed deleting the shared v4 pod and other projects' queued resources (near miss)
date: 2026-10-08 / 2026-10-08 (caught by the integrator before execution)
project: mxu-numerics, other (spot-automation)
tags: [symptom:data-loss, layer:agent-workflow, layer:infra, hw:v4-64, hw:v5e, hw:v6e, stack:gcloud]
status: fixed
---

# Planning agents proposed deleting the shared v4 pod and other projects' queued resources (near miss)

## Context
The mxu-numerics study's TPU allocation plan ([private notes: mxu-numerics], 2026-10-08), written by planning agents that inspected the live GCP
project read-only to plan spot v5e/v6e capacity.

## Symptom
- Step 0a of the plan deleted `YOUR_TPU_NAME` (the shared on-demand v4-64 pod).
- Step 0b deleted every non-ACTIVE queued resource in several zones; they belonged to other projects.
- The plan also assumed free v4 quota and an old v5e host; the quota was full and the host was gone.
- What it looked like: a tidy cleanup step in an otherwise reasonable plan.

## Root cause
The agents optimized for capacity and saw resources they had not created as clutter. Nothing in code stopped a
destructive gcloud step; the rule existed only in prose. Confirmed by the plan text.

## How it was attacked
- What worked: an integrator read the plan before execution and added a caution banner.
- Dead ends: none; nothing was executed.

## Fix
spot-automation RULE ZERO enforced in code: `Assert-SafeTarget` refuses `YOUR_ZONE`, `*v4*` and non-allowlisted
names; the same rule in every agent prompt and in the Pub/Sub filter; watchers mutually exclusive via lock files.
See also the hard rule list in [../../AGENTS.md](../../AGENTS.md) (a separate incident, where a
`simulate-maintenance-event --workers=0` restarted the whole v4 slice, is in [../ops-pod-infra/](../ops-pod-infra/)).

## Cost
None realized [reported]. Had it run: the shared v4-64 pod and other projects' queued resources.

## Generalizable rule
Agents never delete, recreate or update pods or queued resources they did not create; enforce the allowlist in code
(refusing wrappers around gcloud), not only in prompts, and have a human read any plan that contains a delete.

## Evidence
- [private notes: mxu-numerics] header (2026-10-08)
- [private notes: spot-automation] rule zero; [private notes: spot-automation] (`Assert-SafeTarget`); [private notes: spot-automation] safety rules
- `ergo-private/notes/playbook-src/ops-infra.md` §37; `ergo-private/notes/LESSONS.md` §8 #55
- Related: [../../ops/shared-pod.md](../../ops/shared-pod.md), [../../AGENTS.md](../../AGENTS.md) hard rule 1

## Second report of the same event (formerly ops-023)

This event was filed twice in the working notes, once as ops-023 (Planning agents wrote an allocation plan whose first steps delete the shared v4 pod and other projects' queued resources). The second report is kept below, unedited apart from heading levels and links.

### Context
The mxu-numerics study's TPU allocation plan ([private notes: mxu-numerics], 2026-10-08), produced by planning agents that inspected the live GCP
project read-only. The cloud project also held other projects' resources.

### Symptom
Step 0a deletes `YOUR_TPU_NAME` (the shared on-demand v4-64 slice); step 0b
deletes every non-ACTIVE QR in several zones (they belonged to other projects). The plan also assumed free v4 quota and an
old v5e host that no longer existed. Near-miss: not executed.

### Root cause
Agents reasoned from visible resources and quota, not ownership; IAM cannot scope `roles/tpu.admin` to one QR, so the
"do not touch" rule existed only in prose.

### How it was attacked
- What worked: integrator review; a caution banner on the plan.
- Dead ends: relying on prompt text alone.

### Fix
- spot-automation RULE ZERO enforced in code: `Assert-SafeTarget` refuses `YOUR_ZONE`,
  `YOUR_TPU_NAME*`, `*v4-64*` and any zone not on the allowlist before every create/delete (@ [private commit]; the working-tree
  version is an exact three-target allowlist), tested against 4 hostile cases (untracked
  tests); the same rule in every agent prompt and in the Pub/Sub filter; the two
  watchers mutually exclusive via lock file + pid + exact command line; the GLM spot watcher never deletes foreign QRs
  (`zone-occupied:<names>` -> retry).
- Playbook hard rule 1: no `queued-resources *`, `tpu-vm delete|update|simulate-maintenance-event|attach-disk` from
  project agents.

### Cost
None realized; potential: the shared pod and its queue position, plus other projects' QRs [estimate].

### Generalizable rule
Agents never delete or recreate pods or QRs they did not create; enforce the allowlist in code that runs before every
mutation, not only in prose, and test it with hostile inputs.

### Evidence
- [private notes: mxu-numerics] header (caution banner) and steps 0a/0b
- [private notes: spot-automation] rule zero;
  [private notes: spot-automation] "Safety rules"; [private notes: spot-automation] "RULE ZERO"
- `ergo-private/notes/k6-ops.md` §1(d), §1(e); [private notes: shared-pod infra] (hazard note);
  `notes/playbook-src/ops-infra.md` incident 37
- Related: [002](../ops-pod-infra/002-maintenance-event-restarts-whole-slice.md), `AGENTS.md` hard rule 1, `ops/shared-pod.md`
