---
id: INC-ops-2026-07-13-pod-recreation-wipes-host-state
title: The v4-64 pod was recreated several times; every per-host disk, env, cache and IP was lost
date: 2026-07-13 / open (recurs whenever the QR is recreated)
project: glm-5.x, other
tags: [symptom:data-loss, symptom:ssh-unreachable, layer:infra, layer:network, hw:v4-64, stack:gcloud]
status: mitigated
---

# The v4-64 pod was recreated several times; every per-host disk, env, cache and IP was lost

## Context
The shared on-demand v4-64 (`YOUR_TPU_NAME*`, YOUR_ZONE) was deleted and re-queued more than once:
- 2026-07-04: reprovisioned as QR `YOUR_QR_NAME` (stale `SUSPENDING` QR had to be force-deleted first).
- between 2026-07-13 and 07-16: whole pod recreated with new hostnames (new QR, hostname prefix `t1v-n-XXXXXXXX`).
- 2026-08-23: old QR -> new QR after the full-disk SSH loss ([003](003-full-boot-disk-ssh-key-refused.md)).
- 2026-09-24: old QR -> new QR after the host-RAM freeze ([001](001-host-ram-runaway-freezes-worker.md)).
- around 2026-10-24: the current slice (hostname prefix `t1v-n-XXXXXXXX`) appears to have been recreated; the glm-tpu
  venv, packed checkpoint and topology binding are gone (inferred from host contents, UNVERIFIED).

## Symptom
- All 8 disks wiped (GLM, July); bucket mirror found never to have existed ([007](007-backup-sync-silently-not-running.md)).
- Ray workers joined with rc=0 but never appeared: `Failed to connect to GCS at <head-ip>:6379` (firewall rule pointed
  at the old pod's tag, see [010](010-inter-host-ports-blocked-by-firewall.md)).
- New external IPs: SSH aliases stale (`~/.ssh/config` managed block rewritten; stale aliases such as `<old-alias>`
  still existed on 2026-12-02). Host keys change.
- New hostnames: anything bound to hostnames/worker suffixes (GLM packed checkpoint topology binding) is invalid.

## Root cause
QR recreation provisions new VMs: new boot disks, new hostnames, new external IPs, new host keys, a new per-instance
network tag. Only GCS and git persist.

## How it was attacked
- What worked: git push discipline (a 26-agent audit confirmed no lost commits, GLM); an INFRA classifier kept the bad
  draw out of the verdicts; reading the new tag from the metadata server.
- Dead ends: none recorded.

## Fix
- Recreation checklist: reprovision every worker (`glm-tpu/scripts/provision_worker_glm.sh`, fixed `setup.sh`),
  `gcloud compute firewall-rules update YOUR_RAY_FIREWALL_RULE --target-tags=<tag from metadata server>`, rewrite SSH
  aliases, pin per-worker host keys from `gcloud compute tpus tpu-vm get-guest-attributes`
  ([private notes: spot-automation]), re-enable lingering on every host ([026](026-removeipc-wipes-dev-shm.md)),
  re-capture topology and re-bind packed checkpoints.
- Rehydration measured at 8m18s with `setup.sh --folder=glm-tpu` on v4 (2026-08-26) [reported].

## Cost
GLM: a lost draw (INFRA) plus re-provisioning [reported]. Each recreation also loses the on-demand queue position and
can wait in `WAITING_FOR_RESOURCES` (2026-08-23) [reported]. The 2026-07-04 re-provision reached ACTIVE fast;
the feared "3-week wait" did not happen [reported].

## Generalizable rule
Assume the pod can come back as new machines: keep code in git, data in a same-region bucket, environment as a
tarball keyed by lock hash, and a scripted recreation checklist (firewall tags, aliases, host keys, linger, topology).

## Evidence
- `glm-tpu @ 80e21e9c` (recovery, 26-agent audit), `c01b7a78` (firewall tag); glm-tpu `RESEARCH_LOG` 2026-07-16 23:55, 07-17 03:15; `notes/playbook-src/glm.md` incident 16
- [private notes: spot-automation] §5 (Jul 4, Jul 16, Aug 23), §6; §5 (Sep 24)
- `ergo-private/notes/u5-pod-inventory.md` §3; `notes/u1-glm-tpu-methodology.md` §14; `notes/k6-ops.md` §1(e)
- Related: [001](001-host-ram-runaway-freezes-worker.md), [003](003-full-boot-disk-ssh-key-refused.md),
  [010](010-inter-host-ports-blocked-by-firewall.md), `ops/launch-and-recovery.md`
