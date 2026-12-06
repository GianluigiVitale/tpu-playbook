---
id: INC-ops-2026-08-27-gcloud-ssh-plink-hangs-multihost
title: gcloud tpu-vm ssh from Windows hangs on a multi-host slice (plink waits on per-host host-key prompts)
date: 2026-08-27 / 2026-08-27 (workaround)
project: other
tags: [symptom:hang, layer:network, hw:v5e, hw:v4-64, hw:cpu, stack:gcloud]
status: mitigated
---

# gcloud tpu-vm ssh from Windows hangs on a multi-host slice (plink waits on per-host host-key prompts)

## Context
`YOUR_V5E_INSTANCE` (v5litepod-16, 4 hosts), driven from a Windows PC, 2026-08-27. Same pattern applies to the 8-host v4-64.

## Symptom
`gcloud compute tpus tpu-vm ssh ... --worker=all` hung 10+ min with five orphaned `plink` processes; plain
`ssh <alias>` to the same host answered instantly.

## Root cause
On Windows gcloud shells out to plink, which prompts once per host for an unknown host key; a single piped `y`
answers one host and starves the others.

## How it was attacked
- What worked: comparing with a plain OpenSSH alias.
- Dead ends: none recorded.

## Fix
- Plain SSH aliases per worker (`YOUR_TPU_HOST-w0..w7` style) for all automation; gcloud only for the first connection, which
  propagates the key (feed one answer per host if you must).
- Pin per-worker host keys from `gcloud compute tpus tpu-vm get-guest-attributes` into a managed `~/.ssh/config` block
  with `StrictHostKeyChecking yes` ([private notes: spot-automation]) instead of
  `StrictHostKeyChecking no`.
- Fan out to the 8 v4 workers from Windows over the aliases: on 2026-12-02 SSH from w0 to w6/w7 was denied
  (`Permission denied (publickey)`), w0 -> w1..w5 worked with the GCE key.

## Cost
10+ min hang and orphaned processes [reported].

## Generalizable rule
Use plain SSH aliases with pinned host keys for pod automation from Windows; use `gcloud ... tpu-vm ssh` only to
propagate keys.

## Evidence
- [private notes: spot-automation] item 8; [private notes: spot-automation] §3 "SSH"
- [private notes: spot-automation]
- `ergo-private/notes/k6-ops.md` §1(c), §1(d), §5 item 8; `notes/u6-critic.md` A9, C4
- `ergo-private/notes/playbook-src/ops-infra.md` incident 15
- Related: [029](029-windows-controller-limits.md), [009](009-pod-recreation-wipes-host-state.md)
