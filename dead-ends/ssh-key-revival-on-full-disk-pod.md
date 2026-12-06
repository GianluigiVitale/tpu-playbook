---
id: DE-ssh-key-revival-on-full-disk-pod
title: Reviving SSH on a pod whose workers say "Server refused our key" (key, metadata and OS Login fiddling)
date: 2026-06-27, 2026-08-23
projects: [spot-automation, glm-5.x]
tags: [layer:infra, hw:v4-64, stack:gcloud]
verdict: dead (no remote fix when the boot disk is full)
---

# SSH key revival on a full-disk pod

## The idea
"Server refused our key" + password prompt looks like an auth problem: re-propagate keys and toggle metadata.

## What was tried (do not re-test)
Project metadata keys, `enable-oslogin=false`, metadata toggle, fresh key propagation, pruning keys, a new ed25519 key,
plink and OpenSSH, all workers, a brand-new username (`rescue`).

## Why it failed
The most likely cause is a full boot disk: the guest agent writes the session key to `~/.ssh/authorized_keys` and fails
silently. A brand-new username also being refused is decisive (the agent cannot write to disk at all). `/tmp/tpu_logs`
never rotates; a Google `healthagent` OOM loop once wrote ~0.7 GB/h of kernel log. On 2026-06-27 the OS Login toggle
revived workers 1-7 only.

## Cost
A full day on 2026-08-23 plus pod recreation and re-queue. [reported]

## Revisit only if
Never as the first move. Prevent: `df -h /` guard before writing, `TPU_STDERR_LOG_LEVEL=1` in `/etc/environment`, a cron
that deletes `/tmp/tpu_logs` files older than a day, root-free-space check on all 8 hosts in every preflight
([proven](../proven-paths/pod-hardening-and-idempotent-bootstrap.md)).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incident 11; "Dead ends"; [private notes: spot-automation] §4-§6
- `ergo-private/notes/playbook-src/glm.md` incident 15 (disk-full incidents posing as model bugs)
- [private notes: shared-pod infra] (healthagent log growth)
