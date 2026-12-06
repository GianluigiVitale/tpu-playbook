---
id: INC-ops-2026-08-27-proxy-mimics-credential-failure
title: Every gcloud call failed for every identity: a local proxy, not expired credentials
date: 2026-08-27 / 2026-10-21 (workaround)
project: other
tags: [symptom:silent-failure, layer:network, hw:cpu, stack:gcloud]
status: mitigated
---

# Every gcloud call failed for every identity: a local proxy, not expired credentials

## Context
The Windows PC that drives gcloud, the spot watcher and SSH to the pods. Occurrences 2026-08-27 13:22 and 2026-10-21.

## Symptom
- 2026-08-27: every gcloud call `CERTIFICATE_VERIFY_FAILED`, user and service account alike; PowerShell and SSH fine.
  Watcher and listener died silently (67 min unsupervised; see [017](017-terminal-qrs-hold-quota-watcher-death.md)).
  It looked like credential expiry.
- 2026-10-21: python, gcloud, curl and PowerShell connections reset (`ConnectionResetError(10054)`) while `node.exe`
  got through.

## Root cause
- 2026-08-27: a stray debugging proxy set in `HTTPS_PROXY` intercepted TLS.
- 2026-10-21: unknown; local security software suspected, not confirmed.

## How it was attacked
- What worked: noticing the failure was identical for every identity, then checking `HTTP_PROXY`/`HTTPS_PROXY`.
- Dead ends: treating it as credential expiry.

## Fix
- Check proxy variables first; unset the stray proxy.
- 2026-10-21 workaround: [private notes: spot-automation], a local CONNECT proxy on 127.0.0.1:8899 run by node;
  set `HTTPS_PROXY`/`HTTP_PROXY` to it only in the shell that needs it.

## Cost
67 min unsupervised and a zone slot held by a SUSPENDED QR (2026-08-27) [reported]; 2026-10-21 unknown.

## Generalizable rule
When every gcloud call fails the same way for every identity, check the local network path (proxy variables,
security software) before credentials.

## Evidence
- [private notes: spot-automation] §5 (Aug 27 13:22), "Current state - 2026-10-21"; [private notes: spot-automation] item 6
- [private notes: spot-automation]
- `ergo-private/notes/k6-ops.md` §1(c), §1(d); `notes/playbook-src/ops-infra.md` incident 14
- Related: [018](018-credential-expiry-and-sa-role-gaps.md), [029](029-windows-controller-limits.md)
