---
id: INC-ops-2026-08-26-credential-expiry-and-sa-role-gaps
title: Unattended gcloud loop froze on expired user credentials, then broke for 5 h on a hidden IAM role gap
date: 2026-08-26 / 2026-08-28
project: other
tags: [symptom:silent-failure, layer:infra, hw:v6e, hw:cpu, stack:gcloud]
status: fixed
---

# Unattended gcloud loop froze on expired user credentials, then broke for 5 h on a hidden IAM role gap

## Context
spot-automation watcher on a Windows PC driving `gcloud` against TPU queued resources, 2026-08-26..28.

## Symptom
- 2026-08-26 04:35Z: user credentials expired; the loop froze for 4 h:
  ```
  Reauthentication failed. cannot prompt during non-interactive execution
  ```
  It logged "no action" 640 times and did no damage.
- From ~10:48 the same day, after switching to a service account: v6e creates broke for ~5 h. The logger printed
  PowerShell's `NativeCommandError` wrapper instead of gcloud's `ERROR:` line.
- The status script itself failed when the user login expired.

## Root cause
User OAuth credentials need periodic interactive reauth. The service account lacked `iam.serviceAccountUser` on the
compute service account; the real error was hidden by the logging wrapper. The SA has no storage role, so bucket
checks from the PC need the user login or an extra role.

## How it was attacked
- What worked: the `UNKNOWN` => no-action guard (an API error was never treated as "QR absent", which would have
  hammered creates); reading gcloud's own stderr.
- Dead ends: none recorded.

## Fix
- Service account (own gcloud configuration, `--configuration` + `--project` on every call) for all unattended TPU
  calls, with tpu.admin, pubsub.subscriber and `iam.serviceAccountUser`; the status script prefers the SA
  ([private notes: spot-automation]).
- Log the underlying CLI stderr verbatim.
- Bucket checks: `-BucketCheckConfiguration default`, or grant `roles/storage.bucketViewer`; bucket writes happen on
  the pod under the pod's own identity.

## Cost
~4 h frozen + ~5 h of failed creates [reported].

## Generalizable rule
Unattended loops run as a service account with exactly the roles they need, treat any API error as UNKNOWN (no
action), and log the underlying CLI error verbatim, never a wrapper message.

## Evidence
- [private notes: spot-automation] §5 (Aug 26 04:35Z, ~10:48), §9, §13
- [private notes: spot-automation]
- `ergo-private/notes/k6-ops.md` §1(a), §1(e); `notes/playbook-src/ops-infra.md` incident 13
- Related: [017](017-terminal-qrs-hold-quota-watcher-death.md), [019](019-proxy-mimics-credential-failure.md)
