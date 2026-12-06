---
id: INC-ops-2026-09-29-removeipc-wipes-dev-shm
title: systemd-logind RemoveIPC deleted /dev/shm data (a packed checkpoint, whole user homes) when the last session ended
date: 2026-09-29 (GLM pack loss recorded; loss day unknown) / 2026-12-03 (linger enabled on all 8 hosts of the v4-64)
project: glm-5.x, other
tags: [symptom:data-loss, symptom:ssh-unreachable, layer:infra, layer:storage, hw:v4-64, hw:cpu, stack:tmux, symptom:silent-failure, layer:loader, hw:v6e, hw:v5e]
status: mitigated
---

# systemd-logind RemoveIPC deleted /dev/shm data (a packed checkpoint, whole user homes) when the last session ended

## Context
TPU and CPU hosts where large state lives in tmpfs (`/dev/shm`). Occurrences:
- glm-tpu (before 2026-09-29): a first packed checkpoint (~98 GB per host in `/dev/shm`) was deleted on six hosts.
- GLM harness study W21, 2026-10-18: session users' homes lived on a CPU host's `/dev/shm` (root disk nearly full);
  10 of 18 agent sessions lost the host.
- co-tenant project kept a keep-alive tmux session (`sleep infinity`) on one host so tmpfs models survive.
- Inventory 2026-12-02: `loginctl` Linger=no on w6 and w7 (yes on w0-w5); enabled on w6/w7 on 2026-12-03.

## Symptom
- tmpfs files gone after the operator logged out; no error (GLM; a pack costs 2 h 40 m via gcsfuse).
- W21: about 10 s after a session's last SSH call its home, `authorized_keys` and uploaded tree vanished; from then
  on the host refused the session's key, for the rest of the session.

## Root cause
systemd-logind `RemoveIPC=yes` (default) deletes every file a non-system user owns under `/dev/shm` when that user's
last login session ends, unless lingering is enabled. Calibration under `sudo -u` (no login session) cannot show it.

## How it was attacked
- What worked: reading which sessions had the refusal string (W21); comparing linger state per host.
- Dead ends: none recorded.

## Fix
- `sudo loginctl enable-linger <user>` on every host that keeps tmpfs state (done on all 8 GLM hosts), or
  `RemoveIPC=no`, or keep a persistent tmux session alive on that host. A recreated host needs it again.
- On a shared pod, enabling linger is a host change: ask the slice owner first. On the v4-64 this was done for w6/w7
  on 2026-12-03; Linger=yes on all 8 hosts since (`ergo-private/notes/r1-tpu-results.md` keepalive row).
- Keep a backup of tmpfs state in the bucket (GLM kept the packed checkpoint there).

## Cost
GLM: one full pack on six hosts (pack ~2 h 40 m) [reported]. W21: 10 sessions repeated (s19-s28) [reported].

## Generalizable rule
Before putting anything in `/dev/shm` on a Linux host, check `loginctl show-user <user> -p Linger` and enable linger
(or keep a session alive); tmpfs state must also be rebuildable from GCS.

## Evidence
- `glm-tpu/docs/development/HANDOFF.md` L70-78, `glm-tpu/README.md` L315 @ `a41356a4`
- [private notes: glm-5.x decision log] (2026-10-18); the GLM paper repository, [private commit]
- `ergo-private/notes/u6-critic.md` C2; [private notes: shared-pod infra]; `notes/u1-glm-tpu-methodology.md` §5, §15
- `ergo-private/notes/playbook-src/glm.md` incident 40
- Related: [005](005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md), [009](009-pod-recreation-wipes-host-state.md)

## Second report of the same event (formerly load-016)

This event was filed twice in the working notes, once as load-016 (Files in /dev/shm vanish about 10 s after your last SSH session ends). The second report is kept below, unedited apart from heading levels and links.

### Context
Projects stage weights, packed checkpoints, venvs, inputs and even user homes in tmpfs (`/dev/shm`) because root disks
are small (97 GB, some hosts full). Default systemd-logind on the TPU VM images has `RemoveIPC=yes` and lingering off.
Occurrences:
1. GLM-5.3 on v4-64: a first tmpfs pack (~98-107 GB per host, multi-hour) was deleted on six hosts (late Sept 2026).
2. Harness study, EU v6e-8 spot session, 2026-10-15: the models directory in `/dev/shm` emptied under a running launcher
   (cause "not established"; RemoveIPC probed as the likely mechanism).
3. Harness study W21 red-team on a CPU host, 2026-10-18: session users' homes lived in `/dev/shm`; 10 of 18 sessions lost
   the host.
4. co-tenant project on the v4-64: worked around with a keep-alive tmux session.

### Symptom
- Packed checkpoint files gone on some hosts; no error until the next load.
- W21: after the first logout the host refused the session's key (home, `authorized_keys` and uploaded tree deleted);
  in each affected session the host stayed unreachable to the end.
- 2026-10-15: completion marker gone, then `launch_h7_gt.sh: line 267: deepseek: unbound variable` (an empty glob
  cascaded into a bash associative-array bug).

### Root cause
systemd-logind `RemoveIPC` (on by default) deletes every file a non-system user owns under `/dev/shm` when that user
fully logs out, about 10 s after the last SSH call. Confirmed by probe: a file was gone 25 s after logout and kept while a
tmux session was alive (log entry); after enabling linger a new user's home survived 25 s after logout (log entry). The
calibration had run as `sudo -u` (no login session) and could not show it.

### How it was attacked
- What worked: logout probes with a marker file; `loginctl show-user <u> -p Linger` per host.
- Dead ends: none recorded.

### Fix
`loginctl enable-linger <user>` on every host before any tmpfs pack or staging (GLM did all 8 hosts; W21 `pod/setup.sh`
enables it for every session user, private commit), or `RemoveIPC=no`, or keep a tmux session alive (a detached session running
`sleep infinity`). Launchers re-fetch missing inputs from the bucket before each job and trust only `_COMPLETE`
markers written last (log entry). Keep a bucket backup of any packed checkpoint (restore + verify replaces a multi-hour
repack). On 2026-12-02 Linger was `no` on w6 and w7 (yes on w0-w5); it was enabled with the slice owner's OK on 2026-12-03.

### Cost
GLM: one 2 h 40 min pack [reported]. W21: host-side logs of s1-s18 lost (except s1, s7) and ten sessions repeated
(s19-s28) [reported]. 2026-10-15: one failed attempt (2 of 5) [reported].

### Generalizable rule
On any shared Linux host, check `Linger` before putting anything in `/dev/shm`; enable it (or `RemoveIPC=no`) on every
host, and treat tmpfs as volatile anyway: everything there must be re-creatable from GCS by sha.

### Evidence
- [private notes: glm-5.x] "Host setting"; [private notes: glm-5.x]
  (added `@ 7e63d190`, 2026-09-28); [private notes: glm-5.x] L188
- [private notes: glm-5.x decision log] ([private commit], 2026-10-18) and log entry ([private commit], 2026-10-15)
- `ergo-private/notes/u6-critic.md` C2; [private notes: shared-pod infra] (keep-alive); `notes/u1-glm-tpu-methodology.md` §5, §15 item 10
- `ergo-private/notes/playbook-src/glm.md` §40; `notes/LESSONS.md` §3 item 9
- Related: [ops-pod-infra/005](005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md) (reboot also wipes
  tmpfs), [multihost-launch-runtime/008](../multihost-launch-runtime/008-one-host-missing-file-looks-like-tpu-wedge.md)
  (/tmp file aged out), `proven-paths/per-host-packed-weight-cache.md`, `hardware/v4-64-pod.md`
