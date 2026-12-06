---
id: INC-ops-2026-09-24-host-ram-runaway-freezes-worker
title: One v4 worker stops answering SSH ("banner exchange" timeout) after a checkpoint load fills its host RAM
date: 2026-09-24 / 2026-09-24 (mitigated: OOM hardening at boot; pod requeued)
project: other, deepseek-v4
tags: [symptom:ssh-unreachable, symptom:oom-host, layer:infra, layer:loader, hw:v4-64, stack:gcloud]
status: mitigated
---

# One v4 worker stops answering SSH ("banner exchange" timeout) after a checkpoint load fills its host RAM

## Context
On-demand v4-64 `YOUR_TPU_NAME` (QR `YOUR_QR_NAME`), YOUR_ZONE, 8 hosts x 4 chips, 400 GiB RAM per host and no
swap. A DeepSeek-V4 checkpoint (274 GB) was loaded on worker 0 only. [private notes: spot-automation] calls this the
"4th time this has happened; every earlier time the pod was recreated" (dates of the earlier 3: unknown).
A related host-RAM kill: the first 32-chip DeepSeek-V4 Ray load (2026-06-14), where every host loaded the full bf16
model (530 GB) into CPU RAM and Ray killed a worker at 387 of 400 GB.

## Symptom
```
Connection timed out during banner exchange
```
on worker 0 only. TCP connects but sshd never sends its banner. The node stays `READY`/`ACTIVE`, workers 1-7 answer,
and even worker 1 -> worker 0 over the internal network hangs. First guesses: IP, firewall, or Google reclaiming the
pod. All wrong.

## Root cause
Host RAM exhaustion on one worker: free RAM went 284 GiB -> 6.7 GiB at 07:44Z within ~3 min, then 2 GiB, then
silence at 08:58Z [reported]. Workers 1-7 kept ~299 GiB free. With no swap the kernel thrashed instead of killing a
process, so sshd was alive but could not answer. Confirmed from Google's runtime-monitor log, no SSH needed.

## How it was attacked
- What worked: read the per-worker free-RAM series from Cloud Logging (confirmed in ~30 s):
  ```
  gcloud logging read 'resource.type="tpu_worker" AND resource.labels.node_id="YOUR_TPU_NAME" AND jsonPayload.verb="memoryanalyzer"' --project=<project> --limit=300 --format="value(timestamp,resource.labels.worker_id,jsonPayload.system_available_memory_GiB)"
  ```
  Also useful without SSH: `gcloud compute tpus tpu-vm get-guest-attributes` (`sshable`, `lifecycle booted`) and
  `tpu-vm describe --format="value(name,state,health,runtimeVersion)"`.
- Dead ends: `simulate-maintenance-event --workers=0` to reboot one worker restarted the whole slice
  (see [002](002-maintenance-event-restarts-whole-slice.md)). There is no per-worker reboot API and no stop/start for
  QR slices.

## Fix
- [private notes: spot-automation]: caps `user.slice` (ssh, tmux, sudo from them) at 90 % of RAM so the kernel
  kills inside that group instead of freezing the host; runs `earlyoom` to kill the biggest python/vllm/ray process
  under 4 % free; persistent journal (`journalctl -b -1 -u earlyoom`). Installed at boot by the spot startup script,
  passed with `--metadata-from-file=startup-script=` at create ([private notes: spot-automation]). Per-job override:
  a per-job cap override (e.g. 95 %) or `sudo systemd-run --scope -p MemoryMax=...`.
- State on 2026-12-02 (read-only inventory): a host OOM-guard script active, `user.slice MemoryMax` =
  387,003,920,384 B; earlyoom `-m 4,2 --prefer ^(python|pt_main_thread|vllm|ray::|jupyter)`. Two consequences:
  tmpfs pages you write are charged to `user.slice`, and your JAX python is the PREFERRED earlyoom victim below 4 %.
- DeepSeek-V4 variant: load the native FP8/FP4 checkpoint (159 GB), shard packed weights to TPU, dequantize on device;
  host-RAM peak 169-205 GB flat ([private notes: deepseek-v4-port]).
- Remains: earlyoom kills one rank, its peers then hang at the next barrier unless the job has an abort path.

## Cost
~1 h with worker 0 dark, then the owner deleted the QR and queued a new one (new IPs, SSH config rewrite, re-setup)
[reported]. DeepSeek variant: ~1 session plus a 530 GB bf16 bucket copy that became waste [reported].

## Generalizable rule
Compute checkpoint bytes per host against that host's RAM (minus co-tenants and tmpfs) before any load, never stage a
whole checkpoint on one host, and make sure OOM hardening is active on every worker first. A single-worker
"banner exchange" timeout with the node READY means host RAM: check the memoryanalyzer log before touching anything.

## Evidence
- [private notes: spot-automation] §4 "Connection timed out during banner exchange", §5 (Sep 24)
- [private notes: spot-automation] (a bucket copy of the OOM-guard script is what the startup script installs)
- `ergo-private/notes/k6-ops.md` §1(c), §1(d), §5 item 2; `notes/u5-pod-inventory.md` §5
- [private notes: deepseek-v4-port] 2026-06-14 "(late pm)", "(night)"; `notes/playbook-src/deepseek.md` incident 8
- Related: [002](002-maintenance-event-restarts-whole-slice.md), [009](009-pod-recreation-wipes-host-state.md),
  [025](025-shared-pod-co-tenants-hold-chips-and-ram.md), `ops/shared-pod.md`
