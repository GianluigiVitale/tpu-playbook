# Launch and recovery (multi-host TPU, shared pod)

Last updated 2026-12-02. Hard rules are in [../AGENTS.md](../AGENTS.md#hard-rules). Pod facts (hosts, coordinator, env)
are in [../hardware/v4-64-pod.md](../hardware/v4-64-pod.md). Path key: `notes/` = `ergo-private/notes/` (not public, see [../README.md](../README.md#evidence-pointers)).

## 1. Never reboot workers (read this first)

- There is **no per-worker reboot** on a TPU slice and no stop/start for QR slices. On 2026-09-24
  `gcloud ... simulate-maintenance-event --workers=0` (meant to revive one RAM-frozen worker) restarted the **whole slice**
  (all 8 dark at 09:19:56Z); after ~1 h the QR was deleted and re-queued (new IPs, full re-setup)
  (`notes/playbook-src/ops-infra.md` incident 7; [private notes: spot-automation] §4-5).
- Forbidden for agents: any `queued-resources *`, `tpu-vm delete|update|simulate-maintenance-event|attach-disk`,
  restarting any daemon (docker, systemd units, `healthagent`), killing other projects' jobs. Pod owner: "if something gets
  restarted the whole pod restarts and we lose the chips" ([private notes: shared-pod infra]).
- If a worker freezes: stop your own work, run the out-of-band checks (section 7), write the evidence, **ask the slice owner**.
  The escalation that worked is a request to Google Cloud TPU support for a guest-agent restart, explicitly not node deletion
  (`notes/k6-ops.md` §1e).
- Planning agents once proposed deleting `YOUR_TPU_NAME` and every non-ACTIVE QR in several zones; enforce refusals in code
  (`Assert-SafeTarget` in [private notes: spot-automation]), not only in prose (`notes/playbook-src/ops-infra.md` incident 37).

## 2. Bring-up order for a new project on the pod

1. Chip-time window agreed with the slice owner; busy check clean on all 8 ([shared-pod.md](shared-pod.md#4-busy-check-before-any-tpu-use-copy-and-adapt)).
2. Build one Python 3.12 venv with uv on w0 under `/dev/shm/<project>/venv`, with uv's managed CPython also under the tmpfs
   root (`UV_PYTHON_INSTALL_DIR`); tar it to the bucket keyed by the lock hash; restore on the other 7 at the **same
   absolute path**. Preflight `readlink -f venv/bin/python` on all 8 (`notes/u5-pod-inventory.md` §8; `notes/k6-ops.md` §5.1).
3. Stage code as `git archive <sha>` (never the CRLF Windows tree), extract to `/dev/shm/<project>/src/<sha>`, read the
   hash back from all 8, refuse on mismatch. 7 of 8 hosts once ran an old commit all night (`notes/LESSONS.md` §3.6,
   §8.58).
4. Env fingerprint per host (versions, `XLA_*`, `LIBTPU_*`, `TPU_*`, project vars) compared at init; launch under `env -i`
   with an explicit allow-list; log the **effective** env (`${X:-all}` turned an empty value into "all" once)
   (`notes/LESSONS.md` §3.7).
5. Model-free fleet smoke: explicit distributed init, topology capture (worker, `process_index`, coords), a dependent
   collective chain, a tiny program run twice (r1 == r2 bitwise), per-chip HBM table (`notes/METHODOLOGY.md` §2.1 G5).
6. Only then load weights, with a per-host RAM budget (section 6) and a loader ledger.

What it cost others: rehydrating the re-queued v4 pod with `setup.sh --folder=glm-tpu` took 8m18s [reported,
measured 2026-08-26] (`notes/k6-ops.md` §1b; [private notes: spot-automation] L436, L468); Qwen3.8-27B had first light after ~1 h, a validated server after ~12 h
(`notes/METHODOLOGY.md` §1).

## 3. Launch pattern that worked

From the PC, plain `ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 ${POD_HOST_PREFIX}N` fanned out in parallel
(not `gcloud ... ssh`, which hangs on multi-host host-key prompts). Per host:

- **Helper shipped gzip+base64 inside the ssh command line** (< 8 KB: Git-MSYS `ssh.exe` truncates near 8 KB); never via
  stdin; remote tmux/git calls read `/dev/null` ([private notes: spot-automation]; `notes/k6-ops.md` §1d).
- **`launched-<boot_id>` marker** written before starting tmux: at most one launch per host boot.
- Exact tmux targets (`=name`); refuse an existing run dir (`runs/<UTC>-<sha>-<cfg>/` is immutable); move a dirty workdir
  aside as `repo.dirty-<UTC>`, never delete it.
- Run lock `flock -n`, plus an owner file `owner=... since=... pid=$$` removed by the EXIT trap only if the pid matches.
- `setsid --wait timeout --kill-after=60 <budget>`; one session + process group per rank, `PR_SET_PDEATHSIG`, a job-tag env
  var inherited by every child ([private notes: co-tenant project]).
- Exit codes: 2 = refused before any run (lock busy, devices held, libtpu lockfile held, dirty tree, wrong commit): **not
  an attempt**, retried, capped at 3 refusals; 3 = STOP; 75 = retryable in a fresh process (max 2 attempts).
- `progress.txt` grammar: `rN rc=`, `rN rc=0 status=ok`, `DONE`, `STOP:`; STATUS file always final via EXIT trap.
- Unbuffered `python -u` with a direct redirect; never pipe a launch through `head`/`tail`/`grep` (a `| tail` hid a 4.5 h
  hang) (`notes/playbook-src/ops-infra.md` incident 41).
- **No kill path in the launcher**; kills go through a separate tool that checks PID + start time + boot id.
- Every remote call has a whole-call timeout; on timeout kill the local process tree; after the first connection failure
  do no more remote work in that pass.
- 30-line template: [private notes: glm-5.x]; queue/runner templates: [private notes: mxu-numerics],
  `tpu_queue.sh` (@ `9961a60`).

## 4. `/dev/shm` bootstrap (assume it can vanish)

`/dev/shm` is wiped on all 8 hosts by a maintenance reboot (seen 2026-08-26 19:13Z without warning; QR stayed ACTIVE,
IPs unchanged, tmux and gcsfuse gone) (`notes/playbook-src/ops-infra.md` incident 8). So:

- One idempotent `bootstrap` per project: venv tarball by lock sha, compile-cache tarball by cache key, code bundle by sha,
  uv Python under the tmpfs root. It runs when the per-host check says the boot changed.
- Before every launch compare `/proc/sys/kernel/random/boot_id` (and guest attribute `lifecycle booted`) with the last
  receipt; runs whose host boot changed are marked `preempted`, not failed.
- After any reboot or libtpu change, run a 1-minute golden (fixed prompt, per-layer checksums) before perf work.
- Large packed checkpoints in tmpfs: keep a sealed backup in the bucket only with owner approval (glm-tpu did, after a
  2 h 40 m pack was lost) (`notes/u1-glm-tpu-methodology.md` L143-144).
- Writing a systemd unit is not the same as it working: both gcsfuse units reported `inactive` for days after the reboot.
  Verify mounts and services after every boot (`notes/k6-ops.md` §1c).

## 5. Linger, RemoveIPC and keeping sessions alive

- systemd-logind `RemoveIPC` deletes a user's `/dev/shm` files when that user's **last session ends**, unless lingering is
  enabled. On 2026-12-02 `loginctl` showed **Linger=no on w6 and w7** (yes on w0-w5) [measured] (`notes/u6-critic.md` C2);
  on 2026-12-03 linger was enabled on w6/w7 with the slice owner's OK, so Linger=yes on all 8 hosts [measured]
  (`notes/r1-tpu-results.md` keepalive row).
  It cost glm-tpu one 2 h 40 m pack (six hosts) and the harness study 10 of 18 agent sessions on a CPU host
  (`notes/u1-glm-tpu-methodology.md` L143-144; `notes/playbook-src/glm.md` incident 40, log entry).
- Fixes: `sudo loginctl enable-linger <user>` on every host with Linger=no (on a shared slice ask the slice owner
  first: it changes a host setting); or keep a session
  open, e.g. a detached tmux session running `sleep infinity` ([private notes: shared-pod infra]).
  Running your job inside a detached tmux session also keeps a session alive while it runs.
- PC-side loops die with the Claude Code process: anything long-lived
  lives on the pod (tmux/nohup) or restarts from a state file ([private notes: shared-pod infra]).
- Windows ssh: one connection per request exhausted ~250 sockets per process; cap parallel ssh lanes and batch requests.
- Never keep a `tail -f` open from Windows (the open handle blocks the writer); one-shot `tail -n` only.

## 6. Memory: the failure that cost a pod

- 2026-09-24: ~280 GB loaded on w0 only; free RAM 284 GiB -> 6.7 GiB in ~3 min; no swap, the kernel thrashed instead of
  killing; symptom `Connection timed out during banner exchange` on that worker only while the node said READY
  (`notes/playbook-src/ops-infra.md` incident 7).
- Never stage a whole checkpoint on one host. Per-host loader budget (bytes in flight + tmpfs) asserted against
  MemAvailable and user.slice headroom; abort before 15 % free; keep >= 40 GB MemAvailable (V4.1 floor) and >= 64 GB if CI
  runners are present (`notes/k6-ops.md` §5.2; `notes/k3-deepseek.md` L307).
- vLLM/tpu-inference loaded the **full** model into every host's RAM before sharding (bf16 530 GB > 400 GB per host); fix
  was to load the compact checkpoint and expand on device (`notes/playbook-src/deepseek.md` incident 8).
- RAM watchdog on your own pidfile groups only (poll MemAvailable every 2 s, TERM then KILL), because earlyoom picks
  `python` first and peers then hang (`notes/LESSONS.md` §3.16).

## 7. Monitoring when SSH fails (read-only, no SSH needed)

```sh
gcloud compute tpus tpu-vm describe YOUR_TPU_NAME --zone=YOUR_ZONE --format="value(name,state,health,runtimeVersion)"
gcloud compute tpus tpu-vm get-guest-attributes YOUR_TPU_NAME --zone=YOUR_ZONE   # per worker: sshable, lifecycle booted
gcloud logging read 'resource.type="tpu_worker" AND resource.labels.node_id="YOUR_TPU_NAME" AND jsonPayload.verb="memoryanalyzer"' \
  --project=<project> --limit=300 --format="value(timestamp,resource.labels.worker_id,jsonPayload.system_available_memory_GiB)"
```

The memoryanalyzer query confirmed the 2026-09-24 RAM freeze in 30 s (`notes/k6-ops.md` §1d). `health` shows
`UNHEALTHY_MAINTENANCE` during maintenance. An SSH failure is UNKNOWN, never "done" and never "dead" by itself.

## 8. Stale lockfiles

| Lock | Meaning | Pitfall | Evidence |
|---|---|---|---|
| `/tmp/libtpu_lockfile` | libtpu takes an flock on it for the process lifetime | **any** libtpu import holds it, including a CPU-only AOT compile against a TPU topology (it made the next TPU job fail at backend init while `/dev/accel*` looked free); a stale 0-byte file from 2026-10-24 sits on w0-w5 with no holder (flock: normally not blocking, UNVERIFIED for every libtpu); workers that delete it on exit make "file absent" meaningless | `notes/k2-glm-research.md` L166-168; `notes/u5-pod-inventory.md` §2; `notes/k1-glm-main.md` L336 |
| a queue lock file (w6, w7) | mxu-numerics queue runner holds it | held = an mxu job; ask the owner, never kill | `notes/k5-mxu.md` §5.1 |
| your run lock + owner file | one TPU job per host | owner file must be removed only by the pid that wrote it | [private notes: glm-5.x] |
| `launched-<boot_id>` marker | one launch per host boot | a new boot id means bootstrap first | [private notes: spot-automation] |

Check holders, not files: `sudo -n fuser -v /dev/accel* /dev/vfio/* /tmp/libtpu_lockfile`. MaxText's AOT on a TPU host
needed `ALLOW_MULTIPLE_LIBTPU_LOAD=1`. Never run CPU AOT tools on a pod host while a TPU job of yours or anyone else's is
about to start.

## 9. Stop and kill

- Kill only what you can prove is yours: recorded PGID + start time + boot id. TERM -> 60 s -> KILL, then sweep your own
  processes still holding `/dev/accel*`. Never `pkill -f` (matched the agent's own ssh shell twice).
- Killing a tmux session leaves the python child as an orphan **holding its chip** ([private notes: shared-pod infra]).
- SIGTERM does not stop libtpu workers reliably; `kill -STOP` keeps a sick process for forensics (`notes/LESSONS.md` §3.11).
- A leaked EngineCore held a chip for 1.5 days through non-sudo sweeps (`notes/playbook-src/glm.md` incident 17): cleanup
  must be verified per host (no holder of `/dev/accel*`).
- Write results atomically, record the gate result before teardown, then `os._exit` (teardown hangs and exit 134 after
  PASS were seen) (`notes/LESSONS.md` §3.17).
- 15 s release gap before the next TPU process on that host.

## 10. Recovery by symptom

| Symptom | Most likely cause | Do | Evidence |
|---|---|---|---|
| `Connection timed out during banner exchange` on one worker, node READY | host RAM exhausted | out-of-band memoryanalyzer; stop your loads on other hosts; ask owner; **no maintenance event** | [ops-001](../incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md), [ops-002](../incidents/ops-pod-infra/002-maintenance-event-restarts-whole-slice.md) |
| `Server refused our key` on every worker, even a new username | boot disk full (guest agent cannot write `authorized_keys`) | no remote fix; owner decision. Prevention: `df -h /` guard, `TPU_STDERR_LOG_LEVEL=1`, trim `/tmp/tpu_logs` | [ops-003](../incidents/ops-pod-infra/003-full-boot-disk-ssh-key-refused.md) |
| `rc=-6`, `open(/dev/accel*): Operation not permitted` in 5-20 s | chip held by another process | `fuser -v`; wait or ask; never kill others | [private notes: shared-pod infra] |
| `RegisterTask DEADLINE_EXCEEDED`, `DEADLINE_EXCEEDED` to `<sibling>:8471` | auto-detect init, or a host not running/dark | explicit `coordinator_address`, `num_processes`, `process_id`; check all 8 started | `notes/m1-collectives-measured.md`; `notes/k6-ops.md` §2b |
| `TPU backend initialization is taking more than 60s` / bare `jax.devices()` hangs | single host on a multi-host slice | single-host override env, or run on all hosts | [mh-001](../incidents/multihost-launch-runtime/001-single-host-on-slice-init-hang.md) |
| tmux sessions gone, mount missing, `/dev/shm` empty, new boot id | maintenance reboot | bootstrap from GCS; mark runs `preempted`; golden before perf | [ops-005](../incidents/ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md) |
| `/dev/shm` files gone on a host with Linger=no, boot id unchanged | RemoveIPC (Linger=no) | keep a session / ask for linger | section 5 |
| ENOSPC, odd failures on w7 | root disk 0 free | all writes under `/dev/shm/<project>`; `TMPDIR`, `TPU_LOG_DIR` | `notes/u5-pod-inventory.md` §6 |
| Peers hang ~300 s then exit 134 | one host raised locally | abort key in coordinator KV + `os._exit`; read every host's log separately | `notes/LESSONS.md` §3.5, §3.19 |
| Multi-host core halt mid-serving ("different launch id") | a live compile on one host (eager op or layout mismatch), staggered ~21 s | precompile everything along the production start-up path; alarm on any compile after READY | `notes/LESSONS.md` §3.3; `notes/playbook-src/deepseek.md` incident 14 |
| HBM OOM crash, then everything hangs on warm reuse | leaked engine/placement group/TPU processes | full relaunch after any crash; cap KV pool explicitly | `notes/playbook-src/deepseek.md` incident 20 |
| Compile looks stuck | single-threaded compile of a huge program | watch `/proc/<pid>/stat` utime growth, not log silence | `notes/LESSONS.md` §3.14 |
| Every gcloud call fails identically (`CERTIFICATE_VERIFY_FAILED`, connection reset) | local proxy / AV on the PC | check `HTTPS_PROXY`; [private notes: spot-automation] | [ops-019](../incidents/ops-pod-infra/019-proxy-mimics-credential-failure.md) |
| VM re-created (new hostnames/IPs/host keys) | owner or Google action | re-read metadata, rewrite aliases, re-pin host keys from guest attributes, reprovision; firewall tags may need re-pointing | `notes/playbook-src/glm.md` incident 16; `notes/k6-ops.md` §1d |

## Related

[shared-pod.md](shared-pod.md), [long-jobs-with-agents.md](long-jobs-with-agents.md),
[buckets-and-cost.md](buckets-and-cost.md), [../checklists/pre-launch.md](../checklists/pre-launch.md).
