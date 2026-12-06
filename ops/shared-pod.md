# Working on a shared multi-host slice: co-tenants, guards, etiquette

Last updated 2026-12-04. Hard rules are in [../AGENTS.md](../AGENTS.md#hard-rules). This page explains what else may run
on a shared v4-64 slice, which guards can act on your processes, and how to check before you launch. Path keys: `notes/`
= `ergo-private/notes/` (the Ergo port's working notes; not public, see [../README.md](../README.md#evidence-pointers)).

The slice in this record was on-demand and shared by several projects plus CI runners. **Agree chip-time windows with
the slice owner and the other tenants.** "The chips look idle" is not a grant.

## 1. Kinds of co-tenants seen (and why they matter)

| Kind of tenant | What it can hold | How to tell it is active |
|---|---|---|
| Another project's single-chip training harness (torch_xla in its own venv) | when active: every free chip on its hosts (up to 4 per host), per-run host RAM up to ~140 GiB, tens of GB of `/dev/shm` | its queue / STOP files, its tmux sessions, `fuser /dev/accel*` |
| Another project's CPU-heavy services | 70-90 GB RSS per process on some hosts; sometimes all 4 chips of one or two hosts; tens of GB of models in `/dev/shm` | `ps`, `fuser /dev/accel*` |
| Janitors of other projects (periodic disk cleanup of their own checkpoints) | disk I/O; they must never touch your directories | `tmux ls`, cron |
| CI runners of other projects (rootless containers) | CPU, RAM, disk only; no `/dev/accel` access | `ps`, guard logs |
| A single-host job queue on one or two hosts (per-core experiments) | the chips of those hosts while a queue job runs | its `flock` lock file is held |
| Controller-side automation of other projects (watchers that launch on boot) | can start a job once per boot **without a TPU-busy check** | its state files on the controller |
| Cloud guest agents (health agent, guest agent, runtime monitor) | one OOM-looping health agent wrote ~0.7 GB/h of kernel log and took a root disk down to 6 GB; an rsyslog rate limit fixed it | `journalctl` |

Consequences: other tenants' processes share host RAM, `/dev/shm`, the root disk and sometimes the chips. A tenant that
can "take any free chip automatically" turns a 32-chip job into a race: **settle chip time before any full-slice job**.

## 2. Guards that act on your processes

| Guard (generic behaviour) | What it does | Consequence for you |
|---|---|---|
| Login-session memory cap (a host OOM-guard script) | every login session (ssh, tmux, sudo from them) runs in `user.slice` with `MemoryMax` = 387,003,920,384 B (~90 % RAM); persistent journal | **your `/dev/shm` files count against the cap** together with every process of your user (co-tenants may run as the same user) |
| `earlyoom -m 4,2 --prefer ^(python\|pt_main_thread\|vllm\|ray::\|jupyter)` | kills the largest preferred process when MemAvailable < 4 % | your JAX worker is the **preferred** victim; peers then hang until the init/collective timeout |
| CI guard (root) | may SIGKILL CI runner cgroups when free root disk or MemAvailable drops below a floor; does not kill ML jobs | keep a generous MemAvailable and disk floor so you do not trigger it (harmless to you, rude to the others) |
| Other projects' disk janitors | delete their own finished checkpoints | must not touch `/dev/shm/<your-project>` or `~/<your-project>` |
| Bucket guard on the controller | only `gs://YOUR_BUCKET`, no recursive listings | see [buckets-and-cost.md](buckets-and-cost.md) |
| Safe-target guard in watchers (`Assert-SafeTarget` pattern) | refuses any create/delete in YOUR_ZONE, `YOUR_TPU_NAME*`, `*v4-64*` | copy this pattern into your own launchers |

Memory/disk floors that worked: host RAM including `/dev/shm` < 90 %, root disk floor 10 GB. V4.1 used ">= 40 GB
MemAvailable always, lowest MemAvailable in every log header" (`notes/k3-deepseek.md` L307). A queue gate of "refuse if
MemAvailable < 120 GB on any host" worked for V4.1 (`notes/LESSONS.md` §3.15).

## 3. Etiquette (what not to do, and why)

- **Never restart anything**: no docker/systemctl/daemon/host restart, nothing with sudo that restarts a system process;
  an OOM-looping cloud agent stays as is. If something gets restarted, the whole slice can restart and the chips can be
  lost. There is no per-worker reboot on a TPU slice (`notes/playbook-src/ops-infra.md` incident 7).
- Never touch other projects' processes, tmux sessions, venvs (a torch_xla venv may be irreplaceable once PyTorch/XLA
  wheels are archived), files or caches. A home directory may also hold another project's checkout: do not write into
  `~` top level.
- Work under your own root: `/dev/shm/<project>` for runtime, `~/<project>` only if small. Root disks were 76-100 % full.
- One TPU process per host at a time (flock), 15 s release gap between TPU processes; check holders right before launch
  (long-lived controllers of other projects could in principle dispatch) (flock + 15 s gap: `notes/LESSONS.md` §7.4).
- `rc=-6 open(/dev/accel3): Operation not permitted` within 5-20 s = **chip held by someone else**, not a code bug
  (runs of another project were burned on this).
- When you hold the chips, a co-tenant harness that claims only free chips waits: the race is in the gap between your
  preflight and your launch. Keep it short.
- No custom inter-host ports: use only the ports already open (ssh and the TPU runtime ports such as 8471 and 8474).
- Agents in parallel workflows never import JAX on a pod host or touch a TPU: exactly one owner process per job
  (`notes/playbook-src/ops-infra.md` incident 22; `notes/playbook-src/glm.md` incident 43). Every non-TPU Python on a pod
  host sets `JAX_PLATFORMS=cpu` before import.
- Host-global counters (OOM kills, load average, lockfiles) are shared state: attribute per process
  (`notes/playbook-src/glm.md` incident 41). Step times on shared hosts are not interpretable without the 1-min loadavg of
  all 8 hosts (one pristine under load was 5.4x slower) (`notes/k2-glm-research.md` L160-163).
- CPU test suites on pod hosts (much faster than a workstation) must not starve the pod: one run per host (flock for the
  whole run), never on rank 0 (w0, launch gate) or the CPU-oracle host (w6), each run in `systemd-run --user --scope
  -p MemoryMax=<min(140G, MemAvailable-130G)> -p MemorySwapMax=0` (tmpfs basetemp is charged too), `-n <= 24`, and a
  run with `node down` > 0 is invalid. Five uncapped `-n 48` runs on w5 took 270 GB and the launch preflight
  (>= 120 GB MemAvailable on every host) refused launches
  ([ops-030](../incidents/ops-pod-infra/030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md)).
- Ask before reclaiming space anywhere (even stale `/tmp/pip-unpack-*`) and before storing > 50 GB or > 10k objects.
- Ask for chip-time windows with pilot-measured chip-hours: unpiloted plans on this pod were 1.6-2.8x too low
  (`notes/LESSONS.md` §8.73).

## 4. Busy check before any TPU use (copy and adapt)

Run on all 8, record the output in the run receipt, abort on anything unexpected:

```sh
sudo -n fuser -v /dev/accel* /dev/vfio/* /tmp/libtpu_lockfile 2>&1 | tail -n 20   # must be empty
tmux ls 2>/dev/null                                                                # note co-tenant sessions
ls <cotenant-queue-dir>/STOP 2>/dev/null                                           # adapt: other tenants' stop/queue files
flock -n <cotenant-queue-lock> true || echo "queue lock held"                      # adapt: other tenants' locks
pgrep -af '<other tenants job patterns>' | head
cat /proc/sys/kernel/random/boot_id; free -g | head -2; df -h / /dev/shm | tail -n 2
systemctl show user.slice -p MemoryCurrent -p MemoryMax
```

Also check, on the controller, that no other project's watcher is armed to launch on your slice. A missing
`/tmp/libtpu_lockfile` is **not** proof of idle (workers delete it on exit while an unlinked inode can still be held)
(`notes/k1-glm-main.md` L336). Template: [private notes: glm-5.x] (30-line guarded launcher,
[../toolbox/launch.md](../toolbox/launch.md)).

## 5. One-command status of the whole pod

Keep a read-only script that prints tmux + RAM + shm + memcg of w0-w7 in one go, short (<= 20 lines per host). Run it
before and after every job.

## Related

[../hardware/v4-64-pod.md](../hardware/v4-64-pod.md), [launch-and-recovery.md](launch-and-recovery.md),
[buckets-and-cost.md](buckets-and-cost.md), [long-jobs-with-agents.md](long-jobs-with-agents.md).
