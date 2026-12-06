# incidents/ops-pod-infra/

Scope: shared-pod co-tenants, queued resources and capacity, spot vs on-demand, SSH and host keys, boot disks,
host RAM guards (user.slice, earlyoom), maintenance reboots and recreation, buckets, backup sync and egress cost,
firewall/ports, watchers and credentials, CI runners on the pod, process kills, Windows controller quirks.

One file per incident (`<NNN>-<slug>.md`, template `../../templates/incident.md`); duplicates across projects are
merged into one entry that lists every occurrence. Search: `grep -l "symptom:ssh-unreachable" *.md`.
Seed sources: `ergo-private/notes/playbook-src/*.md`, `notes/k6-ops.md`, [private notes: shared-pod infra],
`notes/u5-pod-inventory.md` (all mined 2026-12-02).

| id | title | symptom tags | rule |
|---|---|---|---|
| [001](001-host-ram-runaway-freezes-worker.md) | One v4 worker stops answering SSH after a checkpoint load fills its host RAM | ssh-unreachable, oom-host | Budget checkpoint bytes per host against host RAM; OOM hardening on every worker before loading. |
| [002](002-maintenance-event-restarts-whole-slice.md) | simulate-maintenance-event on one worker took all 8 workers dark | ssh-unreachable, data-loss | There is no per-worker reboot on a TPU slice; never run maintenance/restart commands on the shared pod. |
| [003](003-full-boot-disk-ssh-key-refused.md) | "Server refused our key" on every worker: boot disk full | ssh-unreachable | A refused key for a brand-new username means disk full; guard root disk and cap `/tmp/tpu_logs`. |
| [004](004-root-disk-filled-by-dumps-and-logs.md) | Root disks fill with dumps, logs and caches; failures look like model bugs | crash, silent-failure | Give dumps a disk budget, preflight free space on every host, tag disk-hit runs INFRA. |
| [005](005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md) | Unannounced maintenance reboot kills tmux, mounts and /dev/shm | data-loss, silent-failure | On-demand pods reboot without warning: everything must rebuild from disk/GCS by one command; check boot_id. |
| [006](006-rsync-delete-from-empty-source.md) | rsync --delete from an empty source nearly wipes the bucket backup | data-loss | Delete-syncs fail closed on empty/small sources and write via the API, never a FUSE mount. |
| [007](007-backup-sync-silently-not-running.md) | Bucket backup never ran or stopped for weeks | silent-failure, data-loss | A backup without a freshness check is not a backup; list it after setup; push git after every job. |
| [008](008-bucket-restore-clobbers-git-checkout.md) | Restore from bucket mirror reverted pushed work and broke the env | silent-failure, wrong-output | A bucket snapshot never overwrites a git checkout; re-cut env tarballs after every pin change. |
| [009](009-pod-recreation-wipes-host-state.md) | Pod recreated: disks, envs, caches, IPs, host keys, tags lost | data-loss, ssh-unreachable | Keep a scripted recreation checklist; only git and same-region GCS survive. |
| [010](010-inter-host-ports-blocked-by-firewall.md) | Ray/custom inter-host ports silently blocked by the VPC firewall | hang, silent-failure | Use only ssh + 8470/8471/8474/8476 plus one service port between hosts; verify ports with a real connect. |
| [011](011-cross-region-egress-cost.md) | US spot VMs pulled models from an EU bucket (tens of dollars/day) | cost-spike | One bucket per region; fetch code refuses cross-region reads. |
| [012](012-model-bucket-deleted.md) | Model bucket prefix deleted; checkpoints re-identified months later | data-loss | Keep a git manifest of model ids, revisions and sizes/hashes. |
| [013](013-gcsfuse-listing-wedges-shell.md) | du/find/ls -R over a gcsfuse mount hangs the shell | hang | Never walk a FUSE mount or list big prefixes; exact paths, API, Monitoring for sizes. |
| [014](014-large-spot-slices-never-land.md) | 32+ chip spot slices never landed (0/746) | no-capacity | On spot ask for the smallest slice that fits (v6e-8, v5litepod-16). |
| [015](015-spot-zone-churn-and-capacity-absent.md) | Zones that land but preempt in minutes; on-demand v6e refused | no-capacity | Rank zones by measured mean pod life, never on 2 samples; any instance must resume any job. |
| [016](016-spot-preemption-loses-work-and-env.md) | Spot preemption loses work, half-restores env, splits paired runs | data-loss, crash | Spot VMs are disposable: idempotent jobs, push after each, pairs inside one job. |
| [017](017-terminal-qrs-hold-quota-watcher-death.md) | Dead QRs hold zone quota while the watcher died silently | quota, silent-failure | Reap every terminal/stuck QR state on a fresh read, no action on UNKNOWN, watch the watcher. |
| [018](018-credential-expiry-and-sa-role-gaps.md) | Unattended loop froze on expired creds, then on a hidden IAM gap | silent-failure | Unattended loops use a least-role service account and log the raw CLI error. |
| [019](019-proxy-mimics-credential-failure.md) | Every gcloud call failed for every identity: a local proxy | silent-failure | Identical failure for every identity means network path first, credentials second. |
| [020](020-gcloud-ssh-plink-hangs-multihost.md) | gcloud tpu-vm ssh from Windows hangs on multi-host slices | hang | Plain SSH aliases with pinned host keys; gcloud ssh only to propagate keys. |
| [021](021-create-command-traps.md) | Create commands fail on alpha track / --subnetwork | crash | Keep one verified create command per zone/type in the repo and copy it. |
| [022](022-data-disk-hot-attach-fails.md) | A data disk cannot be hot-attached to a running TPU VM | crash | Size disks at create time; never plan on attaching storage to a live TPU VM. |
| [024](024-pkill-pattern-kills-own-shell.md) | pkill -f / pattern reapers killed the agent's shell or a live engine | crash, silent-failure | Kill only recorded PIDs (with start time) you launched; never `pkill -f`. |
| [025](025-shared-pod-co-tenants-hold-chips-and-ram.md) | Co-tenants hold chips, RAM and hosts; launches fail or touch others' hardware | chip-held, crash, slow | Prove "free" per host right before launch; launchers refuse topologies reaching hosts you do not own. |
| [026](026-removeipc-wipes-dev-shm.md) | logind RemoveIPC deleted /dev/shm data when the last session ended | data-loss, ssh-unreachable | Enable linger (or keep a session) before using /dev/shm; keep tmpfs state rebuildable. |
| [027](027-host-global-state-misattributed.md) | Host-global OOM counter / libtpu lockfile caused false kills and failed starts | silent-failure, chip-held | Attribute host-global counters per process; include the lockfile holder in idle checks. |
| [028](028-shared-host-load-distorts-step-time.md) | Step times on shared hosts uninterpretable (5.4x under load) | slow | Record host load with every timing; repeat on an idle host before claiming a speedup. |
| [029](029-windows-controller-limits.md) | Windows controller drops pod work: tunnels, sockets, shells, truncation | silent-failure, hang | Keep long-lived loops and state on the pod or in files; PC-side processes are disposable. |
| [030](030-cpu-test-suite-on-pod-hosts-oom-blocked-launches.md) | CPU test suites on pod hosts ~10x faster, but 5 concurrent -n 48 runs took 270 GB, OOM-killed xdist workers, launch preflight refused launches | oom-host, silent-failure | One run per host (flock), not rank 0 / oracle host, `systemd-run --user --scope` MemoryMax leaving the preflight floor, -n <= 24, node_down > 0 = invalid. |
| [031](031-leftover-oracle-shards-in-shm-trip-ram-watchdog.md) | CPU-oracle shards exited 75: old shard dirs in /dev/shm pushed MemAvailable under the watchdog floor | oom-host, silent-failure | Delete a job's /dev/shm files as a step of the job; waiters resume on exit 75, never merge partials. |

Related pages: `../../ops/shared-pod.md`, `../../ops/buckets-and-cost.md`, `../../ops/launch-and-recovery.md`,
`../../ops/long-jobs-with-agents.md`, `../../AGENTS.md` hard rules.
