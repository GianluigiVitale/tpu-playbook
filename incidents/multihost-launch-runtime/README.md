# incidents/multihost-launch-runtime/

Scope: multi-host JAX init (coordinator, DEADLINE_EXCEEDED, process_index vs worker number), launch fan-out, stale
code/env on hosts, Ray failures, multi-host halts ("different launch id"), votes/consensus, inter-host ports and
firewall, chip held (`rc=-6 open(/dev/accel*)`), orphan processes, teardown hangs, single-host env pin on a slice.

One file per incident, `<NNN>-<slug>.md`, template [../../templates/incident.md](../../templates/incident.md).
Duplicates across projects are merged: one entry lists every occurrence. Mined 2026-12-02 from
`ergo-private/notes/playbook-src/*.md`, the k*/h*/u*/m1 dossiers, LESSONS.md and METHODOLOGY.md, with key shas
re-checked in the original repos.

| id | title | symptom tags | one-line rule |
|---|---|---|---|
| [001](001-single-host-on-slice-init-hang.md) | One host of a multi-host slice hangs at TPU init (DEADLINE_EXCEEDED, "Worker failed to join a slice") | hang, deadline-exceeded | Launch on every host or export the single-host pin before importing jax; assert local == global device count; record the pin. |
| [002](002-distributed-init-needs-explicit-args.md) | No-argument `jax.distributed.initialize()` hangs or fails RegisterTask DEADLINE_EXCEEDED | hang, deadline-exceeded | Pass coordinator `<w0>:8476`, `num_processes`, `process_id` explicitly; TCP-check all hosts + coordinator port first. |
| [003](003-worker-number-is-not-process-index.md) | TPU-VM worker number is not `jax.process_index()` | wrong-output | Read process/device ownership from JAX at runtime and pin it; never place data by hostname. |
| [004](004-stale-code-or-env-on-some-hosts.md) | Some hosts ran old code or a different env; fixes "tested" on stale workers | wrong-output, silent-failure | Read back code hash + effective-env fingerprint from every host and refuse on mismatch. |
| [006](006-forced-remat-launch-group-desync.md) | Multi-host core halt from an involuntary SPMD full rematerialization of the logits | crash | Fail on "Involuntary full rematerialization"; pin logits/sampler out_shardings. |
| [007](007-host-local-failure-not-propagated.md) | A failure on one host is invisible to peers; 300 s barrier then SIGABRT (EXIT 134) | hang, crash, silent-failure | Abort key in coordinator KV + `os._exit`, rank-0 abort watcher, per-follower acks, cross-host MIN of budgets. |
| [008](008-one-host-missing-file-looks-like-tpu-wedge.md) | A file aged out of /tmp on some hosts; survivors' TPU init timed out ("SliceBuilder wedge") | hang, crash | When survivors time out, find the host that died first; no run inputs in /tmp; checksum inputs per host. |
| [009](009-crash-leaves-stale-processes-next-init-fails.md) | After a crash, warm reuse times out (ActorUnavailableError, 1800 s placement group, stale SliceBuilder) | hang, chip-held, crash | After any crash: verified-clean stop on every host, then full relaunch; never reuse a crashed cluster/process. |
| [010](010-engine-teardown-hang-holds-tpu.md) | vLLM-TPU process does not release the TPU at exit (teardown hang; "Engine core initialization failed") | hang, chip-held, crash | Atomic outputs, explicit engine shutdown + `os._exit(0)`; one TPU process per host under a lock, wait for release. |
| [011](011-orphaned-process-holds-chip-after-stop.md) | Our own leaked/orphaned process kept holding a chip after "cleanup" (1.5 days) | chip-held | Own session/process group + PDEATHSIG + job tag; privileged per-host sweep of `/dev/accel*` holders after stop. |
| [012](012-chip-held-by-another-process.md) | Job dies at start: `rc=-6 open(/dev/accel*)` / backend init failure, chip or libtpu lock held by another process | chip-held, crash | Check device holders AND libtpu lockfile holder on every host before launch; `JAX_PLATFORMS=cpu` for non-TPU tools. |
| [013](013-unscoped-kill-hit-wrong-process.md) | Pattern-based kills killed a live engine or the agent's own shell | crash, data-loss | Kill only recorded PID/PGID after cmdline/start-time check; never `pkill -f`. |
| [014](014-ray-workers-miss-custom-env.md) | Custom env flags never reached the Ray workers | silent-failure, wrong-output | Launcher must place custom env in the worker (raylet) env; log effective values per worker. |
| [016](016-subslice-process-bounds-ici-fault.md) | `TPU_PROCESS_BOUNDS` for a 6-host sub-slice probed ICI links to hosts we do not own | crash | A host subset cannot form an ICI mesh: use DCN multi-slice; launchers refuse forbidden topologies. |
| [018](018-remote-command-strings-fail-at-launch.md) | Remote-launch command strings passed `bash -n` but failed on the workers | crash | Lint the generated remote command, not the generator. |
| [020](020-interleaved-worker-all-output-misattributed-hosts.md) | Crash triage over `gcloud --worker=all` interleaved 8 streams and blamed the wrong host | wrong-output | Fetch each host's logs into its own file with per-line host tags. |
| [021](021-collect-into-repo-dirtied-tree-blocked-launches.md) | `collect` wrote results into the repo; untracked files made the clean-tree launch guard refuse ~20 retries | silent-failure, cost-spike | Write run output outside the fingerprinted tree; never retry a guard refusal. |

Search: `grep -rl "symptom:chip-held" .`, `grep -rn "different launch id\|DEADLINE_EXCEEDED\|rc=-6" .`

Out of scope here (filed by root-cause layer elsewhere): kernel OOB core halt blamed on host binary skew (glm-tpu
`5af5f256`, tpu-inference fork commit, kernels), GDN DMA race halt (Qwen3.8-27B, kernels), host-RAM freeze of one worker and
maintenance-event slice restart (ops-pod-infra), `gcloud tpu-vm ssh` hang on multi-host from Windows (ops-pod-infra),
EngineCore fork/OpenMP deadlock and mesh-of-1 TP default (serving-api-engine), parallel agents racing on hosts
(process-agents-evaluation; its stale-code part is in 004).
