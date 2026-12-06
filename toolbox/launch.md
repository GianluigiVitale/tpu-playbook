# toolbox / launch

These tools start work on the TPU hosts. Some launch multi-host jobs on 8 hosts, some stage a pinned source tree, some
run remote helpers or set up the environment for a single chip. Repo keys and refs are listed in
[README.md](README.md). Read [../ops/launch-and-recovery.md](../ops/launch-and-recovery.md) as well.

Every launcher that survived on this pod has the same features:

- A **refusal exit code** that is not counted as an attempt.
- At most **one launch per host boot**.
- **Exact tmux targets**.
- A **pinned, staged tree**, never the live checkout.
- An **explicit coordinator address and `process_id`**.
- **No kill path to foreign processes.**

---

## TOOL-glm-executor: GLM multi-host executor (rank-0 controller, 8 hosts)

- **What**: The controller runs on w0 with `JAX_PLATFORMS=cpu` and never opens a TPU. It works in this order:
  - It discovers the ssh lines with `gcloud ... --worker=all --dry-run` and runs them with `BatchMode`, timeouts and
    `StrictHostKeyChecking=yes`.
  - It stages `git archive <pin>` as a tar bundle, so edits to the checkout mid-run change nothing.
  - It takes a `flock` workload lock.
  - It runs a CPU preflight on all 8 hosts. The 8 environment reports must be identical.
  - `start_worker` writes `pid`, `boot_id` and `start_ticks`, then calls `execv` on the worker with an explicit
    `--coordinator-address <w0>:8476` and `process_id`.
  - Remote helpers are stdlib-only Python texts, each sent as `python3 -c <text> <json>`.
- **Path**: GLM `glm_tpu/executor/{multihost_executor,fleet,staging,launch_policy,jobs,pack_job}.py` and
  `glm_tpu/executor/remote/{idle_probe,stage_bundle,start_worker,fetch,cleanup}.py`, `glm_tpu/worker/tpu_worker.py`,
  `glm_tpu/distributed/{parallel_state,topology,topology_capture}.py` @ `main 005cd6b3`.
- **Maturity**: production. It is the launcher of the released GLM v1.0.x on the same v4-64.
- **Caveats**:
  - It was hardened for a paper and is heavy. The essential part is small: ssh fan-out from rank 0, git-archive
    staging, CPU preflight, explicit distributed init, per-host logs, and cleanup by authenticated PID.
  - The rank comes from the hostname `-w-(\d+)$`, not from `jax.process_index()`. On this pod, w0 reported process
    index 3 [measured 2026-12-02, `notes/m1-collectives-measured.md`].
  - `MAX_COMMAND_BYTES` is 96 KiB.
  - The jax version is pinned to 0.10.1.
- **Incidents**:
  - glm #29: the TPU worker index is not the JAX process index.
  - glm #31: remote command strings passed `bash -n` but failed on launch.
  - glm #7: fixes were "tested" on stale worker code.
  - glm #40: logind `RemoveIPC`.
- **Evidence**: `ergo-private/notes/u1-glm-tpu-methodology.md` §3; `notes/METHODOLOGY.md` §3 rows 27-28.

## TOOL-glm-autorun: Windows-driven 8-host remote job launcher

- **What**: The Windows controller ships the helper as **gzip+base64 inside the ssh command line** (about 5.7 KB [reported, k6]; 5.2 KB
  for the 2026-12-02 working-tree version [measured]),
  because Git-MSYS `ssh.exe` truncates commands near 8 KB. Its main mechanisms:
  - **One launch per boot**: it writes a `launched-<boot_id>` marker before tmux starts.
  - **Exact tmux targets**: it uses `=name` targets.
  - **Dirty workdirs**: a dirty workdir is moved aside as `repo.dirty-<UTC>`, never deleted.
  - **Job spec**: the spec defines `done_marker`. `refused_exit 2` means "refused before any run", which is not an
    attempt and is capped at 3. Causes are a busy run lock, `/dev/accel*` in use, a held libtpu lockfile, or a dirty
    tree.
  - **Evidence handshake**: the pod writes `summary-rN.copied` only after the controller's sha256 matches.
  - **Timeouts**: every remote call has a whole-call timeout, and the local process tree is killed with `taskkill /T`.
  - **No kill path to the pod**, asserted by tests.
- **Path**: SPOT [private notes: spot-automation] (with tests).
- **Maturity**: production for GLM spot routes from August to October 2026. METHODOLOGY §3 #10 names it as the template
  for the Ergo 8-host launcher.
- **Caveats**:
  - Routes and targets come from a targets file, which lists spot projects. Re-target before use.
  - It must never be pointed at `YOUR_TPU_NAME` without the owner.
  - Every remote tmux or git call must read `/dev/null` on stdin.
- **Incidents**:
  - ops-infra #15: `gcloud ... tpu-vm ssh` hangs on multi-host slices from Windows.
  - glm #31.
  - ops-infra #36: an adversarial review of resume scripts found fail-open bugs.
- **Evidence**: `notes/k6-ops.md` §1(d); `notes/playbook-src/ops-infra.md` "Tooling inventory".

## TOOL-guarded-go: 30-line guarded single-host launcher (template)

- **What**: A detached, bounded verifier run. It refuses with `exit 2` in these cases:
  - the `flock` run lock is busy;
  - a lock file is present;
  - any holder of `/dev/accel*`, `/dev/vfio/*` or `/tmp/libtpu_lockfile` exists;
  - the repo is dirty, or HEAD is not the pinned sha;
  - the host-env check fails.

  It writes an owner line to the lock and removes it only if the pid matches. It runs every arm under
  `setsid --wait timeout --kill-after=60`, re-checks the device holders after each arm, and appends
  `START/rc/DONE` lines to `progress.txt`.
- **Path**: W20 [private notes: glm-5.x] (the companion files `indep.py`, `vrun.py`, `mktrees.py` and `locfree_v.py` are in the same
  directory).
- **Maturity**: research. It was used for one verifier campaign on a v5e 2x2 host. It is the cleanest short pattern
  to copy.
- **Caveats**: Paths, pinned sha and env script are hard-coded to the Lowerprint study.
- **Incidents**: mxu #22 (background agents contended for the single TPU); ops-infra #41 (agent long-job blindness).
- **Evidence**: `notes/METHODOLOGY.md` §3 #9; the file itself.

## TOOL-q27-serve: Qwen3.8-27B per-host launcher, fleet and remote helper

- **What**: `serve_v4.sh` does the following:
  - It puts the venv in `/dev/shm/q38`, using uv copy mode, never hardlinks.
  - It syncs weights and applies the overlay patcher.
  - It keys the compile cache by a hash of the config and env.
  - It offers `PROFILE=throughput|latency`.
  - It takes a per-port lock.
  - It has an MTP guard, a `PROFDIR` hook and `WEIGHTS_DIR`.

  `fleet.sh` runs one replica per host plus the router, and stops by PID and cmdline. `remote.sh` runs on worker N.
  `bisect_run.sh` bisects configs. `v4_probe_vllm.sh` is the first-light probe.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production. It shipped a 7-replica fleet that reached 12,921 tok/s at concurrency 448 [reported,
  `notes/playbook-src/qwen.md` header].
- **Caveats**:
  - It is pinned to vllm-tpu 0.30.0.
  - It runs one independent replica per v4-8 host. It does not shard a model across hosts.
  - Patching an installed package in place once poisoned the uv cache through hardlinks.
- **Incidents**:
  - qwen B11: in-place patching poisoned the uv cache.
  - qwen B12: the compile cache key leaked log lines.
  - qwen B16: `setsid ... &; $!` is not the router PID.
  - qwen B17: shared-pod hazards.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory"; `notes/h2-moe-qwen.md` §1.3.

## TOOL-v41-lane-launchers: DSV4.1 per-host lane launchers (one-host slices over DCN)

- **What**: `launch6.sh`, `ship.sh`, `run_host.sh`, `collect.sh`, `wait6.sh`, `kill6.sh` and `status6.sh` drive 6
  one-host slices.
  - The launch refuses forbidden IPs.
  - `run_host.sh` exits 3 if `TPU_PROCESS_BOUNDS` differs from the expected value.
  - Every script starts with `unset LD_PRELOAD`.
  - Every log starts with a header `# <date> host=... commit=<rev>+dirty<n>`, followed by the env and MemAvailable,
    and ends with `# EXIT <rc>`.
  - `launch` first kills a stale group of the same name. It kills only its own group, never by pattern.

  The fork has serving variants of the same scripts.
- **Path**: FORK [private notes: tpu-inference fork].
- **Maturity**: production for the V4.1 P0..P4 lanes (about 2 days).
- **Caveats**:
  - It is a vLLM/tpu-inference path: 24 chips as 6 one-host slices over DCN, with a DCN latency floor.
  - Host lists are hard-coded to w0-w5.
- **Incidents**:
  - deepseek #32: `TPU_PROCESS_BOUNDS=1,2,3` probed ICI links to hosts outside the allowed set.
  - deepseek #42: DCN latency floor.
  - deepseek #44: `pkill -f` killed the agent's own ssh shell.
- **Evidence**: `notes/k3-deepseek.md` §4 "Fleet ops".

## TOOL-spmd-executor: Ray-free SPMD multi-host executor for vLLM/tpu-inference

- **What**: A multi-host executor that needs no Ray cluster, enabled with `TPU_MULTIHOST_BACKEND=spmd`. It was built on
  2026-10-26 because the pod firewall passes only tcp 8470/8471/8474/8476 plus one service port. Rank 0 broadcasts worker calls through
  the JAX coordination-service KV store (ports 8474/8471), so no firewall change was needed.
- **Path**: FORK [private notes: tpu-inference fork] (184 lines).
- **Maturity**: production for DSV4.1 serving on 6 hosts. It carries known audit findings.
- **Caveats**: Read the audit findings before reusing it (MOE [private notes: deepseek-v4-port],
  items 2, 10, 11):
  - There is no flow control. A follower more than 256 messages behind hangs the server silently.
  - Host-local exceptions are not propagated. Peers SIGABRT after the 300 s barrier.
  - `send` bumps the sequence number before the set.

  Use `VLLM_WORKER_MULTIPROC_METHOD=spawn` and re-apply monkeypatches in the child.
- **Incidents**: deepseek #33 (Ray ports blocked, Ray-free executor built); deepseek #34 (EngineCore fork after
  OpenMP threads); deepseek #12 (env vars never reached the Ray workers).
- **Evidence**: `notes/playbook-src/deepseek.md` incidents 33-34.

## TOOL-dsv4-launch32: DSV4 32-chip Ray launcher and worker provisioning

- **What**: `launch_32chip.sh` starts a Ray cluster with the `DSV4_*` env baked into every raylet.
  `provision_worker.sh` provisions the 8 workers. `build_vllm_lkg.sh` builds vLLM at the LKG as an editable install with
  `--no-deps`.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production (DSV4-Flash, June-July 2026).
- **Caveats**:
  - Ray needs ports that the current pod firewall blocks (deepseek #33).
  - Never install `requirements/tpu.txt`: it clobbers the editable fork.
- **Incidents**: deepseek #12; deepseek #33.
- **Evidence**: `notes/k3-deepseek.md` §4 "DSV4 ops".

## TOOL-glm-vllm-launch: GLM vLLM-era 32-chip launch scripts (historical)

- **What**: `launch_glm_32chip.sh` has a stop phase that uses `sudo pkill` and a lockfile. `sync_workers.sh` syncs
  worker code. `validate_ray_network.sh` checks the Ray network.
- **Path**: GLM `scripts/{launch_glm_32chip,sync_workers,validate_ray_network}.sh` @ `05981732^`.
- **Maturity**: production in July 2026. Now historical, superseded by TOOL-glm-executor.
- **Caveats**:
  - `pkill` by pattern is dangerous on a shared pod.
  - A launcher default once caused a silent 2-10x decode regression.
- **Incidents**: glm #18 (launcher default caused the decode regression); glm #7; glm #16 (pod recreated and the Ray
  firewall rule orphaned).
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-xprof-dispatch: pinned-commit remote dispatcher with env scrub

- **What**:
  - It ships `git archive <sha>` to `~/xprof-src/<sha>/` with a `.complete` marker and refuses dirty trees.
  - It re-checks zone, accelerator and user before every ssh write.
  - It refuses when a `glm*` tmux session exists or a GLM autorun job routed to the host is unfinished.
  - It starts under `env -i` in tmux.
  - `xprof_pod.sh` step 0 unsets `XLA_FLAGS`, `LIBTPU_INIT_ARGS`, `JAX_COMPILATION_CACHE_DIR`, `TPU_*`, `PYTHONPATH`
    and `VIRTUAL_ENV`, and records `HF_*_OFFLINE=1`.
  - `XPROF_DRY_RUN=1` runs in plan mode.
- **Path**: SD [private notes: mxu-numerics], test
  `tests/test_xprof_dispatch.sh` @ `main c9336302`.
- **Maturity**: production. The test has 333 checks, including refusal of the protected on-demand v4 pod's host alias and TPU name
  [reported, `notes/k5-mxu.md` §4].
- **Caveats**: It was written for spot v5e/v6e profiling routes.
- **Incidents**: mxu #22; ops-infra #17 (system Python resolves a broken legacy vllm-tpu).
- **Evidence**: `notes/k5-mxu.md` §4; `notes/METHODOLOGY.md` §3 #12.

## TOOL-tpu-ps1: changed-file push and remote run (Windows)

- **What**: A PowerShell script (`<script> <route> "<cmd>"`) copies the changed files by tar-over-ssh, using
  `git ls-files -co --exclude-standard` and the manifest of the previous push, so local deletions propagate. It then
  runs the command. About 1 MB and 165 files per push; about 1 s of overhead.
- **Path**: SPOT [private notes: spot-automation].
- **Maturity**: production (spot pipeline).
- **Caveats**: Routes are spot instances, not the v4-64.
- **Evidence**: `notes/k6-ops.md` §1(d); `notes/k3-deepseek.md` §4.

## TOOL-single-chip-env: single-chip / single-host v4 env recipes

- **What**: These recipes set the `TPU_*` bounds so that one process can use 1 chip, or 4 chips as one host, of a
  multi-host v4 slice without joining the slice.
  - The CT version gives each chip its own process port (`8476+chip`) and mesh controller port.
  - The Q27 version uses `TPU_PROCESS_BOUNDS=1,1,1` and `TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1`.
- **Path**: CT [private notes: co-tenant project]; Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production (single-chip harnesses; Q27 kernel micro-tests).
- **Caveats**:
  - Without these vars, plain `jax.devices()` on one host of the slice hangs or raises `DEADLINE_EXCEEDED`.
  - Single-host mode changes the device model.
- **Incidents**: qwen B1 ("Worker failed to join a slice", 15 min hang); mxu #8; ops-infra #6; ops-infra #40;
  deepseek #7.
- **Evidence**: `notes/METHODOLOGY.md` §3 #15.

## TOOL-mh-smoke: multi-host init and toolchain smoke tests

- **What**: `mh_test.py` runs a 32-chip multi-host init plus an ICI all-reduce check. `toolchain_smoke.py` runs a
  single-host sharded matmul.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production (stable).
- **Caveats**: Coordinator auto-detection failed on this pod with `RegisterTask DEADLINE_EXCEEDED`. Pass
  `coordinator_address`, `num_processes` and `process_id` explicitly [measured 2026-12-02, `notes/m1-collectives-measured.md`].
- **Evidence**: `notes/playbook-src/deepseek.md` "Tooling inventory".

## TOOL-study-a-multihost: Ray multi-host bring-up for v5e serving

- **What**: Scripts that bring up Ray on the workers, set the single-host env, build the environment and bootstrap
  the workers.
- **Path**: DS [private notes: study-a].
- **Maturity**: production (v5e matrix serving, 2 papers).
- **Caveats**: It is for v5e vLLM. vLLM does not run on v4 (mxu #7, ops-infra #40).
- **Evidence**: `notes/playbook-src/ops-infra.md` "Tooling inventory".

## TOOL-ergo-launcher: Ergo controller-side launcher (production)

- **What**: The launcher has these subcommands:
  - `preflight` runs `remote/preflight.py`, a stdlib-only JSON report of versions, `sudo -n fuser /dev/accel*`,
    `/dev/shm` free space, linger, clock and coordinator reachability.
  - `stage` copies `git archive` to `/dev/shm/ergo/src/<sha12>`, sha256-checked.
  - `start` starts tmux `ergo-<run_id>`. It refuses with exit 4 if `/dev/accel*` is busy, exit 3 if the session
    exists, and exit 5 if the staged source does not match.
  - `stop` kills recorded PIDs only.
  - `status` and `logs --tail` report on the run.

  It imports no JAX.
- **Path**: ERGO `ergo_tpu/launcher/{hosts,launch,stage}.py`, `ergo_tpu/launcher/remote/preflight.py`, `ergo_tpu/cli.py`,
  `tests/launcher/test_launcher.py`.
- **Maturity**: used on the pod (2026-12-03/05: every Ergo pod run, e.g. L3, W4, perf1; `ergo stop` clean, chips
  verified free on 8 hosts).
- **Caveats**: The design follows TOOL-glm-executor and TOOL-glm-autorun (DESIGN §8). Check
  `ergo-tpu-v4-64/docs/DESIGN.md` before you rely on it.
- **Evidence**: module docstrings; `notes/METHODOLOGY.md` §3 #10.
