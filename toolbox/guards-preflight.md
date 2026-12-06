# toolbox / guards and preflight

These tools refuse unsafe actions before they happen. They cover wrong targets and wrong buckets, busy chips,
dirty trees, RAM, disk and OOM limits, and overwriting results. Repo keys and refs are in [README.md](README.md).
The hard rules they protect are in [../AGENTS.md](../AGENTS.md) and [../ops/shared-pod.md](../ops/shared-pod.md).

Common pattern: **refuse with a distinct exit code, before any side effect, and log why**. A refusal must never count
as a failed attempt.

---

## TOOL-assert-safetarget: hard-coded target allowlist (never touch the v4-64)

- **What**: `Assert-SafeTarget -Zone -Name` throws before every queued-resource or TPU create/delete call when any of
  these holds:
  - the zone is `YOUR_ZONE`;
  - the name matches `*v4*`;
  - the (name, zone) tuple is not in an immutable allowlist of exactly three spot targets.

  The allowlist does not depend on any editable configuration. It is tested against hostile cases.
- **Path**: SPOT [private notes: spot-automation] (`Assert-SafeTarget`, `Assert-TargetConfig`), with tests in the same repository.
- **Maturity**: production. Every spot-pipeline mutation from August to October 2026 went through it.
- **Caveats**:
  - The allowlist holds spot v5e/v6e names. For a new project, copy the *pattern*: a literal tuple allowlist plus an
    explicit deny on the v4-64 zone and name. Do not copy the list.
  - The GLM watcher's library adds a zone-occupancy check (`zone-occupied:<names>` means retry, never delete a foreign QR)
    and mutual exclusion with the other watcher.
- **Incidents**:
  - ops-infra #37: planning agents proposed deleting the shared v4 pod and all queued resources.
  - ops-infra #12: SUSPENDED QRs hold the zone slot.
  - AGENTS.md hard rule 1: `simulate-maintenance-event` restarted the whole slice.
- **Evidence**: `notes/k6-ops.md` §1(d); `notes/METHODOLOGY.md` §3 #11.

## TOOL-bucket-guard: same-region bucket, exact objects, no listing

- **What**: The rule is to use only `gs://YOUR_BUCKET`, with exact object paths and ranged GETs, and no
  recursive `ls`/`du`/`rsync -d`. The code-level guards found:
  - **ERGO `GcsSource`** allows only the prefix `gs://YOUR_BUCKET/models/Ergo-mxfp4/`. It never lists the
    bucket: object names come from the safetensors index. File: `ergo_tpu/loader/source.py`.
  - **SD [private notes: mxu-numerics]** maps region to bucket and refuses cross-region copies. Tested by
    `tests/test_models_bucket.py`. The companion `scripts/fetch_models.sh` stages in RAM. Both @ `main c9336302`.
  - **QT [private notes: qwen-flash-v6e]** refuses servers that do not honour range requests, so it can never download
    payloads by accident.
- **Maturity**:
  - production: the SD version, tested.
  - prototype: the ERGO version.
  - **UNVERIFIED** session-level guard. `notes/u5-pod-inventory.md` §5 found no gcloud wrapper or guard on the pod
    VM. Do not assume something
    outside your own code enforces the rule.
- **Caveats**:
  - A recursive listing or a gcsfuse `ls` of a big prefix can wedge the shell (ops-infra #5).
  - `rsync --delete` from an empty source wipes the backup (ops-infra #9).
  - `notes/playbook-src/ops-infra.md` lists `gs://YOUR_EU_BUCKET/setup.sh` and other per-region buckets. Those
    belong to other projects and are outside this rule unless the owner says otherwise.
- **Incidents**:
  - ops-infra #3 / mxu #10: cross-continent copies cost tens of dollars per day.
  - ops-infra #4 / mxu #9: gcsfuse loading is unusable.
  - ops-infra #5: listing a gcsfuse mount wedges the shell.
  - ops-infra #9: `rsync --delete` from an empty source.
  - deepseek #6: a bucket rsync clobbered the git clone.
- **Evidence**: `AGENTS.md` hard rule 2; `notes/k6-ops.md` §5; `notes/k5-mxu.md` §4.

## TOOL-idle-probe: chip and libtpu-lock idle probe

- **What**: A remote helper that reports the host idle only when two things are true. Nobody holds
  `/tmp/libtpu_lockfile`. No start marker of the run on this host belongs to a live worker.
- **Path**: GLM `glm_tpu/executor/remote/idle_probe.py` @ `main 005cd6b3`.
- **Maturity**: production (GLM v1.0.x launcher).
- **Caveats**:
  - **Any** libtpu import holds the lockfile, including a CPU-only AOT compile with a topology description. A probe
    that checks only `/dev/accel*` misses it.
  - `rc=-6 open(/dev/accel*)` means another process holds the chip. It does not mean your code is broken.
- **Incidents**:
  - glm #17: a leaked EngineCore held a TPU for 1.5 days.
  - glm #30: "offline" CPU tests opened the TPU on a worker.
  - mxu #22: background agents contended for the single TPU.
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §3; `notes/LESSONS.md` §3 #10; `notes/h1-glm-family.md` item 20.

## TOOL-busy-check: foreign-job busy check

- **What**: Before dispatch, it refuses when another project's job is on the host. It looks for `glm*` tmux sessions
  and unfinished GLM-autorun jobs routed to the host.
- **Path**: SD [private notes: mxu-numerics], used by `scripts/xprof_dispatch.sh` @ `main c9336302`.
- **Maturity**: production.
- **Caveats**: The busy signatures are specific to the GLM watcher. On the v4-64, also check the co-tenant project probe
  STOP files and queue locks (`notes/LESSONS.md` §8 #51).
- **Evidence**: `notes/k5-mxu.md` §4; `notes/METHODOLOGY.md` §3 #12.

## TOOL-launch-policy: clean, pushed, allowed-branch launch policy

- **What**: It refuses a launch unless all of these hold:
  - the checkout is clean;
  - the branch is in the allowlist (`main`, `release/*`);
  - `HEAD == origin`, that is, the commit is pushed.

  The staged source is `git archive <pin>`.
- **Path**: GLM `glm_tpu/executor/launch_policy.py`, `glm_tpu/executor/staging.py` @ `main 005cd6b3`.
- **Maturity**: production.
- **Caveats**: Mosaic kernel bodies embed the absolute source path. All 8 hosts must import from the same path, or
  program hashes differ on the Pallas programs (`notes/h1-glm-family.md` item 36).
- **Incidents**: glm #7 (night of tests on stale worker code); deepseek #40 (shipped tree differed from HEAD, and the
  ship step ignored failures).
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §3 step 2; `notes/METHODOLOGY.md` §3 #28.

## TOOL-live-run-budget: refuse heavy CPU work while a TPU run is live

- **What**: `live_tpu_run()` is true when any of these holds, and heavy equivalence gates are then refused:
  - a controller, worker, pack-worker or topology-capture process is visible in `/proc/*/cmdline`;
  - `/tmp/libtpu_lockfile` is open by a process;
  - a workload lock inode is present in `/proc/locks`.
- **Path**: GLM `tools/equivalence/budget.py`, test `tests/golden/test_budget.py` @ `main 005cd6b3`.
- **Maturity**: production. It is part of the release gates.
- **Evidence**: module docstring; `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-ram-watchdog / TOOL-memguard: host-RAM guards that kill only your own groups

- **What**:
  - `watchdog.sh PIDFILE MIN_GB` polls MemAvailable every 2 s. Below the floor it sends TERM and then KILL to the
    process groups in **our** pidfile only. It logs the lowest value seen and exits when all jobs are gone.
  - `memguard_w1.sh` polls every 20 s and kills our scorer below 60 GB, to keep a 40 GB floor.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production (V4.1 real-weight dumps and scoring).
- **Caveats**:
  - The pod runs earlyoom, which kills `python` first when free memory drops below about 4 %.
  - tmpfs (`/dev/shm`) counts against the `user.slice` cap.
  - A watchdog on a load that is pegged single-threaded must read `/proc/<pid>/stat` utime (`notes/h1-glm-family.md`).
- **Incidents**:
  - ops-infra #7: host RAM exhaustion froze a v4 worker. sshd stayed alive but mute, and the pod had to be restarted.
  - deepseek #8: host CPU-RAM OOM at the 32-chip load.
  - glm #41: a host-wide OOM-kill counter caused false job kills.
- **Evidence**: `notes/k3-deepseek.md` §4; `notes/LESSONS.md` §3 #16; `AGENTS.md` hard rule 3.

## TOOL-oom-guard: OOM caps, earlyoom, journal limits (check only)

- **What**: A boot hardening script: memory caps, earlyoom and journal limits. The startup script sets
  `TPU_STDERR_LOG_LEVEL=1` and trims `/tmp/tpu_logs` every hour.
- **Path**: SPOT [private notes: spot-automation].
- **Maturity**: production on spot pods.
- **Caveats**: On the shared v4-64, use it **read-only**, to check whether the hardening is present. Never install it
  without the owner (`notes/METHODOLOGY.md` §3 #39).
- **Evidence**: `notes/k6-ops.md` §1(d).

## TOOL-disk-watchdog: disk floor guard

- **What**: It guards a 15 GB free-disk floor. A failed poll is treated as an ssh transient and escalated only after 5
  failures in a row.
- **Path**: GLM `scripts/disk_watchdog.sh` @ `05981732^`.
- **Maturity**: production (July 2026 vLLM era; historical).
- **Incidents**:
  - glm #15: at least 7 disk-full incidents posed as model bugs.
  - ops-infra #11: a full boot disk gave SSH "Server refused our key" pod-wide.
  - `notes/u5-pod-inventory.md` §6: w7 root had 0 B free on 2026-12-02.
- **Evidence**: `notes/playbook-src/glm.md` incident 15.

## TOOL-prereg-gate: pre-registration gate (doc committed and clean)

- **What**: A confirmatory script refuses to run unless every pre-registration file is committed in HEAD and clean.
  Without git (an artifact), it checks the files against `PREREG_MANIFEST.json` sha256 values. Stdlib only.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production (MXU paper, PINSERVE pre-registered results).
- **Caveats**: Use it for gate files, prompts and thresholds written *before* data, for example the token gate's
  noise-anchor threshold. Do not build a bureaucracy around it: qwen A1 shows the cost.
- **Incidents**: mxu #16 (a "replication" that was really a re-judge); qwen A1 (zero-tolerance process stalled a port
  for a week).
- **Evidence**: `notes/k5-mxu.md` §1.2, §4; `notes/METHODOLOGY.md` §3 #17.

## TOOL-probe-io: refuse-overwrite, atomic writes, provenance stamp

- **What**:
  - `check_targets()` refuses to overwrite existing outputs.
  - `atomic_json` and `atomic_savez_compressed` write to a temp file and rename.
  - `provenance()` records git info, package versions, devices and argv.

  It uses only the stdlib and numpy.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production.
- **Incidents**:
  - mxu #23: two workers wrote the same output directory (second-resolution timestamps).
  - mxu #26: probes wrote results relative to the cwd.
  - mxu #35: the producer script was not committed, so provenance cannot be proven.
- **Evidence**: `notes/k5-mxu.md` §4; `notes/METHODOLOGY.md` §3 #16.

## TOOL-env-lock: hashed environment lock and check

- **What**: `make_lock.py` and `check_env.py` build and verify a hashed environment lock. The same idea exists
  elsewhere:
  - SD [private notes: mxu-numerics] installs from the lock with `--require-hashes` and writes an identity JSON.
  - QT pins the environment with a requirements lock file and an upstream-version lock file.
- **Path**: HE [private notes: glm-5.x]; SD [private notes: mxu-numerics]; QT [private notes: qwen-flash-v6e].
- **Maturity**: production (SD, HE); research (QT).
- **Caveats**: Declared pins can be impossible to install. For example, public JAX 0.11.1 could not import the pinned
  Flax NNX (qwen A9).
- **Incidents**: qwen A9; ops-infra #18 (preempted VM left a dangling venv interpreter); deepseek fleet env fingerprint
  (`notes/h2-moe-qwen.md` §1.9).
- **Evidence**: `notes/METHODOLOGY.md` §3 #32; `notes/k5-mxu.md` §4.

## TOOL-import-guards: CPU-only tests and import-boundary tests

- **What**: Two guards keep CPU tests off the TPU:
  - `tests/conftest.py` forces `JAX_PLATFORMS=cpu`. Worker 0 of the pod defaults to TPU, and a review pytest once
    opened the TPU.
  - `tests/test_import_boundaries.py` enforces that the controller, config and utils import no JAX, and that nothing
    imports vLLM or tpu-inference.
- **Path**: GLM `tests/conftest.py`, `tests/test_import_boundaries.py` @ `main 005cd6b3`; ERGO copies
  `tests/conftest.py` and `tests/test_import_boundaries.py`.
- **Maturity**: production (GLM and ERGO).
- **Incidents**: glm #30 ("offline" CPU tests opened the TPU on a worker); mxu #36 (an order-dependent test suite in
  which a jax import leaked).
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §2, §11.

## TOOL-data-contract: committed-receipt scrub check

- **What**: It scans committed docs and receipts for host names, IPs, bucket names and home paths before they are
  published.
- **Path**: GLM `tests/golden/test_data_contract.py` @ `main 005cd6b3`. The MXU artifact equivalent is
  ART [private notes: mxu-numerics].
- **Maturity**: production (release and artifact builds).
- **Caveats**: Run gitleaks over the history as well before any change of visibility (`notes/METHODOLOGY.md` §2,
  publication).
- **Incidents**: qwen A18 (a secret was pasted into chat); mxu #38 (an AI attribution trailer slipped into a commit).
- **Evidence**: `notes/METHODOLOGY.md` §3 #30.

See also:

- the refusal codes in [launch.md](launch.md): TOOL-glm-autorun, TOOL-guarded-go, TOOL-q27-serve and
  TOOL-ergo-launcher;
- the job-level refusals in TOOL-q6-queue, in [recovery-janitors.md](recovery-janitors.md).
