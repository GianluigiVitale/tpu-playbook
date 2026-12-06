# toolbox / recovery, queues and janitors

These tools cover idempotent resume and rehydration, job queues and chains, crash triage, cleanup of chip holders,
disk janitors and backups. Repo keys and refs are in [README.md](README.md). Background:
[../ops/launch-and-recovery.md](../ops/launch-and-recovery.md).

Assume the pod can reboot without warning. A maintenance reboot on 2026-08-26 wiped tmux, the gcsfuse mounts and
`/dev/shm`. Every job must therefore:

- checkpoint itself;
- bootstrap from GCS by sha in a way that is safe to repeat;
- check `boot_id` before it launches.

---

## TOOL-restartable-steps: a restartable step kit in 10 lines

- **What**: Each step is guarded by `grep -q DONE <step>.log || { run; echo "EXIT $?" >> <step>.log; }`. Re-running
  the kit after a crash or preemption skips the steps that already finished.
- **Path**: SD [private notes: mxu-numerics]. It is also in the LF worktree.
- **Maturity**: production. This pattern was the cheapest way to make a long job restartable.
- **Caveats**: "Skip if output exists" can turn a re-judge into a fake replication. Key the DONE marker on the inputs,
  not only on the presence of output.
- **Incidents**: mxu #16; ops-infra #32 ("skip if output exists"); ops-infra #42 (the artifact reproducer reported
  FAIL from the leftovers of a quick run).
- **Evidence**: `notes/k5-mxu.md` §4; `notes/METHODOLOGY.md` §3 #38.

## TOOL-spot-resume: one-command instance resume with atomic claim

- **What**: `v6e_resume.sh` and `v5e_resume.sh` resume work on a fresh node.
  - They make an atomic, create-only GCS claim of the instance name, so no two instances share an id.
  - They stash dirty files and never discard them.
  - They run a replicate gate before any new work.

  The supporting scripts:
  - `vm_bringup.sh` builds the env from the hashed lock and writes an identity JSON, the models and the battery.
  - `lane_done.py` and `v6e_lane_done.py` skip work that another instance already finished.
  - `*_mech_queue.sh` and `r3_queue.sh` are the queues.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production. It was battle-tested in October 2026 and adversarially reviewed.
- **Caveats**:
  - Restoring a repo with `gsutil rsync` dropped the exec bits on 9 scripts and brought back a stale reaper pattern.
  - Spot preemption splits paired runs across instances.
- **Incidents**:
  - mxu #12: spot preemption lost in-flight work and left a broken restored environment.
  - mxu #24: git sync broke after the first job on each VM.
  - mxu #25: a small shell bug aborted bring-up on fresh clones.
  - ops-infra #35: preemption splits paired runs.
  - ops-infra #36: resume scripts were fail-open.
- **Evidence**: `notes/k5-mxu.md` §4; `notes/playbook-src/ops-infra.md` "Tooling inventory".

## TOOL-tpu-queue: JOBFILE runner with GCS done markers

- **What**: It runs one job per line of a JOBFILE.
  - Each job gets a fresh scratch dir.
  - A GCS `_done/<JOB_ID>` marker records the UTC time and commit.
  - The plan branch is merged before each job.
  - Scratch is always copied to GCS, also on failure.
  - Only named paths are committed.
  - It takes a `flock` and sleeps 15 s between jobs.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production.
- **Caveats**: The bucket and branch names belong to the MXU project. Re-target them to `gs://YOUR_BUCKET`.
- **Evidence**: `notes/k5-mxu.md` §4.

## TOOL-q6-queue: multi-host job queue, chain and stop-and-next (V4.1)

- **What**: `q6.sh` and `q6n.sh` run jobs over w0-w5 from `jobs*.txt` files.
  - Per job, they refuse if any `/dev/accel*` holder exists or MemAvailable is below 120 GB on any host.
  - They wait for `# EXIT` on all hosts.
  - When one host exits non-zero, they give the others 90 s and then kill **our** process group.

  `stop_and_next.sh` kills our launcher group by pid files, copies every host log with a
  `# EXIT killed-by-lane: <note>` line, and starts the next job file. `ship.sh` ships the tree.
- **Path**: MOE [private notes: deepseek-v4-port]; FORK [private notes: tpu-inference fork].
- **Maturity**: production (V4.1 P3/P4).
- **Caveats**:
  - Never use `pkill -f`: it matched the agent's own ssh shell twice. Kills by pid file must verify the cmdline and
    start time.
  - `${X:-all}` turns an explicit empty value into "all". Log the effective env, not the requested one.
- **Incidents**: deepseek #44 (`pkill -f` killed the agent's ssh shell); deepseek #20 (an HBM-OOM crash wedged the
  whole pod).
- **Evidence**: `notes/k3-deepseek.md` §4; `notes/h2-moe-qwen.md` §1.9; `notes/METHODOLOGY.md` §3 #22.

## TOOL-triage-crash: per-host crash triage

- **What**: It fetches the files of each host into a separate per-worker file. `gcloud --worker=all` on a shared
  stdout interleaves 8 streams and misattributes hosts. It reports:
  - the first fatal timestamp and the host that halted;
  - the last step and timestamp of each host.

  `collect.sh` is the V4.1 per-host collector.
- **Path**: GLM `scripts/triage_crash.sh` @ `05981732^`; MOE copy
  [private notes: deepseek-v4-port]; FORK [private notes: tpu-inference fork].
- **Maturity**: production.
- **Caveats**:
  - A halt in the middle of a collective leaves the peers at the same step, plus or minus one async step. A low spread
    does not clear any host.
  - Fetch the flight-recorder files from all hosts before relaunching.
- **Incidents**: deepseek #14 (the "different launch id" halt on worker-3 was misdiagnosed three times); glm #3 (a
  batched-serving halt blamed on host binary skew was an out-of-bounds kernel read).
- **Evidence**: `notes/h2-moe-qwen.md` §1.9; `notes/h1-glm-family.md` item 31.

## TOOL-glm-cleanup-fetch: fetch records once, clean up by authenticated PID

- **What**: At the end of a run, `fetch.py` collects the records once and never overwrites them. `cleanup.py` stops
  workers by authenticated PID, checking the pid together with `boot_id` and `start_ticks` from `worker_started.rank<r>.json`.
- **Path**: GLM `glm_tpu/executor/remote/{fetch,cleanup}.py` @ `main 005cd6b3`.
- **Maturity**: production.
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §3 steps 7-9.

## TOOL-glm-archivers: quota'd dump archival and repo backup bundle

- **What**: `dump_archiver.sh` archives HLO and XPlane dumps to GCS under a quota. `backup_bundle.sh` makes a git bundle
  backup of the repo.
- **Path**: GLM `scripts/{dump_archiver.sh,backup_bundle.sh}` @ `05981732^`.
- **Maturity**: production (July 2026; historical).
- **Caveats**:
  - A backup must be verified, not assumed. When the pod was recreated, the backup mirror turned out to be empty
    (glm #16). The bucket rsync once stopped silently for 3 weeks (ops-infra #10).
  - Deduplicate evidence by sha. 64 per-rank HLO paths were only 8 unique files, and 8 XPlanes were 2.23 GB.
- **Incidents**: glm #16; ops-infra #10; deepseek #6 (a VM reset reverted pushed work through a bucket rsync).
- **Evidence**: `notes/playbook-src/glm.md` "Tooling inventory"; `notes/h1-glm-family.md` item 29.

## TOOL-rehydrate: fresh-pod rehydration (secrets, SSH, mounts, venv, guarded sync)

- **What**: On a fresh spot pod, it restores secrets, SSH, mounts and the venv, then runs a guarded sync. It took 8 min
  18 s [reported]. GLM spot routes use a host-side restore script and a recovery script (host keys pinned
  from guest attributes).
- **Path**:
  - SPOT [private notes: spot-automation] (rehydration section, GLM restore and recovery scripts).
  - DS [private notes: study-a].
  - The script object itself lives in another project's bucket (`gs://YOUR_EU_BUCKET/setup.sh`) and was not read
    for this catalog: **UNVERIFIED**.
- **Maturity**: production (spot pods).
- **Caveats**:
  - It handles secrets. Read it, never copy its contents into notes.
  - It mounts gcsfuse, which is unusable for loading model weights (ops-infra #4).
  - On the v4-64, the single-bucket rule applies (AGENTS.md hard rule 2).
- **Incidents**: ops-infra #8 (after a maintenance reboot, sync ran against an empty dir); ops-infra #18 (half-restored
  env).
- **Evidence**: `notes/playbook-src/ops-infra.md` "Tooling inventory"; `notes/k6-ops.md` §1.
