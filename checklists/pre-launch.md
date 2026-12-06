# Checklist: pre-launch (any multi-host or long run on a shared pod)

Last updated 2026-12-02. Run it every time, not once per project. Details and commands:
[../ops/launch-and-recovery.md](../ops/launch-and-recovery.md), [../ops/shared-pod.md](../ops/shared-pod.md). Path keys:
`notes/` = `ergo-private/notes/`.

## A. Permission and arbitration

- [ ] Chip-time window agreed with the slice owner / other tenants for these hosts/chips and this duration (not "the chips look idle").
- [ ] Co-tenants quiet: other tenants' harnesses stopped (their STOP / queue files), chip-holding services stopped, queue
      locks free, no controller-side autorun routed to your slice (`notes/METHODOLOGY.md` §2.3; `notes/LESSONS.md` §8.51).
- [ ] Your guard is active: no `queued-resources`, no `tpu-vm delete|update|simulate-maintenance-event|attach-disk`, only
      the allowed bucket, no other zone (AGENTS.md rules 1-2).

## B. Per-host preflight (all 8; record output in the receipt; abort on anything unexpected)

- [ ] `sudo -n fuser -v /dev/accel* /dev/vfio/* /tmp/libtpu_lockfile` empty (file absent is not proof of idle).
- [ ] `boot_id` matches the last receipt; if not: bootstrap `/dev/shm/<project>` from GCS, mark old runs `preempted`.
- [ ] `readlink -f /dev/shm/<project>/venv/bin/python` resolves on all 8, same path everywhere.
- [ ] Staged code = `git archive <sha>` hash read back from every host; tree clean and pushed.
- [ ] Env fingerprint identical across hosts; launch under `env -i` + allow-list; for a full-slice run `TPU_PROCESS_BOUNDS`,
      `TPU_PROCESS_ADDRESSES`, `MEGASCALE_*` unset; for single-host work on v4 the override **plus**
      `TPU_ACCELERATOR_TYPE=v4-8`.
- [ ] MemAvailable and user.slice headroom vs your per-host load budget (abort before 15 % free; >= 40 GB always; >= 64 GB
      where CI runs); root disk free (w7 had 0 on 2026-12-02); `/dev/shm` free.
- [ ] `TMPDIR`, `TPU_LOG_DIR`, compile cache, dumps under `/dev/shm/<project>`.
- [ ] Linger/RemoveIPC: check `loginctl show-user <u> -p Linger` on every host; where it is `no`, keep a detached tmux
      session alive for the job's lifetime (or ask the slice owner to enable linger).
- [ ] All 8 hosts and the coordinator port reachable; explicit `coordinator_address=<w0 IP>:8476, num_processes=8,
      process_id=<worker>`; mesh from `device.coords`.

## C. The job itself

- [ ] Run sheet / MANIFEST written first: goal, exact commands, expected duration (pilot-measured), files touched,
      **pre-declared stop conditions**, what counts as INFRA failure vs result.
- [ ] Immutable run dir `runs/<UTC>-<sha>-<config>/`, refuse if it exists; outputs include host/instance id, not only a
      timestamp (same-second directories collided across workers).
- [ ] Detached (tmux + `setsid --wait timeout --kill-after`), restartable, checkpointing; one TPU process per host (flock);
      `launched-<boot_id>` marker; exit 2 = refused, 3 = STOP.
- [ ] Every program the production start-up path builds is precompiled before READY (incl. weight decode/repack
      programs; a builder-only capture saw 44/98); live-compile detector armed (any compile after READY = alarm)
      (`notes/LESSONS.md` §3.3, §8.25).
- [ ] No eager ops on device arrays in the serving path (they compile per host and desync collectives)
      (`notes/LESSONS.md` §8.35).
- [ ] Abort key in the coordinator KV + `os._exit` on local exceptions; per-host heartbeat file; unbuffered logs, no pipes
      to `tail`/`head`.
- [ ] Results written atomically; gate result recorded before teardown; SUCCESS marker last.
- [ ] Evidence leaves the hosts continuously: per-host non-deleting upload every ~5 min and at exit; receipts carry
      `device_kind`, hostnames, boot ids, versions, effective env, commit (a v6e/v5e mix-up and lost raw data both came
      from skipping this) (`notes/LESSONS.md` §8.59, §8.69).
- [ ] Disk budget for dumps and traces (an armed 128K gate would write ~230 GB; xprof 244-466 MB/host)
      (`notes/playbook-src/glm.md` incident 15).

## D. You, the agent

- [ ] Waiter script set (one background command, exits once on a state change); no agent waits.
- [ ] Handover file written (<= 80 lines) and turn ended with status `pending`
      ([../ops/long-jobs-with-agents.md](../ops/long-jobs-with-agents.md#4-handover-file-skeleton--80-lines)).
- [ ] Out-of-band monitor command ready for when SSH fails (memoryanalyzer logs, guest attributes, `tpu-vm describe`).
- [ ] Stop command ready that kills only your recorded PGIDs (TERM -> 60 s -> KILL) and sweeps your chip holders.
