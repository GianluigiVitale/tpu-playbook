# toolbox / watch and wait

These tools wait for a state change, check liveness and take status snapshots. Repo keys and refs are in
[README.md](README.md). Background: [../ops/long-jobs-with-agents.md](../ops/long-jobs-with-agents.md).

Rule, measured on 2026-10-17: 41M tokens of cache re-writes in one night. **Waiting is a script that
exits once on a state change**, launched as a background command. It is not an agent, a `/loop` or a `tail -f`. Every
tool below that "waits" follows that rule, or is marked when it does not.

---

## TOOL-change-notifier: one-shot change notifier (the "waiting is a script" template)

- **What**: It reads a status JSON every 60 s, opening, reading and closing the file without holding a handle. It
  exits **once** when the watched set of states changes and stays changed for `QR_STABLE_S` seconds, so preemption
  churn arrives as one message. It prints a `BASELINE` line so it can be re-armed without missing changes between
  runs. No agent and no tokens are spent while it waits.
- **Path**: SPOT [private notes: spot-automation].
- **Maturity**: production.
- **Caveats**: The status path and pod names are hard-coded to the GLM spot watcher. Copy the structure: snapshot,
  compare with the baseline, stability window, exit once.
- **Incidents**: glm #42 (agent workflows burned the weekly usage limit while idle-waiting); ops-infra #12 (silent
  watcher death).
- **Evidence**: `notes/k6-ops.md` §1(d); `notes/METHODOLOGY.md` §3 #13 (target `tools/wait_state.py`).

## TOOL-chain-marker: sequence the next job on a marker line, with no agent waiting

- **What**: `chain4.sh` waits for a marker line in `serve.status`, then ships the tree and runs the next sessions.
  `chain5.sh` and `chain_s.sh` are variants. `wait6.sh` waits for per-host markers of the 6 one-host lanes.
- **Path**: MOE [private notes: deepseek-v4-port]; FORK [private notes: tpu-inference fork].
- **Maturity**: production (V4.1 P4 lanes).
- **Caveats**:
  - Waiters must check the mtime of the marker. A stale token once triggered a gate (`notes/h2-moe-qwen.md` §1.9).
  - Publish a terminal marker last, and only after the evidence upload has succeeded (`notes/h1-glm-family.md`
    item 40).
- **Evidence**: `notes/k3-deepseek.md` §4 "Fleet ops".

## TOOL-heartbeat: liveness stamp written from inside the work

- **What**: Every successful work call stamps a heartbeat file. A monitor alarms when the stamp gets too old, which is
  a signal that does not depend on what the launcher did with stdout. It was written after a chain hung for 4.5 h with
  no visible signal: output was piped through `tail`, the cache monitor watched a phase that writes no files, and a
  wedged engine kept its socket open.
- **Path**: HB [private notes: side project]. The docstring contains the monitor recipe.
- **Maturity**: production (local GPU inference chains). The pattern is generic.
- **Incidents**: ops-infra #41 (agent long-job blindness, 4.5 h silent hang).
- **Evidence**: `notes/playbook-src/ops-infra.md` incident 41 and "Tooling inventory".

## TOOL-pod-heartbeat: Pub/Sub heartbeat and silence listener

- **What**: A startup script sends a heartbeat to Pub/Sub every 30 s from worker 0 only, with diskPct, uptimeSec and load.
  A listener raises `pod.silent` after 150 s of silence. The first beat is reported once per host ever, and a later
  return is reported as `pod.resumed`. A dashboard script builds an uptime view.
- **Path**: SPOT [private notes: spot-automation].
- **Maturity**: production (spot pods).
- **Caveats**: The heartbeat is installed by a boot script. Do not install boot scripts on the shared v4-64 without the
  owner.
- **Evidence**: `notes/k6-ops.md` §1(d).

## TOOL-spot-watchers: queued-resource create/reap watchers (spot only, dangerous)

- **What**:
  - The spot watcher runs the queued-resource create/reap loop over 4 spot zones, with a stability gate, rehydration and
    hand-over to an agent session (a promote script).
  - The GLM watcher is a 4-target allowlist watcher. It persists intent and operations, verifies TPU v2 REST
    operations, checks zone occupancy, and keeps a lock, pid and exact-cmdline mutual exclusion with the other watcher.
- **Path**: SPOT [private notes: spot-automation].
- **Maturity**: production (August-October 2026).
- **Caveats**:
  - These tools **create and delete queued resources**. They must never be pointed at the on-demand v4-64.
    `Assert-SafeTarget` refuses that target.
  - Large spot slices never landed: 0 of 746 attempts.
  - SUSPENDED QRs hold the zone slot. The reaper must handle every terminal state, and the watcher needs its own
    liveness check.
- **Incidents**:
  - ops-infra #1: 0 of 746 spot landings.
  - ops-infra #2: a zone that lands every time but holds nothing.
  - ops-infra #12: silent watcher death.
  - ops-infra #13 and #14: credential expiry, and an intercepting proxy that looked like it.
  - mxu #34: spot capacity.
- **Evidence**: `notes/k6-ops.md` §1; `notes/playbook-src/ops-infra.md` "Tooling inventory".

## TOOL-oob-diagnostics: out-of-band checks that work when SSH does not

- **What**: These are read-only gcloud commands, not files:
  - `gcloud compute tpus tpu-vm get-guest-attributes <tpu> --zone=<zone>` gives, per worker, the `sshable` timestamp,
    `lifecycle booted` (reboot detection) and host keys.
  - The runtime monitor logs free host RAM per worker. Query `gcloud logging read` with filter
    `resource.type="tpu_worker" AND resource.labels.node_id="<tpu>" AND jsonPayload.verb="memoryanalyzer"` and format
    `value(timestamp,resource.labels.worker_id,jsonPayload.system_available_memory_GiB)`.
  - `gcloud compute tpus tpu-vm describe ... --format="value(name,state,health,runtimeVersion)"` reports
    `UNHEALTHY_MAINTENANCE` during maintenance.
- **Path**: documented in `ergo-private/notes/k6-ops.md` §1(d). The GLM recovery script in SPOT reads host
  keys from guest attributes and pins them per worker.
- **Maturity**: production. The memory-analyzer query confirmed the host-RAM freeze in 30 s [reported].
- **Caveats**: Every command here is read-only. `simulate-maintenance-event`, `update`, `delete` and
  `queued-resources *` are forbidden (AGENTS.md hard rule 1).
- **Incidents**: ops-infra #7 (sshd alive but mute after a RAM runaway); ops-infra #8 (a maintenance reboot killed
  tmux and gcsfuse).
- **Evidence**: `notes/k6-ops.md` §1(d), §5.

## TOOL-status-oneliners: one-command fleet status snapshots

- **What**: Each of these prints the fleet state once and exits:
  - `st.sh` prints, per host, the accel holders, MemAvailable, `/dev/shm` used and our own python processes.
  - A status script prints tmux sessions, RAM, shm and memcg for w0-w7 in one go.
  - `status6.sh` prints the status of the V4.1 lanes.
  - A v5e monitor script writes a one-shot snapshot to local `/tmp`, never to the FUSE mount.
- **Path**: MOE [private notes: deepseek-v4-port]; CT [private notes: co-tenant project]; FORK [private notes: tpu-inference fork]; DS [private notes: study-a].
- **Maturity**: production.
- **Caveats**: Keep the output small (`tail -n 20`, `wc`). Do not stream logs into an agent context.
- **Evidence**: `notes/k3-deepseek.md` §4; [private notes: shared-pod infra]; `notes/k6-ops.md` §2(d).

## TOOL-landing-kit: start a kit on landing, pull results every 60 s

- **What**: When a v5e lands, it starts a kit on every verified host and pulls the results every 60 s.
- **Path**: SPOT [private notes: spot-automation].
- **Maturity**: research. It was used once, for XProf.
- **Caveats**: It polls in a loop, so it does not follow the "exit once" rule. Run it detached on the host side, never
  as an agent.
- **Evidence**: `notes/playbook-src/ops-infra.md` "Tooling inventory".
