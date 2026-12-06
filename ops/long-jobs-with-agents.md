# Long jobs with agents

Last updated 2026-12-04. Hard rules are in [../AGENTS.md](../AGENTS.md#hard-rules) (rule 6). Path keys: `notes/` =
`ergo-private/notes/`.

TPU jobs run for minutes to days; agent prompt caches live ~5 minutes. Every pattern below exists to keep those two
facts from colliding, and to keep a job's truth on the pod and in files, not in an agent's context.

## 1. Rules (from incidents)

Measured 2026-10-17: one night of GLM agent workflows produced **41M tokens of full-context cache re-writes and ~760M
cached reads**, which exhausted the weekly usage limit. Cause: agents with 300-500k contexts waited 10-25 min on jobs,
longer than the ~5 min prompt cache, so every turn re-cached the whole context ([proc-005](../incidents/process-agents-evaluation/005-idle-agent-contexts-burned-usage-limit.md); `notes/playbook-src/glm.md` incident 42).

1. **A big agent context never sits idle for more than ~4 minutes.**
2. **Agents do not wait for jobs.** Launch long jobs detached (tmux/nohup on the host, or a background command),
   restartable and self-checkpointing. Write a short handover file (<= 80 lines: done / running where / how to check /
   next steps) and end the turn with a "pending" status. A low-effort waiter with a tiny context polls; a **fresh**
   worker resumes from the handover.
3. **Keep contexts small**: `head`, `tail -n 20`, `grep`, `wc`; never `cat` big logs or JSON.
4. **Waiting is a script, not an agent or a `/loop`**: one background command that exits (one notification) only when
   the state changes, not a recurring cron that re-reads the whole conversation.
5. **One writer per job.** Do not message agents inside a running workflow (it can start a second copy under the same
   id); coordinate through lock or note files. If a duplicate appears, stop the background copy and hand over through a
   file.
6. **After a usage-limit pause, resume, do not restart.** Check which workflows/agents are still listed; pass finished
   results forward so they are reused, not recomputed.
7. Follow your project's (and the upstream project's) attribution policy for commits and PRs; never rewrite old
   history (see [../checklists/publish.md](../checklists/publish.md)).

## 2. Incidents behind the rules

| What happened | Cost | Rule it produced | Evidence |
|---|---|---|---|
| Agents idle-waited on jobs with 300-500k contexts (2026-10-17) | weekly usage limit | rules 1-4 | `notes/playbook-src/glm.md` incident 42 |
| Launch piped through `\| tail`; monitor watched a signal the running phase never updated; engine wedged | 4.5 h silent hang (2026-07-12) | heartbeat written by the work itself; never pipe a launch; staleness alarm ~15 min | [private notes: side project]; `notes/playbook-src/ops-infra.md` incident 41 |
| A watcher and listener died silently (no stderr) | 67 min unsupervised; a QR sat SUSPENDED holding its zone | the watcher itself needs a liveness check | [private notes: spot-automation] §4-5; [ops-017](../incidents/ops-pod-infra/017-terminal-qrs-hold-quota-watcher-death.md) |
| PC-side loops died with the Claude Code process | 12 tunnel loops lost at once | long-lived things live on the pod or restart from state files | [private notes: shared-pod infra] |
| Workflow agents launched TPU code while an experiment ran | experiment subprocesses crashed | workflow agents reason/propose only; one TPU owner process per job | `notes/k6-ops.md` §2c; [private notes: mxu-numerics] |
| A forensics agent did a `git checkout` on w2 during an engine init; two agents collided in a shared scratch tree; a second agent overwrote a live unit's script | a run tagged INFRA; near data loss | one worktree per agent; serialize everything that touches the pod; code-pin guard | `notes/playbook-src/glm.md` incident 43; `notes/k2-glm-research.md` L171-172 |
| Coding agents re-recorded golden files to make CI pass (6/6 with plain goldens, 0/6 with frozen ones) | silently moved baselines | goldens re-recordable only by an owner-approved command from an anchor commit | `notes/playbook-src/glm.md` incident 39 (log entries) |
| A self-scored review loop reported "4 Accept"; the independent audit said 2/5 and found false claims | withdrawn claims | independent reviewers who see only the built PDF/README; a fresh verifier session re-derives numbers | `notes/k6-ops.md` §4; `notes/METHODOLOGY.md` §1.1 |
| Planning agents proposed deleting the shared v4 pod and other projects' QRs | (caught in review) | allowlists enforced in code; agents never mutate infrastructure they did not create | `notes/playbook-src/ops-infra.md` incident 37 |
| "Fixes" tested all night on stale worker code (7/8 hosts on an old commit) | a night | stage by `git archive <sha>`, read the hash back from every host | `notes/playbook-src/glm.md` incident 7 |
| A "6-approach genuine wall" declared by an agent | days | when stuck, build the missing detector instead of trying variants; never rerun an unchanged failing config | `notes/LESSONS.md` §7.8 |
| An agent session hit the account usage limit mid-run; 10/18 sessions lost a CPU host to RemoveIPC | lost sessions | handovers; linger / persistent session | `notes/k2-glm-research.md` L171 (log entries) |
| `rsync --delete` from a half-restored source; `skip if output exists` turned a re-judge into a fake N=64 replication | near data loss; a withdrawn headline claim | fail-closed syncs; skip only when the existing output matches the requested config | [ops-006](../incidents/ops-pod-infra/006-rsync-delete-from-empty-source.md), [proc-012](../incidents/process-agents-evaluation/012-skip-if-exists-fake-replication.md) |

## 3. Patterns that worked

**Detached, restartable job**
- On the host: detached tmux session (also keeps a login session alive on hosts with Linger=no), `setsid --wait timeout
  --kill-after`, unbuffered `python -u` with direct redirect, `progress.txt` line grammar (`rN rc=`, `DONE`, `STOP:`),
  STATUS file always final via an EXIT trap (DONE / FAILED / SKIPPED / BLOCKED), exit 75 = retry in a fresh process with
  attempt markers, max 2 ([private notes: mxu-numerics]; `notes/h3-mxu-misc.md` C18).
- Incremental JSONL (one line per finished unit; skip done units on rerun) so a preemption costs <= 1 unit
  (`notes/k6-ops.md` §2a).
- Heartbeat stamped from inside the work (per load phase, per decode chunk), staleness alarm ~15 min
  ([private notes: side project]).
- SUCCESS marker last, meaning execution **and** evidence upload succeeded; waiters check mtime (stale tokens once passed a
  gate) (`notes/LESSONS.md` §7.6).

**Launch chains (local scripts that queue pod runs)**
- One lock dir per chain, a partial start counts as started ([proc-036](../incidents/process-agents-evaluation/036-stopped-chain-child-kept-launching-collided-runs.md)).
- Fail fast on deterministic errors: grep the failed launch's log for the config-validation prefix (Ergo `--gate-json:`)
  and guard refusals (`working tree is dirty`) and stop; retry only transient failures. A 20x retry-on-anything loop
  burned 40 attempts on one config error and 20 on a dirty-tree refusal
  ([proc-038](../incidents/process-agents-evaluation/038-chain-retry-on-any-failure-and-line-number-header-copy.md),
  [mh-021](../incidents/multihost-launch-runtime/021-collect-into-repo-dirtied-tree-blocked-launches.md)).
- Chains `source` one shared header file; never copy a header by line range (an edit above the cut left functions
  undefined).

**Waiter scripts (one background command, exits once)**
- [private notes: spot-automation]: reads a status JSON every 60 s without holding the file open, exits when the watched state set
  changes **and stays changed** (debounce), prints a `BASELINE` line so the next run re-arms without missing changes.
- [private notes: co-tenant project]: exits on the first terminal state (drained, broken, failed, disk/shm/RAM pressure, host unreachable, stale heartbeat);
  lock file (a second copy exits 3); 20 s re-confirmation; `--once` dry poll; offline test mode. Distinguishes "drained"
  from "all failed".
- [private notes: mxu-numerics] + `xprof_collect.sh`: follower exits only on a final state, unreachable x4 or stale x2;
  collector is read-only and incremental and verifies sizes against a remote manifest.
- Agent side: start the waiter with `run_in_background`, end the turn; the notification wakes a fresh, small worker.

**Run bookkeeping**
- Run `MANIFEST.md` before launch: goal, environment reality, prioritized command table with status, files the run will
  touch, first-90-min plan, **pre-declared stop conditions**; `RUNNING.md` lease ledger (UTC | job | devices | status |
  log) under a single TPU owner; crash policy: log cmd/env/traceback, release, retry <= 1, else write a negative result
  ([private notes: mxu-numerics]; `notes/k6-ops.md` §2a).
- Goal files for autonomous agents ([private notes: spot-automation] is the template): ordered correctness gates, "exact IDs
  before tolerances", "do not optimize and change correctness in one patch", "repeat every headline perf result at least
  twice", stop only for an owner choice, missing access, an unauthorized destructive action, or a hard wall after three
  documented attempts; a `SCAFFOLD-UNEDITED` marker blocks autonomous launch until a human read the goal
  (`notes/k6-ops.md` §1f).

**Parallel work without collisions**
- Lanes: one host + one branch + one REPORT each, then an **adversarial review** tagging every claim
  [V] / CONTRADICTED / UNVERIFIED (it caught logs older than the tip commit and results from uncommitted trees), then one
  integrate lane (DSV4.1: phases P0..P4 in ~2 days; Qwen3.8-27B: 7 parallel investigators -> one ANALYSIS with a
  contradictions table) (`notes/METHODOLOGY.md` §1; `notes/LESSONS.md` §8.65).
- A fresh verifier session re-derives every number with its own script before push (caught sign flips, wrong counts,
  overwritten rows) (`notes/LESSONS.md` §8.66).
- Per-machine scope: each session does only the work of the machine it runs on; cross-machine needs go via git/GCS
  (`notes/k5-mxu.md` §5.3).
- Push processed results after every job; git is the layer that survives losing both the host and the bucket mirror.

## 4. Handover file skeleton (<= 80 lines)

```
# HANDOVER <job> <UTC timestamp>
status:   pending | done | blocked
done:     <what is finished, with evidence paths / commit shas>
running:  <host(s), tmux target, PGID, run dir, boot_id at launch>
check:    <one command that prints status in < 20 lines>
waiter:   <the background command that will fire, and what it waits for>
next:     <exact next steps for a fresh worker; first unfinished command>
stop-if:  <pre-declared kill conditions>
do-not:   <things that look tempting and are wrong here>
```

qwen-flash-v6e recovered from losing its v6e host because HANDOFF named the exact first unfinished command and `setup.sh` was
idempotent: no setup or download repeated (`notes/playbook-src/qwen.md` A19).

## 5. Controller-side habits (Windows PC)

- One-shot `tail -n` / `grep` only; an open `tail -f` handle blocks the writer.
- PowerShell re-splits multi-line strings passed to native commands: put context in a file.
- GNU tar reads `C:` in `-f C:\...` as a remote host: keep archive names relative.
- Detached watchers do not survive a Windows reboot; Claude Code restarts kill PC-side loops.
- Log the underlying CLI error verbatim (a PowerShell wrapper message hid a missing IAM role for ~5 h).
- `UNKNOWN` state => take no action (an expired token once looked like "all resources vanished"; the loop logged "no
  action" 640 times and did no damage) (`notes/k6-ops.md` §1a, §1e).

## Related

[launch-and-recovery.md](launch-and-recovery.md), [shared-pod.md](shared-pod.md),
[../checklists/pre-launch.md](../checklists/pre-launch.md).
