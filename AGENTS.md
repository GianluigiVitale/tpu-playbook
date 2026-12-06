# AGENTS.md: entry point for AI agents

You are about to port, debug or serve a model on TPU, on your own slice or a shared one. Most failures you will meet
have happened before. Spend 5 minutes here before spending hours on the hardware.

## Read first (in this order)

1. **Hard rules** below. They came from incidents that cost a pod, a weekend or a week of usage limit.
2. If your slice is shared with other people or projects: [ops/shared-pod.md](ops/shared-pod.md).
3. [hardware/](hardware/): the page for your target (v4, v5e, v6e, and the measured v4-64 pod page).
4. The [case study](case-studies/) closest to your model (MoE? MLA? FP8/FP4 weights? serving or research?).
5. [checklists/new-port.md](checklists/new-port.md), then [checklists/pre-launch.md](checklists/pre-launch.md) before the
   first multi-host run.
6. When stuck: search incidents by symptom (next section) before inventing a new diagnosis.

Evidence pointers in this repo name the author's working repositories and notes; most of them are not public (see
[README.md](README.md#evidence-pointers)). The rule and the numbers are written out in each page, so you do not need
the pointer to use the lesson.

## How to search

Incidents carry tags in their front matter: `symptom:*`, `layer:*`, `hw:*`, `stack:*`. INDEX.md lists every
incident by symptom, layer, hardware and stack (with a "you see X -> look under Y" table).

```sh
grep -rl "symptom:hang" incidents/                    # all hangs
grep -rl "symptom:deadline-exceeded" incidents/       # init / coordinator timeouts
grep -rl "hw:v4-64" incidents/ | xargs grep -l "layer:loader"
grep -rn "Generalizable rule" incidents/ | less       # skim every lesson
grep -rni "8476\|DEADLINE_EXCEEDED" .                 # search by exact error text
```

Search with the **exact error string** first (e.g. `rc=-6 open(/dev/accel`, `banner exchange`), then the tag.
Check [dead-ends/](dead-ends/) before trying an idea that "should obviously work".
Check [toolbox/](toolbox/) before writing a new harness, watcher, launcher or parity script.

## Hard rules

Placeholders: `YOUR_TPU_NAME`, `YOUR_ZONE`, `gs://YOUR_BUCKET`, and ssh targets `${POD_HOST_PREFIX}0..7` (one per worker).

1. **Never reboot or restart any TPU worker, and never run anything that might.** There is no per-worker reboot on
   a TPU slice: `gcloud ... simulate-maintenance-event --workers=0` restarted the whole slice (all 8 workers dark at
   once) and the queued resource had to be deleted and re-queued. Also forbidden on a slice you do not own alone:
   `queued-resources *`, `tpu-vm delete|update|simulate-maintenance-event|attach-disk`, stopping or restarting daemons
   or other projects' jobs. [ops-002](incidents/ops-pod-infra/002-maintenance-event-restarts-whole-slice.md),
   [proc-022](incidents/process-agents-evaluation/022-planning-agents-proposed-deleting-pod.md)
2. **Use one bucket in the same region as your TPU (`gs://YOUR_BUCKET`).** No recursive `ls`/`du`, no listing of big
   prefixes, no `rsync -d`/`--delete`, never through a gcsfuse mount for weights or listings. Ranged GETs and exact
   object paths only. Set a storage budget and check it before storing > 50 GB or > 10k objects.
   [ops/buckets-and-cost.md](ops/buckets-and-cost.md), [ops-011](incidents/ops-pod-infra/011-cross-region-egress-cost.md)
3. **Never put a whole checkpoint in one host's RAM.** One host's RAM runaway (274 GB on w0) made that worker
   unreachable and, with no per-worker reboot, cost the whole pod. Per-host loader budget, abort before 15 % free.
   [ops-001](incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md)
4. **Shared slice etiquette** (details in [ops/shared-pod.md](ops/shared-pod.md)):
   - do not touch other users' tmux sessions, venvs, services, CI runners or guard scripts;
   - one TPU process per host (flock); check `/dev/accel*` holders before launching; `rc=-6 open(/dev/accel*)` means
     the chip is held by someone else, not that your code is broken;
   - work under your own root (e.g. `/dev/shm/<project>`); remember tmpfs counts against a `user.slice` memory cap if
     there is one, and earlyoom prefers killing `python`;
   - no custom inter-host ports; only the ports already open (ssh and the TPU runtime ports 8470, 8471, 8474, 8476; see
     [hardware/v4-64-pod.md](hardware/v4-64-pod.md#8-network-and-ports));
   - agents in parallel workflows never touch the TPU: exactly one owner process per job.
   [mh-012](incidents/multihost-launch-runtime/012-chip-held-by-another-process.md),
   [ops-025](incidents/ops-pod-infra/025-shared-pod-co-tenants-hold-chips-and-ram.md)
5. **Treat the slice as rebootable by Google.** On-demand pods get maintenance reboots without warning: tmux, gcsfuse
   mounts and `/dev/shm` are wiped. Jobs must checkpoint, bootstrap idempotently from GCS by sha, and check `boot_id`
   before every launch. [ops-005](incidents/ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md)
6. **Usage discipline for long jobs** (see [ops/long-jobs-with-agents.md](ops/long-jobs-with-agents.md)):
   - launch long jobs **detached** (tmux/nohup on the host, or a background command), restartable and
     self-checkpointing;
   - write a short **handover file** (<= 80 lines: done / running where / how to check / next steps) and end your turn
     with a "pending" status instead of waiting;
   - **never leave a big agent context idle for more than ~4 minutes** (the prompt cache expires at ~5 min; a 300-500k
     context then re-caches in full). Waiting is a script that exits once on a state change, not an agent or a loop;
   - keep contexts small: `tail -n 20`, `grep`, `wc`, never `cat` big logs or JSON, never `tail -f`;
   - one writer per job; after a usage-limit pause, resume from the handover, do not restart.
   [proc-005](incidents/process-agents-evaluation/005-idle-agent-contexts-burned-usage-limit.md): 41M tokens of cache
   re-writes in one night of workflows
7. **No secrets or identifying data** in this repo or in any log you publish (see [CONTRIBUTING.md](CONTRIBUTING.md#no-secrets-no-identifying-data)).

## How to contribute a new incident

1. Copy [templates/incident.md](templates/incident.md) to `incidents/<category>/<NNN>-<short-slug>.md` (next free number).
2. Fill every field; give the id as `INC-<category-short>-<YYYY-MM-DD>-<slug>`.
3. Tags: at least one `symptom:`, one `layer:`, one `hw:`, one `stack:` tag (vocabulary in CONTRIBUTING.md).
4. Evidence: public `repo@sha` or URL, or `[private notes: <project>, <doc> §x]`, or `UNVERIFIED`. Label numbers
   measured / reported / estimate.
5. If the incident produced a reusable approach, add or update a page in `proven-paths/`; if it killed an idea, add a
   `dead-ends/` page; if it produced a script, add a `toolbox/` entry. Link them both ways.
6. Add one line to the category README table (and to a case study if one fits); rerun
   `python scripts/build_index.py` and `python scripts/check_links.py`.
7. Open a pull request from your fork (see [CONTRIBUTING.md](CONTRIBUTING.md#how-to-submit)).

Write it when the fix is fresh, even if short. A 15-line incident with evidence beats a perfect one never written.
