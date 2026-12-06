# TPU porting playbook

Notes from porting and serving very large models on Cloud TPU (v4-64, v5e, v6e) with JAX, Pallas, vLLM-TPU and
tpu-inference. They were written in 2026 across seven projects: GLM-5.x, DeepSeek-V4, DeepSeek-V4.1, Qwen3.8-27B, a
Qwen v6e port, an MXU numerics study and Amazon Ergo (a 1.1T-parameter MXFP4 MoE). The Ergo engine is published
separately as **ergo-tpu-v4-64** (same author).

**Who it is for**: engineers and AI agents who port a large model to TPUs, get it correct, make it fast and keep it
running on a multi-host slice.

**What it is**: a record of what happened, not a procedure. Each page says what failed or worked, how we found out,
what it cost and the rule we kept. Hardware, software versions and dates matter, so check them before you reuse a
number.

## Start here

If you read only a few pages, read these:

1. [AGENTS.md](AGENTS.md#hard-rules): the hard rules for a shared slice (no reboots, no deletes, one TPU owner).
2. [checklists/new-port.md](checklists/new-port.md): what to settle before writing code for a new model.
3. [proven-paths/first-light-on-existing-serving-stack.md](proven-paths/first-light-on-existing-serving-stack.md): run
   the full model on an existing stack first; rewrite only what measurements condemn.
4. [checklists/parity-gates.md](checklists/parity-gates.md): how to decide that the TPU output is correct.
5. [hardware/v4-64-pod.md](hardware/v4-64-pod.md): measured topology and collective latency of a v4-64 pod.
6. [proven-paths/step-breakdown-before-tuning.md](proven-paths/step-breakdown-before-tuning.md): break the step down
   before you optimize a kernel.
7. [incidents/multihost-launch-runtime/001-single-host-on-slice-init-hang.md](incidents/multihost-launch-runtime/001-single-host-on-slice-init-hang.md):
   why one host of a slice hangs at init, and the env vars that fix it.
8. [incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md](incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md):
   how loading a checkpoint into one host's RAM froze a worker.
9. [ops/long-jobs-with-agents.md](ops/long-jobs-with-agents.md): running multi-hour jobs with AI agents without losing
   them.
10. [case-studies/amazon-ergo.md](case-studies/amazon-ergo.md): a complete port, from design to a server
    certified for correctness, in four days.

## Find an answer fast

Start from what you see, not from the table of contents.

1. **Search the exact error text.** Most incident pages quote it.
   ```sh
   grep -rn "rc=-6 open(/dev/accel" .
   grep -rn "DEADLINE_EXCEEDED" incidents/
   ```
2. **Look up the symptom in [INDEX.md](INDEX.md).** It lists every incident by symptom, layer, hardware and stack, and
   starts with a "you see X -> look under Y" table.
3. **Filter by tag.** Every incident has tags such as `symptom:hang`, `layer:loader`, `hw:v4-64`, `stack:pallas`.
   ```sh
   grep -rl "symptom:hang" incidents/
   grep -rl "hw:v4-64" incidents/ | xargs grep -l "layer:loader"
   ```
4. **Read the lessons only.** Each incident ends with a "Generalizable rule".
   ```sh
   grep -rn -A2 "## Generalizable rule" incidents/ | less
   ```
5. **Before you try an idea, check [dead-ends/](dead-ends/).** Before you write a new script, check
   [toolbox/](toolbox/).

| You need | Go to |
|---|---|
| Rules for a shared slice | [AGENTS.md](AGENTS.md#hard-rules), [ops/shared-pod.md](ops/shared-pod.md) |
| A plan for a new model port | [checklists/new-port.md](checklists/new-port.md) |
| Numbers that do not match the reference | [incidents/numerics-parity/](incidents/numerics-parity/), [checklists/parity-gates.md](checklists/parity-gates.md) |
| Help with a Pallas / Mosaic kernel | [incidents/kernels-pallas-mosaic/](incidents/kernels-pallas-mosaic/) |
| Slow compiles, recompiles, OOM at compile | [incidents/compiler-xla-compile/](incidents/compiler-xla-compile/) |
| A multi-host init hang or a dark host | [incidents/multihost-launch-runtime/](incidents/multihost-launch-runtime/), [ops/launch-and-recovery.md](ops/launch-and-recovery.md) |
| Weight loading, host RAM, HBM | [incidents/loading-checkpoints-memory/](incidents/loading-checkpoints-memory/) |
| Collective latency, mesh layout, throughput | [hardware/v4-64-pod.md](hardware/v4-64-pod.md), [checklists/perf-ladder.md](checklists/perf-ladder.md) |
| Long jobs driven by agents | [ops/long-jobs-with-agents.md](ops/long-jobs-with-agents.md) |
| Bucket rules and cost | [ops/buckets-and-cost.md](ops/buckets-and-cost.md) |

## What is in each section

| Section | What it holds |
|---|---|
| [incidents/](incidents/) | 225 failures, one file each: symptom, root cause, fix, cost and the rule to keep, in 9 categories. |
| [dead-ends/](dead-ends/) | 46 approaches that were tried and failed, with the reason and when to revisit. |
| [proven-paths/](proven-paths/) | 41 approaches that worked, with measured numbers and when they apply. |
| [toolbox/](toolbox/) | 134 launchers, guards, watchers, parity gates, profilers and loaders, grouped by function. |
| [checklists/](checklists/) | 5 short lists to run before a new port, a launch, a parity claim, perf work and a publication. |
| [case-studies/](case-studies/) | 7 project pages: goal, timeline, final numbers, lessons, links. |
| [hardware/](hardware/) | Facts per TPU generation (v4, v5e, v6e) and the measured v4-64 pod. |
| [ops/](ops/) | Running on a shared multi-host slice: etiquette, buckets and cost, launch and recovery, long jobs. |
| [templates/](templates/) | Templates for incidents, proven paths, dead ends and tools. |
| [scripts/](scripts/) | The INDEX builder and the link checker (Python 3, standard library only). |
| [INDEX.md](INDEX.md) | Every incident by symptom, layer, hardware and stack (generated). |

Incident categories: numerics-parity 23, kernels-pallas-mosaic 21, compiler-xla-compile 26, multihost-launch-runtime
17, loading-checkpoints-memory 24, collectives-sharding-perf 23, serving-api-engine 22, ops-pod-infra 30,
process-agents-evaluation 39. Numbers have gaps where duplicate reports were merged or an entry was withdrawn. Counts
are from the 2026-12-05 snapshot.

## Entry format

Every incident follows [templates/incident.md](templates/incident.md):

- **Front matter**: `id`, `title`, `date`, `project`, `tags: [symptom:*, layer:*, hw:*, stack:*]`, `status` (fixed,
  mitigated, open or wont-fix).
- **Context**: project, hardware, software versions.
- **Symptom**: the exact error text and the first, often wrong, guess.
- **Root cause**: and how it was confirmed.
- **How it was attacked**: what worked and what did not.
- **Fix**, **Cost**, **Generalizable rule**, **Evidence**.

Proven paths, dead ends and tools have their own templates in [templates/](templates/). Tool entries are
`## TOOL-<slug>` blocks with What / Path / Maturity / Caveats / Incidents / Evidence.

Conventions:

- Every number has a label: **[measured]** (a cited run produced it), **[reported]** (taken from a log or doc, not
  re-run) or **[estimate]**. It comes with hardware, software versions and a date.
- Dates are absolute (`2026-08-26`); times are UTC when known.
- Placeholders replace account-specific values: `YOUR_TPU_NAME`, `YOUR_ZONE`, `gs://YOUR_BUCKET`, ssh targets
  `YOUR_TPU_HOST-wN` / `${POD_HOST_PREFIX}N`, spot zones `zone-EU-a`, `zone-EU-b`, `zone-US-east`, `zone-US-central`,
  per-region buckets `gs://YOUR_EU_BUCKET`, `gs://YOUR_US_EAST_BUCKET`, other tenants' paths `COTENANT_*`; any other
  `YOUR_*` name (`YOUR_V6E_INSTANCE`, `YOUR_QR_NAME`, ...) is a placeholder too. The Ergo engine takes its hosts
  from `ERGO_HOSTS` (default `ssh:your-tpu-w0..w7`, or `gcloud:YOUR_TPU_NAME:YOUR_ZONE`).
- `w0`..`w7` are the eight hosts of a v4-64 slice, numbered by `TPU_WORKER_ID`.

### Evidence pointers

Every claim has an evidence pointer. The pointers were written against the author's working repositories and notes
and are kept as provenance:

- `ergo-tpu-v4-64/<path>`: a file in the public Ergo engine repository. Its history is fresh, so commit shas next to
  these paths do not resolve there.
- `ergo-private/...` and `notes/...`: the Ergo port's working notes. **Not public.**
- `[private notes: <project>]`: notes or files in one of the author's other project repositories. **Not public**; paths,
  branches and shas inside them are not published.
- `[private commit]`, `private commit`, `private branch`: a commit or branch in one of the author's private project
  repositories. **Not public.**
- `private history <sha>`: a commit in the Ergo engine's private working history. It is not in the public repository's
  fresh history.
- `fork commit`: a commit of the private tpu-inference fork. **Not public.**
- `glm-tpu` names the GLM engine repository, which is public (same author). Its cited shas resolve there; some cited
  branches live only in the private GLM paper repository, and commits found only there show as `[private commit]`. Shas cited for the MXU numerics study belong to that study's private repositories.
- A bare repo-relative path (`docs/...`, `tools/...`, `bench/...`, `scripts/...`) is in the working repository of the
  project named next to it, or else of the page's project. For Ergo, look in `ergo-tpu-v4-64`; for GLM, in `glm-tpu`;
  the other projects' repositories are not public.
- Upstream PRs, public libraries and public model ids are quoted as such and resolve.

Each page states the lesson and the numbers in its own words, so a pointer you cannot open does not stop you from
using it. New contributions use public pointers, `[private notes: <project>, <doc> §x]` or `UNVERIFIED`.

## Top 20 rules

These come from the "Generalizable rule" sections of the incidents. Each one recurred in more than one project, or
cost days or a pod. They are defaults to judge against: read the linked incidents to see where they came from.

**Shared slice and ops**

1. **There is no per-worker reboot on a TPU slice.** Never run maintenance/restart/delete/attach commands on a shared
   slice; agents never delete resources they did not create (allowlist in code). [ops-002](incidents/ops-pod-infra/002-maintenance-event-restarts-whole-slice.md),
   [proc-022](incidents/process-agents-evaluation/022-planning-agents-proposed-deleting-pod.md)
2. **Budget bytes per host before loading.** Never a whole checkpoint in one host's RAM; keep weights compact on host
   and expand on device after sharding; stream with ranged GETs from a same-region bucket, never through gcsfuse.
   [ops-001](incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md), [load-012](incidents/loading-checkpoints-memory/012-bf16-dequant-before-sharding-exceeds-host-ram-and-hbm.md),
   [load-013](incidents/loading-checkpoints-memory/013-gcsfuse-model-load-unusably-slow.md), [ops-013](incidents/ops-pod-infra/013-gcsfuse-listing-wedges-shell.md)
3. **Assume the machine disappears.** On-demand pods reboot without warning and spot VMs are preempted: idempotent
   jobs, state rebuildable from git + GCS by one command, check `boot_id`, upload raw evidence while the job runs.
   [ops-005](incidents/ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md), [ops-009](incidents/ops-pod-infra/009-pod-recreation-wipes-host-state.md),
   [ops-016](incidents/ops-pod-infra/016-spot-preemption-loses-work-and-env.md), [proc-026](incidents/process-agents-evaluation/026-raw-evidence-lost-with-hosts.md)
4. **One TPU process per host, owned and killable.** Check `/dev/accel*` and `/tmp/libtpu_lockfile` holders before
   launch (`rc=-6 open(/dev/accel*)` = chip held, not your bug); kill only recorded PIDs after an ownership check,
   never `pkill -f`. [mh-012](incidents/multihost-launch-runtime/012-chip-held-by-another-process.md),
   [mh-011](incidents/multihost-launch-runtime/011-orphaned-process-holds-chip-after-stop.md), [mh-013](incidents/multihost-launch-runtime/013-unscoped-kill-hit-wrong-process.md),
   [xla-025](incidents/compiler-xla-compile/025-aot-compile-holds-libtpu-lockfile.md)

**Multi-host launch and compile**

5. **Same code, same env, explicit init on every host.** Read back a code hash and effective-env fingerprint from every
   host and refuse on mismatch; pass coordinator, `num_processes`, `process_id` explicitly; take device ownership from
   JAX, never from hostnames. [mh-004](incidents/multihost-launch-runtime/004-stale-code-or-env-on-some-hosts.md),
   [mh-002](incidents/multihost-launch-runtime/002-distributed-init-needs-explicit-args.md), [mh-003](incidents/multihost-launch-runtime/003-worker-number-is-not-process-index.md)
6. **After any crash: verified-clean stop everywhere, full relaunch.** Never reuse a crashed cluster; when survivors
   time out, find the host that died first. [mh-009](incidents/multihost-launch-runtime/009-crash-leaves-stale-processes-next-init-fails.md),
   [mh-008](incidents/multihost-launch-runtime/008-one-host-missing-file-looks-like-tpu-wedge.md)
7. **No live compiles after READY.** AOT/precompile every serving program on real layouts, count backend compiles per
   step, keep one persistent compile cache per process on every host. [xla-001](incidents/compiler-xla-compile/001-serving-live-compile-launch-id-halt.md), [xla-002](incidents/compiler-xla-compile/002-persistent-cache-zero-hits-on-followers.md)
8. **Read the optimized HLO, fail on surprises.** Fail on "Involuntary full rematerialization", on weight all-gathers
   and full replication, and on bf16 all-reduces from a sharded contraction dim.
   [xla-009](incidents/compiler-xla-compile/009-involuntary-spmd-remat-logits-multihost-halt.md), [coll-011](incidents/collectives-sharding-perf/011-implicit-spmd-resharding-all-gathers-and-full-replication.md),
   [coll-012](incidents/collectives-sharding-perf/012-contraction-dim-sharding-adds-bf16-partial-allreduces.md)

**Performance**

9. **Topology first: collectives per token x measured latency is the decode floor.** Microbenchmark collectives on the
   exact slice (v4-64: single-axis small collectives ~13-38 us warm, ~31-47 us in a cold first run; all-32 ~53-56 us
   warm, 63-88 us cold; a design note had assumed 13 us; intra-host feature axis ~6-18 us device time), keep the hot
   axis inside one host, never span
   a latency-bound model over DCN.
   [coll-001](incidents/collectives-sharding-perf/001-tp32-decode-bound-by-tiny-global-combines.md),
   [coll-002](incidents/collectives-sharding-perf/002-dcn-psum-latency-floor-caps-decode.md), [coll-003](incidents/collectives-sharding-perf/003-collective-latency-estimate-3x-optimistic.md)
10. **Break the step down before tuning a kernel.** A decode kernel 1.4-4.3x faster at the core gave 1.000x end to end
    on 32 chips; classify the step into matmul / collective / copy / small-op first.
    [coll-022](incidents/collectives-sharding-perf/022-faster-kernels-no-end-to-end-gain-when-collective-bound.md),
    [coll-020](incidents/collectives-sharding-perf/020-fixed-per-step-overhead-copies-casts-tiny-ops.md)
11. **Time honestly.** Device time or an in-program slope, never wall clock around a synced call; real weights, not
    synthetic; record host load with every timing. [coll-018](incidents/collectives-sharding-perf/018-host-sync-and-profiler-distort-timings.md),
    [coll-017](incidents/collectives-sharding-perf/017-synthetic-weight-timings-invalid.md), [ops-028](incidents/ops-pod-infra/028-shared-host-load-distorts-step-time.md)
12. **v4 kernels: 16 MiB VMEM and no sub-bf16 MXU operands in Mosaic.** Widen fp8/int8 to bf16 in VMEM (or use XLA's
    fused s8 dot), admit every kernel by a real v4 compile at every bucket, treat VMEM estimates as lower bounds.
    [ker-005](incidents/kernels-pallas-mosaic/005-mosaic-e2001-fp8-int8-matmul-rhs-rejected-on-v4.md), [ker-007](incidents/kernels-pallas-mosaic/007-vmem-oom-v5-v6-sized-kernel-tiles-on-v4.md),
    [ker-008](incidents/kernels-pallas-mosaic/008-vmem-estimators-under-count-scoped-vmem-on-v4.md)

**Correctness**

13. **Measure the floor, then gate against it.** Correct = agrees with the fp32 reference except at measured near-ties
    (bf16 ulps at the logit magnitude, `<=`); no bitwise chases below the rounding floor (time-box to ~1 day).
    [num-002](incidents/numerics-parity/002-near-tie-flips-misjudged.md), [proc-003](incidents/process-agents-evaluation/003-bitexact-parity-below-floor.md)
14. **Fix the correctness authority and the gates before the data.** Reference, tie contract, thresholds and speed
    target committed on day 1; changing them mid-project cost weeks. [proc-004](incidents/process-agents-evaluation/004-correctness-authority-changed-midproject.md)
15. **CPU proves semantics, not TPU bits.** Interpret mode is not a TPU; validate every reduction, sharding or kernel
    refactor on metal with every sharded axis >= 2. [num-006](incidents/numerics-parity/006-cpu-reference-is-not-a-tpu-bitwise-oracle.md),
    [ker-017](incidents/kernels-pallas-mosaic/017-pallas-interpret-mode-differs-from-tpu.md), [coll-013](incidents/collectives-sharding-perf/013-narrowed-collective-axis-invisible-on-cpu.md),
    [xla-019](incidents/compiler-xla-compile/019-headsplit-shard-map-mislowering.md)
16. **Independent oracle on the real deployed weights.** The reference imports no engine code; weights taken from the
    engine undo every loader transform; a "bf16 sibling" checkpoint can be a different model.
    [proc-008](incidents/process-agents-evaluation/008-oracle-shares-code-with-engine.md), [load-004](incidents/loading-checkpoints-memory/004-raw-weight-extraction-ignored-loader-shard-reorder.md),
    [num-011](incidents/numerics-parity/011-bf16-sibling-checkpoint-is-a-different-model.md)
17. **Loads fail closed.** Assert params minus loaded = empty, checksum the full final state against a manifest, record
    layout params and source rev in every packed cache and refuse a mismatch: uninitialized weights do not crash.
    [load-007](incidents/loading-checkpoints-memory/007-partial-or-stale-weight-cache-served-silently.md), [load-001](incidents/loading-checkpoints-memory/001-fused-fp8-indexer-weight-zeroed-at-load.md),
    [ker-021](incidents/kernels-pallas-mosaic/021-stale-packed-tile-layout-decodes-silently-wrong.md)
18. **Gates fail closed and tests must be able to fail.** Expected count asserted, empty = INVALID, content checked
    (not row counts or finiteness), a known-bad mutant pushed through every gate.
    [proc-006](incidents/process-agents-evaluation/006-fail-open-gates.md), [proc-007](incidents/process-agents-evaluation/007-tests-that-cannot-fail.md),
    [serve-015](incidents/serving-api-engine/015-health-flags-green-on-garbage-tokens.md), [serve-016](incidents/serving-api-engine/016-done-markers-on-aborted-empty-arms.md)

**Process and agents**

19. **Close only with a mechanism or a replicated A/B.** A-vs-A control on every instrument; one clean run is not a
    fix; an agent's PASS is not evidence. [proc-009](incidents/process-agents-evaluation/009-root-cause-declared-from-one-clean-run.md),
    [proc-010](incidents/process-agents-evaluation/010-instrument-misread-as-signal.md), [proc-018](incidents/process-agents-evaluation/018-self-review-inflation.md)
20. **Agents do not wait and do not share a TPU.** No big context idle > ~4 min; long jobs detached with a handover file
    and a heartbeat from the work itself; one owner per TPU, one writer per job.
    [proc-005](incidents/process-agents-evaluation/005-idle-agent-contexts-burned-usage-limit.md), [proc-024](incidents/process-agents-evaluation/024-long-job-blindness-silent-hang.md),
    [proc-021](incidents/process-agents-evaluation/021-parallel-agents-contended-shared-hosts.md)

## Contributing

Corrections and new entries from other TPU projects are welcome: a diagnosed failure, a dead end, a measured recipe,
a tool.

1. Read [CONTRIBUTING.md](CONTRIBUTING.md): where each kind of page goes, the templates, the tag list, the evidence
   rules, and what must never be committed (secrets, account names, other people's data).
2. grep first: update an existing page rather than add a duplicate.
3. Before you open a pull request, run `python scripts/build_index.py` and `python scripts/check_links.py` (it must
   report `bad 0`), plus the scan in [scripts/README.md](scripts/README.md).

AI agents working in this repository: start at [AGENTS.md](AGENTS.md).

## Status

Snapshot released 2026-12-05; the working history is not included. Pages were written from 2026-12-02 onward from
notes kept during the projects, and are updated as new incidents come in.

## License, acknowledgements, disclaimer

Licensed under the Apache License 2.0 (Apache-2.0); see [LICENSE](LICENSE).

Research supported with Cloud TPUs from Google's TPU Research Cloud (TRC).

This is an independent project. It is not affiliated with, endorsed by or supported by Google, Amazon, or the authors
of the models and libraries it mentions. Model and product names belong to their owners. Measurements are from specific
hardware, software versions and dates; they are not vendor benchmarks.
