# toolbox/

This is a list of the scripts, harnesses, kernels and modules that already exist from earlier TPU ports. Before you
write a new launcher, waiter, parity script or profiler parser, look here. Often something already does the job and
was hardened by an incident.

Built 2026-12-02 from the "Tooling inventory" sections of the author's working notes; every path was checked on disk
that day (`test -e` for working trees, `git cat-file -e <ref>:<path>` for branches and commits). Entries added or
changed up to 2026-12-05 were checked when added. A path that could not be confirmed is marked `UNVERIFIED`. **Only the `ERGO` tools (in the `ergo-tpu-v4-64` engine
repository) and the `GLM` tools in `glm-tpu` are public**; GLM commits that exist only in the private paper repository
show as `[private commit]`. The others are listed as patterns to copy, with enough detail to rebuild them.

## Index by function

| File | Covers |
|---|---|
| [launch.md](launch.md) | multi-host launchers, staging a pinned tree, remote helpers, env scrub, the Ray-free SPMD executor |
| [guards-preflight.md](guards-preflight.md) | safe-target guard, bucket guard, idle/busy probes, preflight, launch policy, RAM/disk/OOM guards, pre-registration gate |
| [watch-wait.md](watch-wait.md) | state-change waiters that exit once, heartbeats, out-of-band monitors, status one-liners |
| [recovery-janitors.md](recovery-janitors.md) | idempotent resume and rehydration, job queues and chains, crash triage, chip-holder hygiene, disk janitors, backups |
| [compile-hlo.md](compile-hlo.md) | CPU AOT against the v4 topology, location-free program fingerprints, graph-equivalence harness, census property tests, HLO census and admission, compile observer, persistent compile cache, LLO K-order parser |
| [parity-gates.md](parity-gates.md) | oracles, per-op and per-layer parity harnesses, token gate, ulp-matched noise null, gate judges, batch and long-context tests, array comparers |
| [observability-profiling.md](observability-profiling.md) | flight recorder, perf_step, XPlane parsers, xprof harnesses, env-gated fork instruments, receipts |
| [kernels.md](kernels.md) | MXFP4 `gmm_fp4`, FP8 grouped matmul, sparse MLA, attention kernels, order-pinned kernels, kernel repro/bisect kits |
| [loaders.md](loaders.md) | checkpoint census, staging to GCS, packers (compare-seal), stream loaders, ranged-GET loaders, dtype patches |
| [serving.md](serving.md) | engines and their OpenAI servers, chat UIs, routers and fleets, overlay patchers, deterministic generation, API test suites |
| [benchmark-eval.md](benchmark-eval.md) | collective microbenchmarks, kernel and decode benches, eval harnesses, numbers ledgers, provenance, artifact reproducers |

## How to read an entry

Every entry has these fields:

- **What**: what the tool does.
- **Path**: `<repo key> <path> @ <branch> <sha>` (repo keys in the table below).
- **Maturity**: one of the three levels below.
- **Caveats**: known traps.
- **Incidents**: related incidents.
- **Evidence**: where the facts come from.

Maturity levels:

- **production**: used in real runs, more than once, and the results were relied on.
- **research**: study-grade or single-campaign. It worked for its question, and is not hardened for reuse.
- **prototype**: written, but not proven on hardware, or not committed.

Number labels: `[measured]` means the cited run produced the number. `[reported]` means the number is taken from a
doc or log and was not re-run here. `[estimate]` is an estimate.

Incident references use the form `glm #15`, meaning incident 15 in the author's GLM working notes (not public).
The clusters are `glm`, `deepseek`, `qwen` (ids such as A2, B4, D5), `mxu` and `ops-infra`. When an `incidents/`
page exists for the same event, prefer that page.

## Repository keys

| Key | What it was | Public? |
|---|---|---|
| ERGO | the Amazon Ergo engine (`ergo_tpu/`, `scripts/`, `tests/`) | **yes**: `ergo-tpu-v4-64` (fresh history; private shas in entries do not resolve there) |
| GLM | GLM-5.2/5.3 FP8 native JAX/Pallas engine, 32 chips on the v4-64 (`glm-tpu` and the GLM paper repository) | **yes** for `glm-tpu` (some cited branches and shas live only in the paper repository); the paper repository: no |
| HE, JG | harness study tooling (CPU-vs-TPU fault study, AOT harness) | no |
| W20 | guarded launcher and independent bitwise re-check | no |
| MOE | DeepSeek-V4-Flash and V4.1-Flash on v4 | no |
| FORK | a private fork of tpu-inference (GLM-5.2, DSV4, DSV4.1 branches) | no |
| Q27 | Qwen3.8-27B on v4-64: stock vllm-tpu 0.30.0 plus an overlay | no |
| QT | Qwen3.8-Flash-Next-FP8 on v6e-8 (paused; anti-pattern for process) | no |
| QPR | upstream tpu-inference PR candidates | no |
| SD, ART | MXU-drift study (vLLM-TPU serving on v5e/v6e) and its reproduction package with a CPU reproducer | no |
| SPOT | spot-automation: spot control plane, GLM watcher and autorun launcher (PowerShell + bash) | no |
| CT | a co-tenant project on the shared pod (single-chip harness patterns) | no |
| DS | study-a controller (vLLM-TPU on v5e) | no |
| HB, GSV | small side projects (heartbeat helper; GPU serving supervisor pattern) | no |

GLM (`glm-tpu`) entries keep their paths and commit ids as case-study evidence; GLM commits that exist only in the
private paper repository show as `[private commit]`. The MXU-drift keys (SD, ART, LF) keep some commit ids (for
example `main c9336302`) but show their paths as `[private notes: mxu-numerics]`. For the other non-public keys
the repository paths and commit ids are not published; entries show `KEY [private notes: <project>]` instead. File names from the author's side projects (SPOT, DS, HB, GSV) and from the co-tenant (CT) are replaced by a
short description of what the script does.
Path keys in the entries: `LF` = the MXU-drift worktree, `V41:` = the MOE port branch, `MAIN:` = MOE main,
`ARCH:` = a GLM archive branch.

## Rules for using anything here on a shared slice

- Read [../ops/shared-pod.md](../ops/shared-pod.md) and the hard rules in [../AGENTS.md](../AGENTS.md) first.
  Several tools here were written for spot v5e/v6e and **create or delete queued resources**. Never point them at
  `YOUR_TPU_NAME`. `Assert-SafeTarget` exists to refuse exactly that.
- A tool's paths, buckets and hostnames come from the project it was written for. Before you run it, re-target it to
  `gs://YOUR_BUCKET` and `/dev/shm/<project>`.
- Anything that imports libtpu, even a CPU-only AOT compile, holds `/tmp/libtpu_lockfile`. Do not run it on a host
  while a TPU job is live there.
- To add a tool, use the entry format in this directory. The per-tool template is
  [../templates/tool.md](../templates/tool.md). Link the entry to its incident pages.
