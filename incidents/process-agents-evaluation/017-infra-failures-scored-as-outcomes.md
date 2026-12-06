---
id: INC-proc-2026-07-11-infra-failures-scored-as-outcomes
title: Infrastructure failures and co-tenant load were recorded as model or engine outcomes
date: 2026-07-11 (first seen, GLM) / open as a class
project: glm-5.x, qwen3.8-27b, mxu-numerics
tags: [symptom:wrong-output, symptom:crash, layer:evaluation, layer:infra, layer:storage, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:vllm]
status: mitigated
---

# Infrastructure failures and co-tenant load were recorded as model or engine outcomes

## Context
Long experiment campaigns on shared hosts (v4-64 pod, spot v5e/v6e) where full disks, lost inputs, other jobs and
agents change the result. The danger is that these runs are counted as verdicts.

## Symptom
| Where, when | What was recorded | What happened |
|---|---|---|
| GLM July 2026 (at least 7 disk-full incidents) | Model or engine failures | w-4 held 55 GB of dump archives, its raylet died on 14 relaunches, probes INFRA-failed for 4 h; the disk was degrading during gate2's failure window, which confounded the "engine lottery" hypothesis. w-2 `/tmp` held ~17 GB of small dumps (7/8-node join failure). |
| GLM, 2026-07-13/17 | Draw 3 failure | A forensics agent ran a `git` checkout on w2 during engine init (see [021](021-parallel-agents-contended-shared-hosts.md)). |
| GLM harness study, 2026-10-15 | `engine_error` | Backend-init failures, wrong device counts, and lost inputs: the host-RAM `/dev/shm` models directory emptied under a running session (log entry). A kernel OOM thrash window (load 2,000 on 112 CPUs, 78 OOM kills). |
| Qwen 27B v4 | Benchmark numbers | Benchmarks that overlapped another benchmark on the same server; one c64 run had p99 TTFT 6.5 s from runtime compiles without warm-up. |
| mxu-numerics SERV-01, Oct 2026 | Completed serving arms | Aborts and empty outputs, probably from an unscoped reaper in a concurrent CPU test suite (not proven; see [006](006-fail-open-gates.md)). |

## Root cause
No rule separated INFRA failures from outcomes before a run counted, and inputs and host state were not checked around
each run. Confirmed by disk forensics (`sudo du -xsh` plus prefix counting), device-count checks and input fingerprints.

## How it was attacked
- What worked: explicit void rules, input fingerprints before and after each run, an append-only quarantine list,
  idle/busy checks before benchmarks.
- Dead ends: interpreting the gate2 failures as engine evidence while the disk was failing.

## Fix
- GLM: `scripts/disk_watchdog.sh` (15 GB floor; a failed poll is an ssh transient, escalated after 5 in a row),
  `scripts/dump_archiver.sh`, gate-class runs unarmed, disk-related runs tagged INFRA and never counted as verdicts.
- Harness study: an infra reason (device count != class chips, `Unable to initialize backend`, `TPU initialization
  failed`, capped init hang) voids the result and it is re-measured; `h7gt inputs` / `h7gt void --inputs`; bad sessions
  go to `quarantine.json`, nothing deleted.
- Qwen 27B: overlapping benchmarks deleted; `bench_serve.sh` takes a flock, refuses if `/metrics` shows running
  requests, warms up first.

## Cost
GLM: many hours plus one confounded hypothesis [reported]. Others: unknown.

## Generalizable rule
Classify every failed or odd run as INFRA or OUTCOME by written rules (device count, init messages, disk, host load,
input fingerprints) before it counts; refuse to benchmark on a busy server or host; void, re-measure and quarantine
instead of deleting.

## Evidence
- `glm-tpu` @ `a10782a6`, `75773040`, `e5a38207`, `18edf505`, `8f3d9d35`, `c2a07303`, `0dc64484`; RESEARCH_LOG 2026-07-11 11:20, 07-13 15:40
- [private notes: glm-5.x]; [private notes: glm-5.x decision log]
- [private notes: Qwen3.8-27B] (as cited in `ergo-private/notes/k4-qwen.md` §1d item 7)
- `ergo-private/notes/playbook-src/glm.md` §15, §43; `ergo-private/notes/k2-glm-research.md` §3; `ergo-private/notes/k5-mxu.md` §3 item 1
- Related: [010](010-instrument-misread-as-signal.md), [../ops-pod-infra/](../ops-pod-infra/), [../../ops/shared-pod.md](../../ops/shared-pod.md)
