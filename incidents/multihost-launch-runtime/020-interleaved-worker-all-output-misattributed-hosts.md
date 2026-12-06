---
id: INC-mh-2026-07-08-interleaved-worker-all-output-misattributed-hosts
title: Crash triage over gcloud --worker=all interleaved 8 output streams and blamed the wrong host
date: unknown (before 2026-07-08) / 2026-07-08 (triage round-6 fix documented)
project: glm-5.x
tags: [symptom:wrong-output, layer:launcher, layer:evaluation, hw:v4-64, stack:gcloud]
status: fixed
---

# Crash triage over gcloud --worker=all interleaved 8 output streams and blamed the wrong host

## Context
glm-tpu crash triage on the v4-64 (8 hosts), vLLM + tpu-inference, flight recorder per worker. `scripts/triage_crash.sh`
fetched per-host flight-recorder files to find the halted host after multi-host core halts.

## Symptom
False "NO flight data" and false "diverged" rows for hosts: the report misattributed which worker diverged.

## Root cause
`gcloud ... --worker=all` writes the 8 hosts' streams to one shared stdout, interleaved; the old awk parser attributed
lines to the wrong host. Also: a mid-collective halt leaves all peers at the same step (sync; +1 async), so a low
per-host step spread does not exonerate anyone.

## How it was attacked
- What worked: per-worker output files and remote per-line host tags.
- Dead ends: parsing the shared stdout.

## Fix
Round-6 `triage_crash.sh`: fetch with `--output-directory` into per-worker files plus remote per-line host tags; print
the sync/async step-attribution rule in the header; per-host `ts` and a recorder-death mark distinguish a dead recorder
from a dead worker.

## Cost
unknown

## Generalizable rule
Never parse multi-host output from one shared stream: fetch each host's logs into its own file, tag every line with
the host, and report the first fatal timestamp per host.

## Evidence
- `glm-tpu` `git show 6431dda0:docs/10-observability.md` "Crash triage" row L16 and step-spread rule L36, L128 (commit dated 2026-07-08)
- `ergo-private/notes/h2-moe-qwen.md` §1.9; `notes/h1-glm-family.md` item 31; `notes/LESSONS.md` §3 item 19
- Related: [xla 001](../compiler-xla-compile/001-serving-live-compile-launch-id-halt.md), [009](009-crash-leaves-stale-processes-next-init-fails.md)
