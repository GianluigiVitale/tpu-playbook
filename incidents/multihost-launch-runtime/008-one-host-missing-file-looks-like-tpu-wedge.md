---
id: INC-mh-2026-07-31-one-host-missing-file-looks-like-tpu-wedge
title: A file aged out of /tmp on some hosts; their workers died at load and the survivors' TPU init timed out ("SliceBuilder wedge")
date: 2026-07-30 / 2026-07-31
project: glm-5.x
tags: [symptom:hang, symptom:crash, layer:runtime, layer:loader, layer:infra, hw:v4-64, stack:jax, stack:libtpu, stack:vllm, stack:tpu-inference]
status: fixed
---

# A file aged out of /tmp on some hosts looked like a TPU wedge on the others

## Context
glm-tpu (GLM-5.2 on v4-64, vLLM + tpu-inference fork, compiled-DAG path), the 2-day E0 trace-capture saga,
2026-07-29..31. A reference manifest `/tmp/golden.json` had been distributed to all hosts on 2026-07-23.

## Symptom
A recurring "SliceBuilder wedge": runs died at TPU init on the surviving hosts, all evening. It looked like a wedged
TPU / leaked engine (which had also happened, see [009](009-crash-leaves-stale-processes-next-init-fails.md)).

## Root cause
systemd tmpfiles cleaned `/tmp/golden.json` (~7-day age-out) on some hosts. Workers with no manifest crashed at load;
the surviving hosts' TPU init then timed out waiting for the dead peers. Confirmed when restoring the file rank-matched
from GCS on all 8 hosts made the next capture work first try.

## How it was attacked
- What worked: following the cascade back to the first host-local failure.
- Dead ends: the saga ledger lists 6 root causes over 2 days (profiler cannot see the compiled-DAG decode; profiler
  server handle GC'd; server fd accept-then-reset after fork; hook on the wrong method; None-attach crash; aged-out
  manifests). Only the last one caused the wedge.

## Fix
Restore from GCS on all hosts; the mount keeper touches both manifests every 10 s. Later rule: runtime files live under
a project root on `/dev/shm` (not `/tmp`), inputs are checksummed per host in preflight, and each worker logs an
explicit "rank r failed: reason" before peers time out.

## Cost
"All evening" of failed captures [reported]; part of a 2-day saga.

## Generalizable rule
When surviving hosts time out at init, first look for the host that died at load and why; never keep run inputs in
`/tmp` on long-lived pod hosts, and checksum every input on every host in preflight.

## Evidence
- `glm-tpu` RESEARCH_LOG 2026-07-31 04:45 (`git show a7293fd9^:docs/RESEARCH_LOG.md` ~L7153-7170)
- `ergo-private/notes/h1-glm-family.md` item 18; `notes/LESSONS.md` §3 item 8
- Related: [007](007-host-local-failure-not-propagated.md), [009](009-crash-leaves-stale-processes-next-init-fails.md)
