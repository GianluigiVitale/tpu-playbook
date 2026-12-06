---
id: DE-xprof-utilization-and-v5e-counters
title: Relying on XProf utilization viewer / overview MXU %, hardware counters and power on v5e (and big power traces on v6e)
date: 2026-10-21/22
projects: [mxu-numerics]
tags: [layer:evaluation, hw:v5e, hw:v6e, stack:xla, stack:libtpu]
verdict: dead on these VMs (libtpu 0.0.44, xprof 2.23.1)
---

# XProf utilization, counters and power on v5e

## The idea
Use XProf's utilization viewer, overview MXU %, perf counters and power readings to explain cost differences.

## What was tried
XProf captures on v6e and v5e (incl. native 4-host v5e).

## Why it failed
- v5e: 122/122 counter captures empty; 60/60 power sessions without a meter.
- Utilization viewer / overview MXU % unusable on these VMs.
- v6e: one run had no energy because power traces (~224 MB) exceeded a 200 MB parse cap (fixed later, `596aa67`); power
  needs `tpu_power_trace_level: 2`.
- The `tpu_*_perf_counter_sampling_options` protos were never tried.

## Cost
Part of the XProf lane, ~2 days. [reported]

## Revisit only if
A new xprof/libtpu exposes counters on v5e, or try the perf-counter sampling protos. Do one probe capture per generation
before designing an experiment around a metric; record `availability[gen]` instead of silently missing fields. Device-time
op breakdowns from XPlane do work ([proven](../proven-paths/step-breakdown-before-tuning.md)).

## Evidence
- `ergo-private/notes/playbook-src/ops-infra.md` incident 38; `ergo-private/notes/playbook-src/mxu.md` incident 28; "Dead ends"
- [private notes: mxu-numerics]
