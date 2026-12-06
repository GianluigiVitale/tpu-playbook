---
id: INC-<category-short>-<YYYY-MM-DD>-<slug>
title: <one line: what broke, in symptom words>
date: <YYYY-MM-DD first seen> / <YYYY-MM-DD resolved or "open">
project: <your project name, or an existing case-study name (glm-5.x, deepseek-v4, amazon-ergo, ...)>
tags: [symptom:<...>, layer:<...>, hw:<...>, stack:<...>]
status: <fixed | mitigated | open | wont-fix>
---

# <title>

## Context
What was being done, on which hardware/topology, software versions (jax, libtpu, engine), model and config.

## Symptom
What was observed. Exact error text in a code block. What it looked like it was (the misleading first guess).

## Root cause
The actual cause, as confirmed. Say how it was confirmed (bisect, minimal repro, A/B, log line).

## How it was attacked
- What worked: <the steps that found it, in order>
- Dead ends: <hypotheses tested and rejected, with the test that rejected each>

## Fix
The change (code/config/procedure), with sha. If mitigated only, what remains.

## Cost
Wall-clock lost, TPU hours, money, data lost, usage-limit tokens. Label [measured]/[reported]/[estimate].

## Generalizable rule
One or two sentences another project can apply without reading the rest.

## Evidence
- `<repo>/<path> @ <sha>`
- `<doc path> §<section>`
- Related: <links to proven-paths/, dead-ends/, toolbox/, other incidents>
