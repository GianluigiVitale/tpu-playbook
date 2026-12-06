---
id: INC-xla-2026-11-09-torch-xla-persistent-cache-never-deserializes
title: torch_xla / libtpu 0.0.17 persistent compile cache "hits" fail to deserialize and recompile every run
date: 2026-11-09 / open (worked around by disabling the cache)
project: other
tags: [symptom:recompile, symptom:slow, layer:compiler, hw:v4, stack:torch-xla, stack:libtpu, stack:xla]
status: wont-fix
---

# torch_xla / libtpu 0.0.17 persistent compile cache "hits" fail to deserialize and recompile every run

## Context
torch_xla on single v4 chips (another project on the shared pod), torch 2.8 / torch_xla 2.8.0, libtpu 0.0.17,
Python 3.10.

## Symptom
Every persistent-cache hit failed to deserialize and the program was recompiled; cache entries were ~170 MB each; every
run paid 1.5-4 min of compiles [reported].

## Root cause
libtpu 0.0.17 / torch_xla persistent-cache incompatibility (reported; exact mechanism unknown). Confirmed only by the
symptom (deserialize failure on every hit).

## How it was attacked
- What worked: measuring whether hits actually saved compile time.
- Dead ends: relying on the cache as configured.

## Fix
Cache off by default. A per-chip cache dir (`<cache-root>/chip<i>`) did work elsewhere: recompile ~20 s vs ~1 s cached
[reported].

## Cost
1.5-4 min of compile per run [reported].

## Generalizable rule
A "hit" that recompiles is a miss: count real hits AND compile time after a hit before relying on a persistent cache.

## Evidence
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- Related: [002](002-persistent-cache-zero-hits-on-followers.md), [007](007-excess-precision-drops-astype-rounding.md)
