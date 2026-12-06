---
id: INC-mh-2026-06-15-ray-workers-miss-custom-env
title: Custom env flags set in the driver shell never reached the Ray workers (A/B flips had no effect)
date: 2026-06-15 / 2026-06-17
project: deepseek-v4
tags: [symptom:crash, symptom:silent-failure, symptom:wrong-output, layer:launcher, layer:runtime, hw:v4-64, stack:vllm, stack:tpu-inference]
status: fixed
---

# Custom env flags never reached the Ray workers

## Context
DSV4-Flash 32-chip runs on v4-64, vLLM `RayDistributedExecutor` (`TPU_MULTIHOST_BACKEND=ray`), 2026-06-16..18.

## Symptom
`DSV4_*` flags set in the driver shell had no effect on the workers. First seen 2026-06-16 as a crash: with
`DSV4_DECODE_CACHE` only on the driver, the workers built the model without aux caches (`num_kv_cache_tensors=43`) and
decode fell into the prefill path: `concatenate ... (1,4,512) vs (0,4,512)`. For flags that only change numerics or
speed the same miss is silent (an A/B compares one configuration twice).

## Root cause
vLLM's Ray executor forwards only `VLLM_*` variables plus a fixed allow-list to workers. Confirmed by baking the flags
into the raylet env and seeing them take effect.

## How it was attacked
- What worked: put every project flag into the raylet environment at cluster launch.
- Dead ends: setting the flag in the driver shell.

## Fix
`scripts/launch_32chip.sh` bakes every `DSV4_*` flag into the raylet env (deepseek-v4-port
does the same for `JAX_SHARE_BINARY_BETWEEN_HOSTS`).
Consequence: an A/B needs two cluster launches.

## Cost
unknown

## Generalizable rule
Under Ray (or any executor that spawns remote workers), a custom env var reaches workers only if the launcher puts it
there. Log the effective value on each worker and fingerprint the env across hosts at init.

## Evidence
- [private notes: deepseek-v4-port] ("propagate DSV4_PALLAS_DECODE to the raylet env"), [private commits]
- [private notes: deepseek-v4-port] landmines; RESEARCH_LOG 2026-06-16 "PR-A rock (b) increment (iv)" (origin/main)
- `ergo-private/notes/playbook-src/deepseek.md` #12; `notes/k3-deepseek.md` §1 item 9
- Related: [004](004-stale-code-or-env-on-some-hosts.md), [ops 010](../ops-pod-infra/010-inter-host-ports-blocked-by-firewall.md)
