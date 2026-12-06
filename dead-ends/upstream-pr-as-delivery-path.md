---
id: DE-upstream-pr-as-delivery-path
title: Depending on upstream tpu-inference / vLLM PRs to deliver a working model on time
date: 2026-09 .. 2026-12
projects: [qwen-flash-v6e, qwen3.8-27b]
tags: [layer:serving, layer:agent-workflow, stack:vllm, stack:tpu-inference]
verdict: parked (contribute, but never block on it)
---

# Upstream PR as the delivery path

## The idea
After the v6e spot pod disappeared (qwen-flash-v6e), redirect the fixes into upstream PRs so the stock stack supports the model.

## What was tried
PRs from a public fork-network repo.

## Why it failed
- An outside contributor cannot trigger CI: the PR waits for a `ready` label.
- A private `tpu-inference` repo is not a GitHub fork, so PRs had to come from a separate fork-network repo.
- Upstream model support lags: vLLM main gates Qwen4Exp on TPU; the tpu-inference LKG predated the model.
- Still unmerged after ~3 months.

## Cost
Calendar time; the model was not served from this route. [reported]

## Revisit only if
You have a maintainer sponsor. Ship with a pinned stack plus an anchored overlay
([proven](../proven-paths/anchored-overlay-on-stock-vllm-tpu.md)) and upstream in parallel.

## Evidence
- `ergo-private/notes/playbook-src/qwen.md` incidents A19, C1-C3; "Dead ends"
- `ergo-private/notes/k4-qwen.md` §4c
