---
id: INC-proc-2026-06-18-publication-overclaims
title: Commit messages, READMEs and papers claimed more than the evidence showed
date: 2026-06-18 (first seen, DSV4) / open as a class
project: deepseek-v4, glm-5.x, mxu-numerics
tags: [symptom:wrong-output, layer:evaluation, layer:agent-workflow, hw:v4-64, hw:v5e, hw:v6e, stack:jax, stack:vllm]
status: mitigated
---

# Commit messages, READMEs and papers claimed more than the evidence showed

## Context
Status lines, commit titles, READMEs and paper text written by agents during and after ports. Each claim below had to
be withdrawn or reworded.

## Symptom
| Where, when | Claim | Correction |
|---|---|---|
| DSV4, 2026-06-18 | "KEYSTONE COMPLETE" after one n=20 pass | n=100 halted; "chain mitigates but does NOT fix the worker-3 race" ([private commit]). |
| DSV4 publication, 2026-06-20 | agieval delta vs full AGIEval; a 0-shot row recorded as 5-shot | Relabelled `agieval_en_mc` with no delta ([private commit]); found by a 6-agent package audit (21 issues). |
| mxu-numerics, June 2026 | "batch changes MXU order, the same lever as cross-generation", "probe-confirmed" | The probe's order differs only between M=1 and M>=8; tpu-inference pads linear inputs to M>=16, so M=1 never runs in serving (ERRATA E7). |
| mxu-numerics, Oct 2026 | Replicate runs on a "different physical machine" | GCP does not guarantee new hardware on re-create; identical node names hide new GCE ids. Wording now "independently re-provisioned instance". |
| GLM README, Oct 2026 | Sparse-attention kernel "copies only aligned tiles around the selected rows into on-chip memory"; "fused"; "pod"; GSM8K "96.1 %" | The shipped decode gathers with `jnp.take`, zeroes non-owned rows, psums a [2048 x 640] BF16 block; "No `make_async_copy` exists under glm_tpu/". GSM8K reworded to "an unplanned 770-question ordered prefix, not a benchmark score". |

## Root cause
Wording was written from intent or memory and not checked against the code, the data or the hardware identity log.
Confirmed by claim-vs-code and claim-vs-data audits.

## How it was attacked
- What worked: a README claim-vs-code audit (grep for the claimed primitive), a serving-shape HLO dump before
  extrapolating a microbenchmark (`scripts/hlo_dump_vllm.sh`), a per-instance identity JSON, mock reviewers.
- Dead ends: none recorded.

## Fix
- Claims ledger (each claim to receipts, macros, status, fallback wording); every printed number is a macro from
  sha-pinned receipts; a submission checker with forbidden phrases ("bit-exact" within 40 characters of a non-100 %
  number, "first", "prove", "pod") and a positive control that must FAIL on the known-bad commit.
- Identity JSON per instance (`040004a`): `tpu-vm describe`, physicalHost, GCE id, `jax.devices()` ids and coords,
  `lspci -vv`.
- GLM README corrected at `origin/main` `6dcb3e42`.

## Cost
Retracted claims and re-review rounds [reported]; hours unknown.

## Generalizable rule
Every claim in a commit title, README or paper cites the file:line, receipt or identity log that supports it; grep the
code for each claimed primitive before publishing, and state machine-identity claims only from a logged identity.

## Evidence
- [private notes: deepseek-v4-port] LATEST-13
- [private notes: mxu-numerics] E7; [private notes: mxu-numerics] FINAL DECISION
- `git -C glm-tpu show 6dcb3e42` (origin/main README correction)
- [private notes: glm-5.x] "Refusals", `tools/check_release.py` (as cited in `ergo-private/notes/k2-glm-research.md` §6); [private notes: mxu-numerics] §8
- `ergo-private/notes/playbook-src/deepseek.md` §14, §27; `playbook-src/mxu.md` §20, §37; `ergo-private/notes/k1-glm-main.md` §F item 1; `ergo-private/notes/k3-deepseek.md` §6
- Related: [018](018-self-review-inflation.md), [009](009-root-cause-declared-from-one-clean-run.md), [../../checklists/publish.md](../../checklists/publish.md)
