---
id: INC-proc-2026-10-08-stale-docs-misled-agents
title: Stale handoffs, banners and agent files misled later agents
date: 2026-10-08 (audit, mxu-numerics) / open as a class
project: mxu-numerics, deepseek-v4, glm-5.x
tags: [symptom:wrong-output, layer:agent-workflow, hw:v4-64, hw:v5e, hw:v6e, stack:git]
status: mitigated
---

# Stale handoffs, banners and agent files misled later agents

## Context
Repos where each agent session leaves HANDOFF, SESSION_OVERVIEW, NEXT-SESSION-PROMPT, REPORT or AGENTS.md files, and the
next session starts by reading them.

## Symptom
| Where, when | What was stale |
|---|---|
| mxu-numerics, by 2026-10-08 | June-era HANDOFF, SESSION_OVERVIEW, NEXT-SESSION-PROMPT and REPORT files with wrong claims, dead VM recipes (v5e-16 override, `~/vllm-env`, bucket cron) and superseded numbers. The audit found 187 stale or hazardous items (OP = operational hazard, STALE = misleading). |
| deepseek-v4-port (v5e / v6e ports) | Untracked `AGENTS.md` naming branches `v5e-port` / `v6e-port` that do not exist on GitHub. |
| DSV4, June 2026 | Handoff framing of the MMLU drop ("head-TP accuracy bug") was wrong and had to be re-derived against source; the rule recorded was "Re-derive, don't trust banners". A later 6-agent package audit found stale banners among 21 issues. |
| GLM | `origin/main` (`6dcb3e42`, 2026-10-13) was newer than the local `main` checkout that later readers used. |

## Root cause
State changed but old documents were not marked, and no single file was declared authoritative. Confirmed by the stale
doc audit (mxu-numerics) and by re-derivation against source (DSV4).

## How it was attacked
- What worked: a full stale-doc audit; re-deriving handoff claims against source before acting.
- Dead ends: unknown.

## Fix
[private notes: mxu-numerics]; one-line SUPERSEDED banners on history docs, anchor-safe
(`a40c949`); `CLAUDE.md` declared authoritative with a role-based reading order and an explicit list of history docs
that lose to it; `ERRATA.md` for every wrong number; JSON gets a `<name>.SUPERSEDED.md` sidecar.

## Cost
Unknown in hours. DSV4: part of about 2 days on a wrong hypothesis (see [009](009-root-cause-declared-from-one-clean-run.md)) [reported].

## Generalizable rule
When state changes, banner the old handoffs immediately; keep one always-loaded authoritative file and an errata file;
treat any handoff or AGENTS.md claim as unverified until re-derived against source, git remotes or a run.

## Evidence
- [private notes: mxu-numerics] §3; [private notes: mxu-numerics]
- `ergo-private/notes/u2-other-repos.md` §0; [private notes: deepseek-v4-port] LATEST-7, LATEST-13
- `ergo-private/notes/k1-glm-main.md` header (path keys: `OM` newer than local main)
- `ergo-private/notes/playbook-src/mxu.md` §33; `ergo-private/notes/k3-deepseek.md` §3 item 1, §6; `ergo-private/notes/k5-mxu.md` §6
- Related: [019](019-source-read-claims-treated-as-facts.md), [../../AGENTS.md](../../AGENTS.md)
