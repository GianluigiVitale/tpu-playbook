---
id: PP-parallel-lanes-and-adversarial-review
title: Parallel investigation lanes (one host + branch each) merged once, with an independent adversarial review that tags every claim
projects: [deepseek-v4.1, qwen3.8-27b, glm-5.x, mxu-numerics]
tags: [layer:agent-workflow, layer:evaluation, hw:v4-64]
last-verified: 2026-10-26 (DeepSeek-V4.1 P0-P4); 2026-10-03 (Qwen3.8-27B analysis)
---

# Parallel lanes and adversarial review

## When to use
Agent-driven ports with several independent questions (kernel, loader, oracle, serving). Lanes cut wall time;
an independent review catches mistargeted fixes and overclaims before they cost pod time.

## Recipe
- Lanes: one host + one branch + one REPORT each; exactly one TPU job per host; agents in parallel workflows that are not
  the lane owner never touch the TPU.
- Each phase ends with a read-only REVIEW marking claims [V] verified, [E] estimated, UNVERIFIED or CONTRADICTED
  ([private notes: deepseek-v4-port]: 38-item two-verifier audit).
- Research phase via parallel investigators + a critic: Qwen ran 7 investigator reports synthesized into a KEEP/MODIFY/DROP
  matrix and route scores with an explicit numeric switch trigger ([private notes: Qwen3.8-27B], `docs/ANALYSIS.md`).
- Calibrate reviewers on a known-bad version first (round C0 must rediscover known defects); never trust a subagent's
  load-bearing claim without re-deriving it against source.
- Validation matrix: one serving config per worker, run in parallel ([serving matrix](serving-validation-matrix.md)).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| DeepSeek-V4.1 phases 0-4 | ~2 days as parallel lanes | reported | 2026-10-25..26 | [private notes: deepseek-v4-port] |
| Qwen critic catches before scale-out | latent tile halt (B4), prefix-on-by-default (B5), over-broad correctness claim | reported | 2026-10-03 | [private notes: Qwen3.8-27B] |
| GLM independent review | caught a mistargeted DCP fix (saved ~18 min pod time + a false validation) | reported | 2026-07-08 | [private notes: glm-5.x] (RESEARCH_LOG 2026-07-08 21:55); `ea8fe19c` is a later, separate review (t2j fix) |
| mxu self-review inflation | internal loops scored a draft 4/Accept; independent audit 2/5 | reported | 2026-10-08 (audit of the June draft) | `ergo-private/notes/k5-mxu.md` §3 item 17 |

## Pitfalls
- Two agents assigned the same item overwrote a live unit's script; agents with tools contended for the TPU twice.
  One writer per job, coordinate through lock files.
- Agent workflows idle-waiting on jobs burned the weekly usage limit ([ops/long-jobs-with-agents.md](../ops/long-jobs-with-agents.md)).

## Evidence
- `ergo-private/notes/playbook-src/deepseek.md` "Proven paths" (V4.1 lane + adversarial-review method)
- `ergo-private/notes/playbook-src/qwen.md` "Proven paths" 4, 13; `ergo-private/notes/playbook-src/glm.md` incidents 8, 42, 43
- `ergo-private/notes/playbook-src/mxu.md` P13
