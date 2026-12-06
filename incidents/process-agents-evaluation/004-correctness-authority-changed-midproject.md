---
id: INC-proc-2026-09-05-correctness-authority-pivots
title: The correctness authority and the speed target changed four times mid-project
date: 2026-09-05 / 2026-09-11
project: glm-5.x
tags: [symptom:slow, layer:agent-workflow, layer:evaluation, hw:v4-64, stack:jax, stack:pallas]
status: mitigated
---

# The correctness authority and the speed target changed four times mid-project

## Context
GLM-5.2/5.3 FP8 greenfield native JAX/Pallas engine on the v4-64 pod (32 chips), August to September 2026. The owner
amended the rewrite spec (`glm-tpu-revolution.md`) in §21 to §26.

## Symptom
Four owner pivots, each making earlier work partly moot:
1. §21 (2026-09-05): exact bit-matching against the legacy engine was replaced by a cross-oracle statistical contract
   (see [003](003-bitexact-parity-below-floor.md)).
2. §24 (2026-09-07): the owner "explicitly rejects spending another two days on serial prompt processing". Prefill was
   the decode step called once per prompt token: 256K prefill took 8,152 s (32.2 tok/s), 128K about 2,800 s
   (45.5 tok/s) [reported]. A token-batched, layer-major prefill became required.
3. §25 (2026-09-09): the owner accepted the current speed and froze optimization to finish (2,034-token prefill
   31.95 s = 63.7 tok/s; decode p50 131.4 ms = 7.61 tok/s) [reported].
4. §26 (2026-09-11): the correctness authority switched to official model-card task quality (GPQA-Diamond, AIME2026)
   with a pre-registered protocol. No more FP64 reconstruction campaigns only to explain a bit difference.

## Root cause
The quality authority, the near-tie contract, the prefill design and a speed target were not fixed on day 1, so weeks
of work optimized criteria that were later dropped. Confirmed from the amendment texts.

## How it was attacked
- What worked: each pivot was written down as a numbered spec amendment, so later work had one current authority.
- Dead ends: unknown beyond the items above.

## Fix
Procedure. The release path (13.57 tok/s single chat [reported]) came after the pivots, from a perf campaign on the
frozen WS32 path.

## Cost
"Weeks" [reported, `METHODOLOGY.md` §1.1]. Exact figure unknown.

## Generalizable rule
On day 1, commit the quality authority (card protocol plus an oracle with a statistical contract), the near-tie
contract, the prefill design (never decode-per-token) and a written speed target with a pre-planned "accept and finish"
exit.

## Evidence
- `git -C glm-tpu show archive/research-20260922:docs/glm-tpu-revolution.md` §21, §24, §25, §26
- `ergo-private/notes/k1-glm-main.md` §A3; `ergo-private/notes/METHODOLOGY.md` §1 (GLM row), §1.1; `ergo-private/notes/LESSONS.md` §8 #1
- Related: [003](003-bitexact-parity-below-floor.md), [../../case-studies/glm-5.x.md](../../case-studies/glm-5.x.md), [../../checklists/new-port.md](../../checklists/new-port.md)
