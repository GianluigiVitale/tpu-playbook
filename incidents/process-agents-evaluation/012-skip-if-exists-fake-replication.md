---
id: INC-proc-2026-06-02-skip-if-exists-fake-replication
title: "Skip if output exists" turned a re-judge of old outputs into a claimed replication
date: 2026-06-02 / 2026-10-08 (found in audit, ERRATA E1/E2)
project: mxu-numerics
tags: [symptom:wrong-output, symptom:data-loss, layer:evaluation, hw:v5e, hw:v6e, stack:vllm]
status: fixed
---

# "Skip if output exists" turned a re-judge of old outputs into a claimed replication

## Context
mxu-numerics Exp1 (safety judge over vLLM-TPU generations). Commit `0ddadc0` (2026-06-02): "within-hardware
null REPLICATES at N=64 (2x power)" on v5e, after an N=32 run on v6e.

## Symptom
- Table 4 of the paper draft showed one dataset twice.
- The "v5e N=64" files held 32 samples per prompt (`max(sample_idx)` = 31), the same 16,768 keys as the v6e files,
  identical `n_output_tokens`, and the "N=64" job took 12 minutes.
- A later "reconstruction" (`895ed71`) read the overwritten files and duplicated the panel again (ERRATA E2).
- Found only by the October 2026 independent audit, which scored the paper 2/5.

## Root cause
`scripts/run_exp1_jobench.sh` skips generation when the output file exists. The job therefore only re-judged the v6e
N=32 generations and overwrote the verdict files. A v6e N=32 source JSON was also overwritten by a v5e rerun.
Confirmed by the telltales above (sample index, key overlap, token counts, wall time).

## How it was attacked
- What worked: comparing sample counts, key sets and wall time between the two runs; restoring the true panel from git.
- Dead ends: the "reconstruction" from the overwritten files.

## Fix
True panel restored from `f7b214b` ([private notes: mxu-numerics], `tests/test_oracle_panels.py`). The numbers
ledger refuses tables with two identical panels ([private notes: mxu-numerics]). An external auditor made data retention an
approval condition: immutable timestamped run paths, raw upload before any rerun, a per-run manifest (commit, config,
output path).

## Cost
A headline claim, its caption, the limitation text and a derived difference-in-differences analysis were withdrawn; the
audit drove a full re-run on a new stack [reported].

## Generalizable rule
"Skip if exists" must check that the existing file matches the requested config (N, hardware, commit), raw verdicts are
never overwritten (write new paths), and every replication claim asserts sample counts and key overlap from the data,
not from the commit message.

## Evidence
- [private notes: mxu-numerics] E1, E2; [private notes: mxu-numerics]
- [private notes: research-program] (audit-fixes note, item O6) and [private notes: review build] banner (as cited in `ergo-private/notes/k6-ops.md` §2(c))
- `ergo-private/notes/playbook-src/mxu.md` §16; `playbook-src/ops-infra.md` §32; [private notes: shared-pod infra] §2(c)
- Related: [011](011-comparator-analysis-bugs-flipped-claims.md), [018](018-self-review-inflation.md), [026](026-raw-evidence-lost-with-hosts.md), [../../checklists/publish.md](../../checklists/publish.md)
