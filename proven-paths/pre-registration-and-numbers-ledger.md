---
id: PP-pre-registration-and-numbers-ledger
title: Pre-register predictions and gates before data, generate every published number from committed JSON, and judge fixes by categorical (bitwise) criteria
projects: [mxu-numerics, glm-5.x, deepseek-v4.1, study-a]
tags: [layer:evaluation, layer:agent-workflow, hw:v4, hw:v5e, hw:v6e]
last-verified: 2026-10-28 (mxu-numerics submission); 2026-07 (GLM gates)
---

# Pre-registration, numbers ledger, categorical fix criteria

## When to use
Any claim that will be published or used to decide (parity PASS, speedup, root cause). Agents produce many
plausible-looking numbers; this makes them auditable and turns post hoc fits into confirmed or failed claims.

## Recipe
- Prediction documents (`PREDICTION_*.md`) committed alone before any code or data; runners refuse non-smoke arms
  unless the prereg is unchanged in HEAD ([private notes: mxu-numerics]).
  Amendments are dated "pre-data".
- Numbers ledger: every LaTeX number is a macro resolved from committed JSON with a stack-freeze sha guard; `--check` requires
  byte-identical regeneration ([private notes: mxu-numerics]); submission checker fails on placeholders
  ([private notes: mxu-numerics]).
- GLM: categorical (bitwise) fix-validation criteria instead of rates made two null fixes cheap and unambiguous (avoided
  20-draw rate tests); pre-registered abort and INFRA-vs-verdict classifiers kept infra failures out of verdicts.
- Gate scripts compute PASS/FAIL from data only, exit non-zero, and have a positive control (a broken input must FAIL).
- Every log carries host, commit + dirty, env and an `# EXIT` line (DeepSeek-V4.1 lanes).
- **A FAIL stands** (Ergo DR#1): a run is judged by the rule it ran under. A new rule is written, dated and committed
  before the next run, applies only to runs launched after it, and discloses what data its author had already seen.
  Amend only "before any run" of the amended rule; never re-read an old verdict under a new rule.
- **Per-path adoption pin** (Ergo `SPEC_BUNDLE_PIN`): a runtime variant proven on one code path (plain decode) is
  pinned OFF on every other path (speculative decode) by the launcher until a separate, pre-registered parity for that
  path passes. Explicit run values win, the pinned production programs get their own golden HLO hash, and the pin is
  lifted only by the pre-registered condition (e.g. rope_roll: rr3 PASS -> pin removed; bundle: pin kept after svp FAIL, lifted after hop (CPU-oracle certification) + spec-only variant parity svo/svos PASS).
- Pre-register the fallback too: "certified iff oracle PASS; FAIL -> default reverts to the old path for b>1"
  (hop), so either outcome is actionable without a new decision.
- **Pre-register the branch rules of a diagnostic** (which result implies which action) before it runs. Ergo bkt2:
  production FAIL + old-path PASS -> bundle regression, pin it off; rope-off PASS -> pin rope_roll; both FAIL -> no flag
  regression, certify against the CPU oracle. All three FAILed with identical pooled counts, so branch 3 applied with no
  new judgement ([num-023](../incidents/numerics-parity/023-tpu-judge-failed-identically-across-flag-variants.md)).
  Identical counts across variants that change the program = the variants are not the cause; stop bisecting.
- **Deterministic reruns are a free A/B of a hypothesis**: with greedy deterministic runs, diff the failure records
  digit by digit between the run before and after a fix; identical records mean the fix missed the failing path
  ([proc-037](../incidents/process-agents-evaluation/037-multilane-speed-harness-rotation-too-deep-exhausted-retries.md)).

## Numbers
| metric | value | label | date | evidence |
|---|---|---|---|---|
| Ledger size at submission | several thousand entries; caught regressions every round | reported | 2026-10 | `ergo-private/notes/playbook-src/mxu.md` P10 |
| GLM lottery fixes judged categorically | 2 null fixes rejected unambiguously | reported | 2026-07-21 | [private notes: glm-5.x] |
| Ergo FAILs that stood under DR#1 | prod1 (v1 prefix rule, 2k/B4 median 7 < 8); svp (spec-path parity, b16 plain decode) -> bundle pinned off in spec launches; glue-r1 / glue2np (quality bars) not read as GO although every speed clause held | measured | 2026-12-04 | `ergo-private/notes/r1-tpu-results.md`; `docs/GATES.md` §10 v2.11 |
| Cost of the spec-path pin (historical; pin lifted 2026-12-04) | DSpark 2k K5 98.9 (bundle) vs 92.8 tok/s (pinned old path) | measured | 2026-12-04 | specv2-20261204-064337, specv2old-20261204-065757 |
| Ergo bkt2 diagnosis decided by pre-registered branches | 3 runs (production, bundle off, rope_roll off) FAIL with identical pooled counts (agree 1344, near_tie 14, fragile 46, bad 4 > 3) -> branch 3 (CPU-oracle certification) | measured | 2026-12-04 | `ergo-private/notes/mxfp8-rs1-handover.md` "bkt2"; @ 3c999f5, 75e12b7 |
| Infra incidents kept out of verdicts | disk, Ray and firewall incidents, no verdict polluted | reported | 2026-07 | [private notes: glm-5.x] §4.4 |

## Pitfalls
- Scripts that print a verdict regardless of data, and a smoke test that asserted a withdrawn phrase.
- Gates that pass with zero comparisons; DONE markers that only count rows (an arm with 464 aborts was marked DONE).
- Heavy apparatus can swamp progress ([dead end](../dead-ends/per-probe-evidence-bureaucracy.md)): keep it proportional.

## Evidence
- `ergo-private/notes/playbook-src/mxu.md` P10, P11; incidents 13, 19
- `ergo-private/notes/playbook-src/glm.md` "Proven paths" (categorical criteria, pre-registered classifiers)
- `ergo-private/notes/k5-mxu.md` §1.2, §3 items 1, 8
- Ergo: `ergo-tpu-v4-64/docs/GATES.md` header (DR#1) and §10 v2.10 / v2.11; `notes/spec-path-parity-handover.md`
  "Pre-registered GO rule"; `notes/mxfp8-rs1-handover.md` "PRE-REGISTERED"; `ergo-private` (private history 1bcc116)
  (SPEC_BUNDLE_PIN), 75e3d8f (rope pin removed after rr3)
