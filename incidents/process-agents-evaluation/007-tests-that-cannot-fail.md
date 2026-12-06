---
id: INC-proc-2026-06-13-tests-that-cannot-fail
title: Tests whose geometry or fixture could not fail hid real bugs
date: 2026-06-13 (first seen, DSV4) / 2026-10-26 (last listed occurrence fixed)
project: deepseek-v4, deepseek-v4.1, glm-5.x
tags: [symptom:silent-failure, symptom:wrong-output, layer:evaluation, hw:v4-64, hw:cpu, stack:jax, stack:vllm, stack:tpu-inference]
status: fixed
---

# Tests whose geometry or fixture could not fail hid real bugs

## Context
Parity and unit tests in the DSV4 / DSV4.1 ports (vLLM + tpu-inference on v4-64) and in the GLM native engine. Each
test passed and was read as evidence of correctness.

## Symptom
| Where, when | Test that passed | What it hid |
|---|---|---|
| DSV4 upstream, 2026-06-13 | tpu-inference DSV4 UnitTest ("loads and emits tokens") | MLA `forward()` was a live no-op stub; the nightly accuracy job was failing; the only positive accuracy number used `attention_backend=FLASH_ATTN`, which bypasses the stub. |
| DSV4, 2026-06-19 | Prefill parity on single-request, non-chunked runs with a mini config whose last chunk was longer than the 128 window | Chunked prefill dropped cross-chunk attention: MMLU 5-shot 25 vs 88.7 published. "Non-chunked" runs at mbt=256 were in fact chunked. |
| DSV4 | Needle test with `ignore_eos` | The text after the passphrase was junk; natural stop was never tested. |
| DSV4.1 P2, 2026-10-26 | Indexer top-k overlap 1.0 at T <= 512 | `index_topk = 512` >= the number of compressed rows, so every row is selected and the test cannot fail. |
| GLM reference fixtures | Every cpu32 check | All-ones RMSNorm weights and an all-zero router bias let the mutants "norm weights ignored", "bias before sigmoid" and "bias halved" pass. |
| GLM harness study | ~950 CPU tests, bitwise-identical CPU outputs | Narrowing the all-chip health vote to the expert axis: every simulated CPU chip reports the same flag, so CPU cannot see the axis change. CPU tests missed 41.0 % of 156 device-reaching mutants. |
| GLM wk repair guard, 2026-07-23 | 12/12 CPU tests | Crashed on metal twice: torchax `XLADispatchMode` was not disabled by `DisableTorchFunction`; the tests ran outside the interception regime. |

## Root cause
The test inputs never reached the branch, selection or regime under test (T below the top-k or window, one request,
unit weights, identical per-chip values, no interception mode). Confirmed per row by a mutant or a geometry that does
fail (for example oracle dumps at T = 4097 and 18409, where top-k binds on 3586 and 17898 rows).

## How it was attacked
- What worked: runner-vs-runner diffs across configs (DSV4 chunking), a line-cited audit of upstream before porting,
  mutation tables in which every mutant must fail at least one test, device-varied CPU execution, adversarial lane
  reviews that tag a test "WEAK".
- Dead ends: trusting "the mini model cannot reproduce the bug" (DSV4), which was overturned by a deterministic sub-cube
  repro.

## Fix
- DSV4: `DSV4_DECODE_CACHE=1` routes prefill through the history-reading path (|delta| 2.67 to 0.18; MMLU 91.5 at
  n=200); a bench WARNING when `max_batched_tokens < max_len` ([private notes: deepseek-v4-port]).
- DSV4.1: new oracle points at T = 4097 and 18409 (min overlap 0.998, misses are near-ties).
- GLM: TINY fixture with non-unit norm weights and bias ~N(0, 0.1); mutation table; a torchax test inside
  `torchax.default_env()` (fork commit); census property tests and device-varied CPU execution (misses 41 % to
  25.6 %).

## Cost
DSV4 chunked prefill: about 2 days on a wrong hypothesis [reported]. Others: unknown.

## Generalizable rule
For every test, name the mutant it must catch and run that mutant once. Pick geometry that exercises the branch:
T above top-k and window, last chunk shorter than the window, two or more interleaved requests, at least 2 generated
tokens, non-unit weights, per-chip-varied values, and the same interception regime as production.

## Evidence
- [private notes: deepseek-v4-port]
- `glm-tpu/tests/reference/VALIDATION.md` (added @ `f9e3768e`); `glm-tpu` @ `c438f1c0`, `cb525a2d`
- `ergo-private/notes/playbook-src/deepseek.md` §3, §16, §45; `playbook-src/glm.md` §21; `ergo-private/notes/k1-glm-main.md` §A5; `ergo-private/notes/k3-deepseek.md` §3 item 15; `ergo-private/notes/k6-ops.md` §4; `ergo-private/notes/LESSONS.md` §8 #4, #5, #6, #23
- Related: [006](006-fail-open-gates.md), [008](008-oracle-shares-code-with-engine.md), [../../checklists/parity-gates.md](../../checklists/parity-gates.md)
