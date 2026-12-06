---
id: INC-proc-2026-10-12-artifact-reproducer-false-fails
title: The paper artifact's reproducer reported FAIL on correct results (paths, async dumps, leftovers, Windows)
date: 2026-10-12 / 2026-10-13
project: mxu-numerics
tags: [symptom:parity-mismatch, layer:evaluation, hw:cpu, stack:xla, stack:mosaic, stack:libtpu]
status: fixed
---

# The paper artifact's reproducer reported FAIL on correct results

## Context
Anonymized artifact build for the mxu-numerics paper ([private notes: mxu-numerics]), 2026-10-12/13.
An evaluator re-runs it on CPU from saved device outputs.

## Symptom
- (a) An evaluator re-run failed 4 dump checks: HLO and Mosaic text embed the checkout path, including inside the MLIR
  bytecode string table.
- (b) LLO files were attributed by a directory snapshot while libtpu was still writing asynchronously.
- (c) Wall-clock dump ids.
- (d) A `--quick` run left files that the full run refused to overwrite, which read as FAIL.
- (e) A stray Windows `NUL` file from a shell redirect could not be deleted by `shutil.rmtree`.
- (f) Battery compares failed on the wall-clock key `elapsed_s` and on a path-bearing sha256 sidecar.
- (g) With `core.autocrlf=true`, every source-sha check broke.

## Root cause
Equality checks hashed volatile or environment-dependent content (paths, timestamps, line endings, leftover outputs)
instead of normalized program content.

## How it was attacked
- What worked: re-running from a fresh clone and a relocated tree, as an evaluator would.
- Dead ends: none recorded.

## Fix
`norm_program_text` (paths to `<ROOT>/`, debug metadata dropped) plus a shipped normalized-sha map (`e8814ae`); LLO
compared file by file; earlier outputs cleared first (`fa78c31`); `rmtree` with the `\\?\` prefix (`b831470`);
compares ignore volatile keys (`adb99bb`, `fda0d52`); an LF clone on Windows.

## Cost
Unknown; caught before submission [reported].

## Generalizable rule
Reproducers start from a clean output tree and a fresh clone, hash normalized program text rather than raw dumps,
exclude wall-clock fields from equality, and run sha-pinned pipelines from an LF clone.

## Evidence
- [private notes: mxu-numerics]
- `ergo-private/notes/playbook-src/mxu.md` §32; `playbook-src/ops-infra.md` §42; `ergo-private/notes/k5-mxu.md` §3 item 12
- Related: [031](031-secrets-and-host-keys-in-chat-or-repo.md) (stray `NUL` files), [../../checklists/publish.md](../../checklists/publish.md)
