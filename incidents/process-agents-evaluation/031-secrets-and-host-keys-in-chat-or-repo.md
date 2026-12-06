---
id: INC-proc-2026-08-28-secrets-in-chat-or-repo
title: Tokens and host keys ended up in chat, in an unignored .env, and in stray NUL files
date: 2026-08-28 (first seen, qwen-flash-v6e) / 2026-12-05 (recurred 2026-12-02; excluded from public exports)
project: qwen-flash-v6e, mxu-numerics, amazon-ergo
tags: [symptom:silent-failure, layer:agent-workflow, layer:storage, hw:v4-64, hw:v6e, stack:bash]
status: mitigated
---

# Tokens and host keys ended up in chat, in an unignored .env, and in stray NUL files

## Context
Agent sessions on Windows (Git Bash) that handle Hugging Face tokens and ssh to TPU VMs.

## Symptom
| Where, when | What leaked or nearly leaked |
|---|---|
| qwen-flash-v6e, 2026-08-28 | An HF token was pasted into chat. |
| qwen-flash-v6e, 2026-08-28 | A reviewer process created a stray Windows `NUL` file (a Git Bash redirect to `NUL`) containing a host key; it was deleted. |
| mxu-numerics, 2026-10-10 | `.env` with the HF token was not gitignored on fresh-clone bring-up. |
| amazon-ergo, 2026-12-02 | Stray `NUL` files with known_hosts-style host-key lines were found in a notes folder and in a parent folder (content not reproduced); they were excluded from every public export. |

## Root cause
On Git Bash, `> NUL` creates a real file named `NUL` instead of discarding output; ssh host-key output then lands in
the working tree. Tokens were handled interactively instead of through a secret path. Confirmed by the files
themselves.

## How it was attacked
- What worked: storing tokens only at a bucket secret path and a user config file; `.gitignore` for `.env`; a pre-public
  history scan (GLM: gitleaks over all branches, 293 findings, all false positives).
- Dead ends: none.

## Fix
- Tokens: stored only at the bucket secrets path and `~/.config/<project>/hf_token`; rotation required for any token
  that appeared in chat; never in source, HANDOFF or logs.
- Redirects: use `/dev/null` in Git Bash, never `NUL`; delete stray `NUL` files (use the `\\?\` prefix on Windows if
  `rmtree` fails, see [029](029-artifact-reproducer-false-fails.md)).
- `.env` gitignored; gitleaks before any visibility change.
- Before any publication, scan for and exclude `NUL` and known_hosts-style files.

## Cost
Any token that appeared in chat had to be rotated (required by the handoff) [reported]. No misuse reported.

## Generalizable rule
Secrets go to a secret path and a user config file, never into chat, repos or logs; rotate anything pasted into chat;
in Git Bash redirect to `/dev/null`, and check for stray `NUL` files before committing or publishing.

## Evidence
- [private notes: qwen-flash-v6e] "Last verified facts"; [private notes: qwen-flash-v6e]
- [private notes: mxu-numerics] (fresh-clone `.env` fix)
- `ergo-private/notes/playbook-src/qwen.md` A17, A18; `playbook-src/mxu.md` §25; `ergo-private/notes/k1-glm-main.md` §F item 7
- Related: [../../CONTRIBUTING.md](../../CONTRIBUTING.md) "No secrets", [../../checklists/publish.md](../../checklists/publish.md)
