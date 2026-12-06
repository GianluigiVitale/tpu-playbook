# Contributing

Write for the next engineer or agent who has 5 minutes and a symptom. Short, factual, with evidence. Contributions from
any TPU project are welcome: incidents, proven paths, dead ends, tools, corrections to existing pages.

## Where things go

| You have | Put it in | Template |
|---|---|---|
| A failure that was diagnosed (fixed or not) | `incidents/<category>/<NNN>-<slug>.md` (next free number) | [templates/incident.md](templates/incident.md) |
| An approach that worked, with numbers | `proven-paths/<slug>.md` | [templates/proven-path.md](templates/proven-path.md) |
| An approach that was tried and abandoned | `dead-ends/<slug>.md` | [templates/dead-end.md](templates/dead-end.md) |
| A script, harness, dataset or asset others can reuse | `toolbox/<function>.md` (one `## TOOL-<slug>` block per tool) | [templates/tool.md](templates/tool.md) |
| A project-level summary | `case-studies/<project>.md` | (free form; see case-studies/README.md) |

Incident categories: `numerics-parity`, `kernels-pallas-mosaic`, `compiler-xla-compile`, `multihost-launch-runtime`,
`loading-checkpoints-memory`, `collectives-sharding-perf`, `serving-api-engine`, `ops-pod-infra`,
`process-agents-evaluation`. If an incident spans two, file it under the layer where the root cause was and tag the other.

## Rules

- **Evidence pointer for every claim**, one of:
  - a public `repo@sha` path or a URL (`https://github.com/<org>/<repo>/blob/<sha>/<path>`, an upstream PR or issue);
  - `[private notes: <project>, <doc> §x]` when the evidence lives in your own non-public notes;
  - `UNVERIFIED` if you could not confirm it.
- **Label numbers**: `[measured]` (you or the cited run produced it), `[reported]` (taken from a doc/log, not re-run),
  `[estimate]`. Give units, hardware, software versions (jax, libtpu, vllm/tpu-inference) and date.
- **Absolute dates** (`2026-09-24`), UTC times when known. Never "yesterday" or "last week".
- Prefer a short true page now over a long page later. Update rather than duplicate: grep first.
- Link related pages both ways (incident <-> proven path / dead end / tool / case study).

## No secrets, no identifying data

Never commit, in prose, code blocks, logs or file names:

- tokens, keys, passwords, signed URLs, host keys, `known_hosts` lines, `.env` files;
- GCP project ids and project numbers, service-account emails, billing or quota details of an account;
- bucket names (use `gs://YOUR_BUCKET`), TPU / VM / queued-resource names (use `YOUR_TPU_NAME`), zones tied to your
  account (use `YOUR_ZONE`), IP addresses, hostnames, ssh aliases (use `${POD_HOST_PREFIX}N` or `YOUR_TPU_HOST-wN`);
- personal names, emails and handles; local paths with user names;
- other tenants of a shared slice, their projects or job names: describe them generically ("another project's
  training harness").

Before opening a pull request, run the scan in [scripts/README.md](scripts/README.md); it must print nothing.

## Tag vocabulary (extend when needed, keep lowercase-kebab)

- `symptom:` hang, deadline-exceeded, oom-hbm, oom-host, crash, segfault, nan, wrong-output, drift, parity-mismatch,
  slow, recompile, compile-timeout, ssh-unreachable, chip-held, silent-failure, data-loss, cost-spike, quota, no-capacity,
  false-alarm, launch-failure
- `layer:` model-math, kernel, compiler, runtime, launcher, loader, sharding, collectives, serving, sampler, tokenizer,
  storage, network, infra, agent-workflow, evaluation, moe, spec-decode
- `hw:` v4, v4-8, v4-64, v5e, v6e, cpu, gpu
- `stack:` jax, pallas, mosaic, xla, libtpu, torch-xla, vllm, tpu-inference, sglang-jax, maxtext, gcsfuse, gcloud, tmux, git,
  bash

Keep the front matter in LF line endings and the `tags: [...]` list on one line: `scripts/build_index.py` parses it.

## Ids

- Incident: `INC-<category-short>-<YYYY-MM-DD>-<slug>`, e.g. `INC-ops-2026-09-24-host-ram-runaway`.
- Proven path: `PP-<slug>`. Dead end: `DE-<slug>`. Tool: `TOOL-<slug>`.

Category shorts: `num`, `ker`, `xla`, `mh`, `load`, `coll`, `serve`, `ops`, `proc`.

## How to submit

1. Open an issue first for a large change (new category, restructuring); small additions can go straight to a PR.
2. Fork, branch, add or edit pages from the templates.
3. Run, from the repo root (Python 3, standard library only):
   ```sh
   python scripts/build_index.py     # regenerates INDEX.md from the incident front matter
   python scripts/check_links.py     # must end with "bad 0"
   ```
   and the secret / identifying-data scan in [scripts/README.md](scripts/README.md).
4. Open a pull request: one topic per PR, plain commit messages, one topic per commit. Say which hardware and
   software versions your evidence comes from.

By contributing you agree that your contribution is licensed under the repository's license, Apache-2.0 (see [LICENSE](LICENSE)).
