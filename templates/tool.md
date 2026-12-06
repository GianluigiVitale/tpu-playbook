## TOOL-<slug>: <tool name> (<production | research | prototype>)

- **What**: what the tool does, in a few lines or short sub-bullets. Say whether it touches the TPU, the bucket or
  remote hosts, and which guards it has (refusals, dry-run, locks).
- **Path**: `<repo key> <path> @ <branch> <sha>` for a public repo, or "not published (<project>; pattern only)".
  Repo keys are listed in [../toolbox/README.md](../toolbox/README.md).
- **Maturity**: one of:
  - **production**: used in real runs, more than once, and the results were relied on (say where, with dates).
  - **research**: study-grade or single-campaign; it worked for its question and is not hardened for reuse.
  - **prototype**: written, but not proven on hardware, or not committed.
- **Caveats**: known traps, platform quirks (Windows quoting, gcloud prompts), the last versions it was tested with.
- **Incidents**: related incident pages, e.g. [ops-001](../incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md).
- **Evidence**: where the facts come from (a public path @ sha, a URL, `[private notes: <project>]`, or UNVERIFIED).

Add the block to the toolbox page for its function (launch, guards-preflight, parity-gates, ...). If the tool adds a
new kind of tool, extend that page's "Covers" cell in the index in [../toolbox/README.md](../toolbox/README.md).
