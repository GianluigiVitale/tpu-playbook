# scripts/

Maintenance helpers for this repo (Python 3, standard library only, run from the repo root).

| Script | What | When |
|---|---|---|
| [build_index.py](build_index.py) | Rebuilds [../INDEX.md](../INDEX.md) from the `tags:` front matter of `incidents/*/NNN-*.md` (by symptom, layer, hardware, stack, plus a text-matched "halt" group) | After adding or retagging an incident |
| [check_links.py](check_links.py) | Checks that every relative markdown link resolves (ignores code spans and URLs); exit 1 on a broken link | Before every commit |

Both take the repo root as an optional first argument (default: the parent of `scripts/`).

Secret and identifying-data scan before committing (must print nothing; review any hit by hand):

```sh
grep -rnIE "ghp_|github_pat_|AKIA[0-9A-Z]{8}|BEGIN [A-Z ]*PRIVATE KEY|token=|-compute@|iam\.gserviceaccount" --exclude-dir=.git . | grep -v '^\./scripts/README\.md:'
grep -rnIE "[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}" --exclude-dir=.git .                 # email addresses
grep -rnIE "\b(1[0-9]{0,2}|2[0-9]{0,2}|[3-9][0-9]?)\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b" --exclude-dir=.git . | grep -v "127\.0\.0\.1"   # IPv4
grep -rnIoE "gs://[A-Za-z0-9._-]+" --exclude-dir=.git . | grep -vE 'gs://(YOUR_|COTENANT_|\.\.\.|<|\$)'   # real bucket names
grep -rnIE "[A-Za-z]:[\/]Users[\/]|/home/[a-z]" --exclude-dir=.git .                           # local user paths
```
