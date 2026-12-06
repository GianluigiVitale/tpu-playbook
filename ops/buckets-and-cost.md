# Buckets and cost

Last updated 2026-12-02. Hard rules are in [../AGENTS.md](../AGENTS.md#hard-rules) (rule 2). Path keys: `notes/` =
`ergo-private/notes/` (not public, see [../README.md](../README.md#evidence-pointers)).

Granted TPU chips can be free while **VMs, storage, operations and egress are still billed** to whoever owns the
project. Storage is the recurring bill; egress is the surprise bill. Set a storage budget and check it.

## 1. Which bucket

| Bucket | Location | Use |
|---|---|---|
| `gs://YOUR_BUCKET` | same region as the TPU slice | models, env tarballs, compile caches, run evidence: **the only bucket for work on the slice** |
| per-region buckets for spot lanes (`gs://YOUR_EU_BUCKET`, `gs://YOUR_US_EAST_BUCKET`, ...) | the region of each spot lane | model copies for spot VMs in that region; **never read cross-region** (one EU bucket read from the v4 crossed the Atlantic) |

Evidence: `notes/k6-ops.md` §1e; `notes/playbook-src/ops-infra.md` incident 3; `notes/playbook-src/mxu.md` L115;
`notes/playbook-src/qwen.md` A19.

Prefixes seen in the allowed bucket (convention, not enforced): `models/<HF-name>/` (e.g. `models/GLM-5.3-FP8/`,
`models/Qwen3.8-27B` at a pinned HF revision), `<project>/env/venv-<hash>.tar.zst`, `<project>/runs/<UTC>-<sha>-<cfg>/`
(`notes/u5-pod-inventory.md` §8; Qwen3.8-27B project README "Hardware used").

## 2. Access rules (each one came from an incident)

| Rule | Why | Evidence |
|---|---|---|
| Exact object paths and ranged GETs only; no recursive `ls`, no `du`, no listing of big prefixes | listings cost money (USD 0.005 per 1,000) and, on gcsfuse, wedge the shell | [ops-013](../incidents/ops-pod-infra/013-gcsfuse-listing-wedges-shell.md); [private notes: shared-pod infra] |
| Never load weights through gcsfuse | 4 MB/s on v5e pods, 1,045 s/shard on vLLM's mmap path, 70 min-2 h file-cache thrash; JAX parallel reads did 132 GB in ~90 s | [load-013](../incidents/loading-checkpoints-memory/013-gcsfuse-model-load-unusably-slow.md), `notes/playbook-src/deepseek.md` incident 10, `notes/k6-ops.md` §2b |
| Read with parallel ranged `gcloud storage cat -r a-b` (16 ranges: 1,226 MB/s on one v4 host) or `gcloud storage cp` to tmpfs | single stream is 182 MB/s | `notes/u5-pod-inventory.md` §7 |
| Never `rsync -d` / `--delete`, never sync through a FUSE mount | `rsync --delete` from a half-restored source nearly wiped 28,713 result JSONs; two VMs' crons would wipe each other | `notes/k6-ops.md` §1c; `notes/k5-mxu.md` §5.8 |
| Delete-syncing backups fail closed: refuse if the source is missing or has < N files, refuse if the bucket location differs | a mount-based sync ran against an empty dir after a reboot | [private notes: spot-automation]; [ops-005](../incidents/ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md), [ops-006](../incidents/ops-pod-infra/006-rsync-delete-from-empty-source.md) |
| Same-region reads only, enforced in code (refuse, do not just default) | cross-continent copies: ~500 GiB/day, ~1.5 TiB over 3 days (2026-10-10..12); at list egress prices that is tens of dollars per day | [ops-011](../incidents/ops-pod-infra/011-cross-region-egress-cost.md); [private notes: mxu-numerics] |
| Never overwrite evidence; use generation-zero preconditions for uploads | overwritten objects stay billed 7 days (soft delete) and the old evidence is gone | `notes/k1-glm-main.md` L338; [private notes: shared-pod infra] |
| Agree a budget before storing > 50 GB or > 10,000 objects; write size, owner and end date in the handover | storage is the recurring bill | [private notes: shared-pod infra]; `notes/METHODOLOGY.md` §2.3 |
| A backup needs a freshness check | the v4 bucket rsync cron died 2026-07-30 and nobody noticed for 3 weeks; a "5-minute mirror" of glm-tpu had never existed | [ops-007](../incidents/ops-pod-infra/007-backup-sync-silently-not-running.md); `notes/playbook-src/glm.md` incident 16 |
| Never copy GBs to the PC | egress to the internet is USD 0.12/GiB | [private notes: shared-pod infra] |
| Verify a bucket's region before streaming large data (`gcloud storage buckets describe --format='value(location)'`) | the GLM spot watcher checks it in three places (config, watcher start, on-pod against metadata zone) | `notes/k6-ops.md` §1e |

## 3. Prices used for estimates [reported 2026-11, from a project cost model based on GCS list prices]

| Item | Price |
|---|---|
| Standard storage | USD 0.020 per GiB-month |
| Object writes / lists | USD 0.005 per 1,000 |
| Egress to the internet (PC) | USD 0.12 per GiB |
| Same-region bucket <-> pod, ingress, deletes | free |
| TPU chips under a research grant | free (storage, network and egress still billed) |
| Soft delete | deleted or overwritten objects billed 7 more days |
| Parallel composite upload parts | stay billed until composed/cleaned |
| External IPv4 on 8 workers | possibly ~USD 29/month [estimate] |

Rules of thumb [estimate]: a 630 GB checkpoint costs ~USD 11.7/month; a second packed copy doubles it; an xprof trace is
244-466 MB per host; the GLM 128K run produced 2.85 GB of evidence. Tar small files per run (one object, not 10k).

## 4. Measured cost incidents

- Cross-continent egress: spot lanes reading a bucket on another continent cost tens of dollars per day (~500 GiB/day)
  ([ops-011](../incidents/ops-pod-infra/011-cross-region-egress-cost.md)).
- A 530 GB bf16 pre-converted DeepSeek checkpoint was uploaded, then turned out unusable (host RAM OOM) and became waste
  (`notes/playbook-src/deepseek.md` incident 8). Decide the on-device format before converting anything.
- A bucket that grew unchecked for months was cleaned to about a third of its size: run a size check (Cloud Monitoring,
  not listings) on a schedule.

## 5. Patterns that worked

- **Region-locked fetch helper**: a helper script maps VM region -> same-region bucket and refuses any other region;
  every model-copy script calls it ([private notes: mxu-numerics]).
- **Env and caches as tarballs keyed by hash**: venv tarball by lock sha (`<project>/env/venv-<hash>.tar.zst`), compile
  cache tarball by cache key; restored after any reboot/re-creation. A venv tarball needs the same uv-managed Python at the
  same path (`uv python install 3.12`, or `UV_PYTHON_INSTALL_DIR` under the tmpfs root), else `venv/bin/python` dangles
  (`notes/playbook-src/ops-infra.md` incident 18; `notes/k6-ops.md` §5.1).
- **Per-host evidence upload**: each host uploads its own run subtree with non-deleting `gcloud storage rsync` under flock
  every ~5 min and at exit; the controller copies with a sha256 handshake (pod writes `.copied` only if the sha matches)
  (`notes/k6-ops.md` §1d, §5.6; [private notes: spot-automation]).
- **Size without listing**: Cloud Monitoring bucket metrics (`storage.googleapis.com/storage/total_bytes`);
  egress via `storage.googleapis.com/network/sent_bytes_count`.
- **Offload with receipt**: a disk janitor checks per-file md5 in the bucket *before* the local delete
  and writes a receipt file next to the job's outputs.
- **Weights by reference** in public repos: HF id + revision, never redistributed (`notes/k5-mxu.md` §6).
- **Write path for the PC**: `gcloud storage` from Windows uses the user login, which needs periodic interactive reauth;
  unattended loops ran as a service account without storage roles, so bucket writes happen on the pod
  (`notes/k6-ops.md` §1e). Check `HTTPS_PROXY` before blaming credentials when every gcloud call fails the same way
  ([ops-019](../incidents/ops-pod-infra/019-proxy-mimics-credential-failure.md)).

## Related

[launch-and-recovery.md](launch-and-recovery.md) (bootstrap from GCS), [shared-pod.md](shared-pod.md),
[../hardware/v4-64-pod.md](../hardware/v4-64-pod.md) §9 (GCS throughput).
