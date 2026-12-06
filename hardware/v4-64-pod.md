# v4-64 pod (on-demand, multi-tenant)

Last updated 2026-12-05. Read [../ops/shared-pod.md](../ops/shared-pod.md) and the hard rules in
[../AGENTS.md](../AGENTS.md#hard-rules) before touching it. Generation facts (VMEM, MXU dtypes, Pallas quirks) are in
[tpu-v4.md](tpu-v4.md). Path keys: `notes/` = `ergo-private/notes/` (not public, see
[../README.md](../README.md#evidence-pointers)). The pod is called `YOUR_TPU_NAME` in `YOUR_ZONE` below.

## 1. Identity [measured 2026-12-02, metadata server on w0]

```
ACCELERATOR_TYPE v4-64   TYPE V4   ZONE YOUR_ZONE   preemptible=false
TOPOLOGY 2x4x4   HOST_BOUNDS 1,2,4   CHIPS_PER_HOST_BOUNDS 2,2,1   WRAP false,false,false
```

- 8 hosts x 4 chips = 32 chips (64 TensorCores; the name counts cores). **No wraparound on any axis**: the ICI is a
  2x4x4 mesh, not a torus.
- Image `tpu-ubuntu2204-base`, kernel 5.19.0-1022-gcp. Per host: 240 vCPU, 400 GiB RAM, **no swap**, root disk 97 GB,
  `/dev/shm` tmpfs 201 GB, 4 x `/dev/accel*` + vfio.
- If the pod comes from a queued resource (QR), never delete the QR: that gives up the queue position, and the zone
  quota may cover only this one slice (AGENTS.md rule 1).
- Read it yourself: `curl -s -H 'Metadata-Flavor: Google'
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/tpu-env`.
- Evidence: `notes/u5-pod-inventory.md` §1-2.

## 2. Hosts [measured 2026-12-02]

| worker | `TPU_WORKER_ID` |
|---|---|
| w0 | 0 (JAX coordinator: worker 0's internal IP, read from metadata) |
| w1 | 1 |
| w2 | 2 |
| w3 | 3 |
| w4 | 4 |
| w5 | 5 |
| w6 | 6 |
| w7 | 7 |

- ssh targets are configurable host names (`$POD_HOST_PREFIX` + worker number, e.g. `YOUR_TPU_HOST-w0`); keep the
  index equal to the worker number. **Internal IPs are not in worker order.** `worker-network-endpoints` in metadata
  lists them in worker order. IPs, hostnames and host keys change when the VMs are re-created (this happened several
  times in 2026): re-read them, never hard-code them in committed code.
- Peer SSH between hosts is **not** set up (`Permission denied (publickey)` from w0 to every peer). Fan out from the
  controller PC over the 8 host names (`ssh -o BatchMode=yes ${POD_HOST_PREFIX}N`). `gcloud ... tpu-vm ssh` from Windows
  hangs on multi-host slices (plink asks once per host key) ([ops-020](../incidents/ops-pod-infra/020-gcloud-ssh-plink-hangs-multihost.md)).
- Ping between hosts 0.5-0.6 ms; MTU 1460 (`notes/u5-pod-inventory.md` §1).

## 3. Topology and host <-> coordinates

- Each host owns one **2x2x1 block of chips**: `x` in {0,1} and a pair `y` in {2k, 2k+1} at a fixed `z`
  (`CHIPS_PER_HOST_BOUNDS 2,2,1`). The 8 hosts form a 2 (`y//2`) x 4 (`z`) grid (`HOST_BOUNDS 1,2,4`).
  So: chips of one host differ only in `(x, y%2)`; hosts differ in `(y//2, z)`.
- Which worker number sits at which `(y//2, z)` was **not recorded** in the notes [UNVERIFIED]. It must be read at
  runtime, never assumed from the worker suffix. Minimal capture (run on all 8 inside the normal multi-host init):

  ```python
  import json, socket, jax
  print(json.dumps({"host": socket.gethostname(), "pi": jax.process_index(),
                    "local": [(d.id, list(d.coords), getattr(d, "core_on_chip", None)) for d in jax.local_devices()]}))
  ```

  glm-tpu pinned this as a topology binding that every worker checks before opening a device
  (`glm-tpu/glm_tpu/distributed/topology_capture.py`, `topology.py` @ `a41356a4`; `notes/k1-glm-main.md` L313, L327).
- Build every mesh from `device.coords`, never from process or worker order. Synthetic coords for CPU tests:
  device d -> `(d%2, 2*(d//16) + (d//2)%2, (d//4)%4)`, host `d//4` (`ergo-tpu-v4-64/tests/fixtures/topology.py`).
- A sub-slice (e.g. 6 of the 8 hosts) is **not** an ICI box: `TPU_PROCESS_BOUNDS=1,2,3` ended EXIT 134 with
  `ICI fault` on 6/6 hosts and probed links to hosts it did not own (`notes/playbook-src/deepseek.md` incident 32).
  Partial use = per-host single-host mode or DCN multislice ([tpu-v4.md](tpu-v4.md#3-interconnect)).

## 4. Measured collectives

Method [measured 2026-12-02, jax 0.11.2, libtpu 0.0.48.1]: 50 dependent collectives in a `fori_loop` inside one
`jit(shard_map)`, fp32 payload per chip, devices lexsorted by `(x, y, z)` coords. Scripts:
`ergo-private/scratch/collbench.py`, `collbench2.py`, launcher `scratch/run_all.sh`. Source:
`notes/m1-collectives-measured.md`.

### 4a. First run (mesh `e8f4` = reshape(8,4): expert = x*4+y spans 2 hosts, feature = z spans 4 hosts)

| mesh | axis | op | 4 KiB | 64 KiB | 1 MiB |
|---|---|---|---|---|---|
| e8f4 | expert (8) | psum | 45.0 us | 47.1 | 71.0 |
| e8f4 | expert (8) | all_gather | 40.8 | 48.2 | 271.9 |
| e8f4 | feature (4) | psum | 38.6 | 31.5 | 76.0 |
| e8f4 | feature (4) | all_gather | 33.5 | 31.6 | 137.4 |
| e8f4 | both (32) | psum | 63.0 | 79.5 | 83.7 |
| e8f4 | both (32) | all_gather | 88.0 | 124.7 | 853.1 |
| e32 | expert (32) | psum | 86.8 | 66.2 | 89.8 |
| e32 | expert (32) | all_gather | 86.0 | 128.4 | 853.0 |

### 4b. Second run (warm; psum only, us) comparing mesh mappings

| mapping | hosts per feature / expert group | expert 4K | expert 64K | feature 4K | feature 64K | all-32 4K |
|---|---|---|---|---|---|---|
| feat=z, exp=(x,y) [glm-tpu layout] | 4 / 2 | 38.4 | 35.7 | 15.2 | 20.2 | 52.6 |
| **feat=intra-host (x, y%2), exp=(y//2, z)** | **1 / 8** | **23.0** | 37.9 | **13.1** | 18.8 | 55.5 |
| feat=y, exp=(x,z) | 2 / 4 | 33.2 | 33.4 | 13.1 | 21.8 | 53.7 |

Takeaways:
- Small-payload collectives cost tens of microseconds: ~13-38 us warm / ~31-47 us cold on one axis,
  ~53-56 us warm / ~63-88 us cold over all 32 chips (tables 4a/4b), ~3x the 13 us an earlier design note assumed. **Decode at small batch is collective-latency-bound**: one collective per layer
  costs ~64 layers x 35 us ~ 2.2 ms/token [estimate].
- First-run single-axis psums were ~2x the second run: separate cold and warm in every benchmark.
- One 32-way psum (63 us) was cheaper than an expert psum + feature psum in sequence (~84 us) in the cold e8f4 run,
  where the feature axis spans 4 hosts. With the feature axis inside one host a two-stage psum was faster in a
  micro-bench (21.7 vs 46.2 us at 4 KB, 2026-12-03) and equal in-program
  ([DE-xla-level-psum-variants-ici-v4-64](../dead-ends/xla-level-psum-variants-ici-v4-64.md)): A/B on your mapping.
  f32 and bf16 collectives cost the same (V4.1, `notes/LESSONS.md` §5b).
- 32-way all_gather ~853 us/MiB: never all_gather big tensors in decode; replicate or shard at load instead.
- Decision taken for Ergo (2026-12-02): feature axis = the 4 chips of one host, expert axis = `(y//2, z)` across the 8
  hosts; each host then owns one contiguous expert group (host-local weight reads). Sort key `(y//2, z, y%2, x)`,
  reshape `(8,4)`: `e = (y//2)*4 + z`, `f = (y%2)*2 + x` (`ergo-tpu-v4-64/docs/DESIGN.md` §3.1). glm-tpu used
  feat=z and still reached 13.57 tok/s; re-verify end-to-end before calling either better.
- Measured since 2026-12-03: offline xprof traces on all 8 hosts (all 64 core planes); per-collective device time from
  4 KB to 4.7 MB (flat all-reduce/32 46.2 us at 4 KB, 134.6 us at 4.7 MB; feature-only 6.3-17.8 us)
  ([DE-xla-level-psum-variants-ici-v4-64](../dead-ends/xla-level-psum-variants-ici-v4-64.md)); bitwise agreement of
  every collective across all participants (replica gate). Still open: bandwidth at >= 64 MiB, collectives under
  co-tenant load.

## 5. `jax.process_index()` is not the worker number

- 2026-12-02: with explicit `process_id=<worker>`, **w0 reported `process_index` 3** [measured] (`notes/m1-collectives-measured.md`).
- glm-tpu era (pre-2026-10-24 VMs): launch workers 0..7 mapped to JAX processes `[1,6,0,7,2,4,3,5]`
  (`notes/playbook-src/glm.md` incident 29).
- Rules: pass `process_id=<worker>` explicitly (from the hostname suffix `-w-(\d+)$`); derive anything device-related
  from `jax.devices()` / `device.coords`; pick "rank 0" duties (HTTP server, controller, uploads) by worker number; feed
  `make_array_from_single_device_arrays` in `addressable_devices_indices_map(shape)` order
  (`NamedSharding.addressable_devices` is an unordered set) (`notes/LESSONS.md` §3.1-3.2).

## 6. Coordinator and distributed init

- Auto-detect (`jax.distributed.initialize()` with no args) **failed**: `RegisterTask DEADLINE_EXCEEDED`; it also hangs
  under parallel ssh (`notes/playbook-src/deepseek.md` incident 7).
- Works [measured 2026-12-02]:
  `jax.distributed.initialize(coordinator_address="<w0 internal IP>:8476", num_processes=8, process_id=<worker>)`.
- All 8 hosts must start; a dark host shows up as `DEADLINE_EXCEEDED` to `<sibling>:8471` or 8476.
- A host-local exception is never seen by peers: they block until the ~300 s barrier and exit 134. Write an abort key
  to the coordinator KV store and `os._exit` (`notes/LESSONS.md` §3.5).
- For a full-slice launch unset `TPU_PROCESS_BOUNDS`, `TPU_PROCESS_ADDRESSES`, `MEGASCALE_*` (partial bounds hang ~15 min).

## 7. Env that works [measured 2026-12-02]

From `ergo-private/scratch/run_all.sh` (fan-out from the PC, one ssh per worker, all in parallel):

```sh
ssh -o BatchMode=yes ${POD_HOST_PREFIX}$w "mkdir -p /dev/shm/<proj>/{logs,tmp,tpu_logs}; cd /dev/shm/<proj> && \
  TMPDIR=/dev/shm/<proj>/tmp TPU_LOG_DIR=/dev/shm/<proj>/tpu_logs \
  COORD=<w0 internal IP>:8476 RANK=$w JAX_PLATFORMS=tpu \
  timeout 900 /dev/shm/<proj>/venv/bin/python -u script.py > /dev/shm/<proj>/logs/<tag>-w$w.log 2>&1; echo w$w exit \$?"
```

- Python 3.12 venv (uv CPython 3.12.15) at the **same absolute path on all 8**, under `/dev/shm/<proj>`; w7 (0 B free on
  root) ran fine this way. Do not touch other tenants' venvs.
- `TMPDIR`, `TPU_LOG_DIR`, `JAX_COMPILATION_CACHE_DIR`, HLO dumps under `/dev/shm/<proj>`; libtpu otherwise writes
  `/tmp/tpu_logs` on full roots.
- Pallas kernel payloads embed the absolute source path: import code from the same path on all hosts
  (e.g. `/dev/shm/<proj>/src/<sha>`) or graph-hash consensus fails (`notes/LESSONS.md` §2.11).
- `/dev/shm` is wiped by a maintenance reboot and, on hosts with Linger=no, possibly by systemd
  RemoveIPC: see [../ops/launch-and-recovery.md](../ops/launch-and-recovery.md).

## 8. Network and ports

- Host iptables accept 8466, 8470-8477 and one service port, but the **VPC firewall passes only ssh + 8470/8471/8474/8476 plus one service port**
  between hosts [measured]: w7 could not reach a custom port on other hosts ([private notes: shared-pod infra]). Ray ports are blocked
  (old rules targeted dead pod tags).
- So: control traffic over the JAX coordination-service KV store (8476) and ICI collectives; no custom inter-host
  sockets; serve HTTP and `/metrics` on w0 loopback and reach them with `ssh -L` from the PC. The V4.1 Ray-free SPMD
  executor used only 8474 and 8471 (`notes/playbook-src/deepseek.md` incident 33).

## 9. GCS read throughput [measured 2026-12-02, w6, one 5.36 GB object, w6 also uploading]

| Method | Time | Rate |
|---|---|---|
| `gcloud storage cat <obj> \| wc -c` (one stream) | 29.5 s | 182 MB/s |
| 8 parallel ranged `gcloud storage cat -r a-b` | 6.19 s | 866 MB/s |
| 16 parallel ranged reads | 4.37 s | 1,226 MB/s (includes ~1 s gcloud start-up per process) |

- `gcloud storage cp <obj> /dev/null` fails (`Permission denied: '/dev/null'`).
- 8-host aggregate [measured 2026-12-03, LD1]: multi-process ranged reads (`read_procs 32`, `threads 32`)
  reach 9.00 GB/s aggregate (1.125 GB/s per host); the full Ergo load reads 94.3-94.6 GB per host in 81 s on every
  rank (9.28 GB/s aggregate). The default loader's low concurrency gave only 1.41 GB/s
  ([load-026](../incidents/loading-checkpoints-memory/026-full-model-load-8x-slower-than-estimate.md)).
- gcsfuse: never for weights or listings (4 MB/s to 360 MB/s, listings wedge the shell). Mounts exist at
  `~/gcs-models` on w6/w7 only. Evidence: `notes/u5-pod-inventory.md` §7.

## 10. Host memory and disk [measured 2026-12-02]

- `user.slice` MemoryMax 387,003,920,384 B (~90 % of RAM) per host; **tmpfs pages your user writes count against it**.
- earlyoom kills `python`/`vllm`/`ray::` first when MemAvailable < 4 %.
- Headroom under the cap that day: w0 286, w1 193, **w2 150**, w3 184, w4 220, w5 290, w6 316, w7 279 GB; `/dev/shm` free as
  low as 93 GB (w2). Other tenants' services can hold tens of GB of RSS per host.
- Root disk free: w0 17G, w1 13G, w2 8.9G, w3 25G, w4 13G, w5 18G, w6 25G, **w7 0**. Anything writing to `/` on w7 can
  fail with ENOSPC.
- Details and guard scripts: [../ops/shared-pod.md](../ops/shared-pod.md). Evidence: `notes/u5-pod-inventory.md` §2, §5-6.

## 11. Python environments present [measured 2026-12-02]

A co-tenant torch_xla 2.8 venv (libtpu 0.0.17; do not modify), a few older per-host JAX venvs (jax 0.6.2 on w0), uv +
CPython 3.12.15 on w0 only. **No glm-tpu env survived** the 2026-10-24
re-creation (`notes/u5-pod-inventory.md` §3).

## 12. History (absolute dates)

| Date (UTC) | Event | Evidence |
|---|---|---|
| 2026-06-27, 2026-08-23 | Full boot disk -> "Server refused our key" pod-wide; Jun 27 an oslogin toggle revived w1-w7 only; after Aug 23 the pod was re-created and re-queued | [ops-003](../incidents/ops-pod-infra/003-full-boot-disk-ssh-key-refused.md) |
| 2026-07-13..16 | Whole v4-64 re-created with new hostnames; disks wiped; bucket mirror had never existed | `notes/playbook-src/glm.md` incident 16 |
| 2026-07-30 | Bucket rsync cron died silently, unnoticed 3 weeks | [ops-007](../incidents/ops-pod-infra/007-backup-sync-silently-not-running.md) |
| 2026-08-26 19:13 | Unannounced maintenance reboot: tmux gone, gcsfuse dropped, tmpfs wiped; QR stayed ACTIVE, IPs unchanged | [ops-005](../incidents/ops-pod-infra/005-maintenance-reboot-wipes-tmux-mounts-tmpfs.md); `notes/k6-ops.md` §1c |
| 2026-09-24 | Host-RAM runaway on w0 (274 GB checkpoint on one host); `simulate-maintenance-event --workers=0` restarted the whole slice (8 workers dark 09:19:56); QR deleted and re-queued (new IPs) | [ops-001](../incidents/ops-pod-infra/001-host-ram-runaway-freezes-worker.md), [ops-002](../incidents/ops-pod-infra/002-maintenance-event-restarts-whole-slice.md) |
| 2026-10-24 02:40 | Last boot; home dirs re-created (VMs re-created, inferred) | `notes/u5-pod-inventory.md` §2 |
| 2026-12-02 | Inventory u5, collective bench m1; chips idle (`fuser /dev/accel*` empty on all 8) | `notes/u5-pod-inventory.md`, `notes/m1-collectives-measured.md` |

## 13. To measure next

Per-host HBM `bytes_limit` table at init (hosts differed by 20-70 KB in V4.1, `notes/LESSONS.md` §4.7), worker <->
`(y//2, z)` mapping (section 3), ICI bandwidth at >= 64 MiB, collectives under co-tenant load, xprof perf counters
on v4 (never probed). Done since 2026-12-03: xprof traces on all 8 hosts, per-collective device time 4 KB-4.7 MB,
bitwise replica agreement (section 4), 8-host aggregate GCS read (9.00-9.28 GB/s, section 9).
