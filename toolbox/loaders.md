# toolbox / loaders, staging and conversion

These tools get weights from the source into HBM. They cover checkpoint censuses, staging to the same-region bucket,
packers with seals, stream and ranged-GET loaders, dtype patches and integrity checks. Repo keys and refs are in
[README.md](README.md). Background: [../ops/buckets-and-cost.md](../ops/buckets-and-cost.md).

Rules these tools encode:

- **Stream, never buffer.** One host's RAM runaway (274 GB on w0) cost the whole pod (AGENTS.md hard rule 3).
- **No gcsfuse for weights.** It ran at 4 MB/s, or 1045 s per shard.
- **Ranged GETs of exact objects.**
- **Hash per range and union-check on the controller.**
- **Assert that every parameter was loaded.**
- **Keep the native quantized format, and decode on the device.** "Dequantize the checkpoint to bf16" was an OOM trap
  (glm #46).

---

## TOOL-checkpoint-census: header-only safetensors census

- **What**: It reads only the safetensors headers and the index, never the payloads. It reports dtypes, scales,
  exclusions and partitions. It **refuses servers that do not honour range requests**, so it can never download a
  payload by accident.
- **Path**: QT [private notes: qwen-flash-v6e].
- **Maturity**: production (proven).
- **Caveats**: Extend it with the checks for the format at hand. For MXFP4, every `[E,out,in/2]` nibble tensor needs an
  E8M0 scale `[E,out,in/32]`, and there must be no orphan scales (`notes/k4-qwen.md` item 15).
- **Incidents**: ops-infra #20 (for quantized checkpoints, the format matters more than the model); mxu #11 (the model
  bucket was emptied and the checkpoints had to be re-identified).
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory"; `notes/k4-qwen.md`.

## TOOL-stage-to-gcs: resumable, LFS-sha-verified HF-to-GCS staging

- **What**: It streams a model from HF into the bucket. The transfer can resume, every file is checked against its HF
  LFS sha, and a guard stops it before it fills the boot disk. `verify_runai_snapshot.py` smoke-tests the metadata the
  Run:ai streamer needs. `setup.sh` sets up the environment.
- **Path**: QT [private notes: qwen-flash-v6e] (repo root).
- **Maturity**: production (proven).
- **Caveats**: Stage only into the same-region bucket. Cross-continent copies cost tens of dollars per day in egress.
- **Incidents**: ops-infra #3; mxu #10; qwen A19 (the spot pod disappeared, and the work was redirected).
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-dsv4-staging: DSV4 native staging, inventory and (unused) bf16 conversion

- **What**:
  - `stage_native_uc.sh` and `stage_base_to_gcs.py` stage the native checkpoint into the same-region bucket.
  - `dsv4_weight_inventory_probe.py` and `dsv4_engine_build_probe.py` probe the weight inventory and the engine build.
  - `convert_native_to_bf16.py` converts to bf16. It is **unused** now.
- **Path**: MOE [private notes: deepseek-v4-port].
- **Maturity**: production. The converter is a dead end.
- **Caveats**:
  - A pre-converted bf16 checkpoint caused a host-RAM OOM at the 32-chip load (deepseek #8).
  - `MOE_REQUANTIZE_WEIGHT_DTYPE=bfloat16` looked right and was numerically wrong (deepseek #9).
- **Incidents**: deepseek #8; deepseek #9; glm #46.
- **Evidence**: `notes/playbook-src/deepseek.md` incidents 8-10 and "Tooling inventory".

## TOOL-runai-streamer: Run:ai streamer from GCS, with the E8M0 dtype patch

- **What**: vLLM `load_format="runai_streamer"`, with concurrency 32 and a 32 GiB memory limit, streams the safetensors
  directly from GCS. The fork maps the safetensors dtype `F8_E8M0` to `torch.float8_e8m0fnu`, which the streamer's
  dtype map lacked. Without the patch, every scale tensor raised a KeyError.
- **Path**: FORK [private notes: tpu-inference fork] (`_maybe_patch_for_deepseek_v4`, around L106-115).
- **Maturity**: production (DSV4-Flash).
  - 159 GB loaded in about 3.5 min, at 12.3 GiB/s aggregate (211-218 s per host).
  - A single stream ran at 94 MB/s.
  - 46 sampled tensors were byte-identical [reported].
- **Caveats**:
  - Check that the streamer's dtype map covers exotic dtypes (e8m0, e4m3).
  - In the GLM era, the streamer combined with the fused FP8-dequant loader **silently zeroed tensors**. Hash and
    finite-check the loaded tensors.
  - Through gcsfuse the same load took 70 min to 2 h: a 50 GB cache below a 159 GB model meant 5.7 re-downloads.
- **Incidents**:
  - deepseek #10: gcsfuse file-cache thrash.
  - qwen D5: the streamer did not know `F8_E8M0`.
  - glm #1: the engine lottery.
  - glm #2 / qwen D1: `t2j` zero-copy views were read after free.
- **Evidence**: `notes/playbook-src/deepseek.md` incident 10; `notes/k3-deepseek.md` §2; `notes/u2-other-repos.md`.

## TOOL-v41-packed-cache: per-host packed expert cache from ranged GCS reads

- **What**: Each host builds its own packed cache. It reads through the GCS JSON API with ranged reads: 32 streams,
  coalesced spans, and the next layer prefetched while the current one is repacked. The cache goes to `/dev/shm`.
  `verify_cache.py` checks the cache with sha256 and an inverse unpack against an independent fetch. `stage.sh` and
  `run_host.sh` drive it on each host.
- **Path**: FORK [private notes: tpu-inference fork],
  a loader test in the fork. Also
  `scripts/dsv41_serve/stage_experts.py`.
- **Maturity**: production (DSV4.1 on w0-w5). [reported, `notes/k3-deepseek.md` §2]:
  - The build took 198-237 s for 58 GB per host. The repack took 162-168 s on 16 threads, overlapped with the reads,
    and the write took 18 s. Each host made 1,087-3,087 range requests.
  - Materialising from the cache took 3.2-4.2 s per 17.09 GiB chip set, and loading all weights took 47-48 s per host.
  - Verification passed 201/201 files per host by sha256. The inverse unpack of 36 sampled sets matched an
    independent `gcloud storage cat -r` fetch with 0 mismatches over 188.7M codes each.
- **Caveats**:
  - Assert the pack, meta and source revision of any cache at load. A stale tile size once decoded silently wrong.
  - tmpfs is lost on reboot. Rebuild from the bucket by sha, idempotently.
- **Incidents**: deepseek #41 (the serving load did not check that every parameter was loaded); deepseek #31 (KV cache
  over-allocated 2 times, and 53.8 GB of decode temporaries).
- **Evidence**: `notes/k3-deepseek.md` §2; `notes/LESSONS.md` §4 #12.

## TOOL-glm-pack: source inventory, placement plan, packer and sealed sharded state

- **What**: The pipeline:
  1. `checkpoint mark-source` writes `SOURCE_COMPLETE.json` with the sha256 of every shard, checked against the HF LFS
     sha.
  2. `source_inventory.py` reads only headers and the index, and writes a self-hashed `source_inventory.json`.
  3. `placement.py` holds payload-free rules for each slot.
  4. `pack_worker.py` writes, on each host and CPU only, pre-sized safetensors slot files with `np.memmap` and `pwrite`,
     with a sha256 per file and per tensor, fsync, and an atomic rename.
  5. The controller seals the manifest.
  6. The loader `safe_open`s each slot file, puts each tensor on its device, and assembles the global arrays with
     `make_array_from_single_device_arrays`.

  `--compare-seal --tensors 8` re-derives N tensors per slot from the source in a dry run and compares them with the
  manifest.
- **Path**: GLM `glm_tpu/model_loader/{source_inventory,source_marker,placement,pack_worker}.py`,
  `glm_tpu/model_loader/sharded_state/{format,writer,manifest,seal,verify,loader}.py`, `glm_tpu/executor/pack_job.py` @
  `main 005cd6b3`.
- **Maturity**: production (GLM v1.0.x).
  - 32 files, 786 GB in total, about 98 GB per host in `/dev/shm`.
  - The pack through a read-only gcsfuse mount took 2 h 40 min [reported].
- **Caveats**:
  - systemd-logind `RemoveIPC` deletes `/dev/shm` files when the user's last session ends. Run
    `loginctl enable-linger`. This lost a first pack on six hosts.
  - `_host_tensor` rejects any U8 tensor that contains `0x7F` or `0xFF`. That is correct for FP8 and **wrong for
    MXFP4** nibbles and E8M0 scales.
  - Prefer ranged GCS reads over memmap through a mount.
- **Incidents**: glm #40 (logind RemoveIPC killed agent sessions); glm #37 (GLM-5.3 source acquisition failed on one
  shard); glm #16 (pod recreated, the backup mirror was empty).
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §5; `notes/k1-glm-main.md` (compare-seal); `notes/METHODOLOGY.md` §3 #29.

## TOOL-ergo-loader: ranged-read loader with a byte-range plan, cache and verification (production)

- **What**:
  - `source.py` provides `GcsSource`, which is allowlisted to `gs://YOUR_BUCKET/models/Ergo-mxfp4/` and never
    lists. Local sources are also supported.
  - `safetensors_index.py` parses the index and the ranged headers.
  - `plan.py` builds a per-host byte-range plan and merges adjacent ranges.
  - `layout.py` holds the placement table.
  - `load.py` sends the raw u8 experts to the device, then repacks them on the device with a jitted, memory-admitted
    `shard_map`, chunked over experts.
  - `verify.py` runs header, finite and scale-range checks, with no nibble-byte rejection, plus crc32 manifests and
    post-load device checksums.
  - `shm_cache.py` is an optional `/dev/shm` chip-block cache.
  - `reference/stream.py` is the oracle's streamed loader, one layer at a time.
  - `scripts/tpu/load_check.py` measures GB/s per host.
- **Path**: ERGO `ergo_tpu/loader/{source,safetensors_index,plan,layout,load,convert,verify,shm_cache}.py`,
  `ergo_tpu/reference/stream.py`, `scripts/tpu/load_check.py`, tests `tests/loader/` (fake GCS).
- **Maturity**: used on the pod (2026-12-03: real checkpoint loaded on all 8 hosts; with the LD1 knobs the full
  64-layer load takes 81 s per rank, [load-026](../incidents/loading-checkpoints-memory/026-full-model-load-8x-slower-than-estimate.md)).
- **Evidence**: module docstrings; `ergo-tpu-v4-64/docs/DESIGN.md` §7.

## TOOL-models-fetch: same-region model copy with RAM staging

- **What**: `models_bucket.sh` maps the region to its bucket and refuses cross-region copies. `fetch_models.sh` stages
  the models in RAM.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production (tested).
- **Caveats**: The bucket map belongs to the MXU project. See TOOL-bucket-guard in
  [guards-preflight.md](guards-preflight.md).
- **Evidence**: `notes/k5-mxu.md` §4.

## TOOL-artifact-io: C-contiguous safetensors write with reload verification

- **What**: It writes contiguous safetensors and reloads them to verify the write.
- **Path**: QT [private notes: qwen-flash-v6e].
- **Maturity**: production (small, reusable).
- **Incidents**: qwen A12 (report tensors were persisted with a transposed, non-C-contiguous layout).
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-synthetic-ckpt: synthetic checkpoints in the real format

- **What**: `make_ckpt.py` writes a multi-shard safetensors checkpoint in the real Ergo format, and `quantize.py`
  quantizes it. GLM keeps a frozen tiny synthetic checkpoint that exercises the real runtime path (load, programs,
  generate).
- **Path**: ERGO `ergo_tpu/synthetic/{make_ckpt,quantize,configs}.py`; GLM
  `tools/equivalence/fixture.py` @ `main 005cd6b3`.
- **Maturity**: production (GLM); prototype (ERGO).
- **Caveats**:
  - Synthetic weights are not a correctness signal.
  - The GLM generator once made the replicas unequal, which invalidated the early speed numbers.
  - All-ones norms in fixtures hide bugs.
- **Incidents**: glm #32.
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §11; `notes/METHODOLOGY.md` §1.1.
