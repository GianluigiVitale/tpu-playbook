# incidents/

Diagnosed failures, one file per incident, filed by the layer where the root cause was. Template:
[../templates/incident.md](../templates/incident.md). File name: `<NNN>-<slug>.md` (next free number in the category); the date is in the front matter.
Cross-category index by symptom / layer / hardware / stack: [../INDEX.md](../INDEX.md).

| Category | Scope |
|---|---|
| [numerics-parity/](numerics-parity/) | Wrong or drifting outputs vs the reference: dtype/precision, rounding floors, golden tests, MXU numerics |
| [kernels-pallas-mosaic/](kernels-pallas-mosaic/) | Pallas / Mosaic kernels: lowering errors, tiling limits, VMEM, wrong results inside kernels |
| [compiler-xla-compile/](compiler-xla-compile/) | XLA compile time, recompiles, cache keys, compile-time OOM, HLO surprises |
| [multihost-launch-runtime/](multihost-launch-runtime/) | Multi-host init, coordinator, hangs, process ids, launchers, chip held, teardown |
| [loading-checkpoints-memory/](loading-checkpoints-memory/) | Weight loading, conversion, host RAM, HBM budget, tmpfs, gcsfuse |
| [collectives-sharding-perf/](collectives-sharding-perf/) | Mesh layout, collectives latency, sharding choices, throughput and latency regressions |
| [serving-api-engine/](serving-api-engine/) | vLLM / tpu-inference / custom engines: scheduler, KV cache, API, sampler, tokenizer |
| [ops-pod-infra/](ops-pod-infra/) | Pod/queued resources, SSH, disks, buckets, cost, maintenance reboots, monitoring |
| [process-agents-evaluation/](process-agents-evaluation/) | Agent workflows, usage limits, claims vs evidence, evaluation and publication mistakes |

Search: `grep -rl "symptom:<tag>" incidents/`. Sources: `ergo-private/notes/playbook-src/*.md` (migrated 2026-12-02).
