# hardware/

Per-target facts an agent needs before designing sharding, kernels or memory budgets: chips per host, HBM, host RAM,
topology and wraparound, measured collective latency, known compiler/kernel quirks for that generation, and how to get
capacity. Label every number [measured]/[reported]/[estimate] with date and versions.

| Page | Scope |
|---|---|
| [v4-64-pod.md](v4-64-pod.md) | A shared on-demand v4-64 pod: topology, hosts, measured collectives, guards |
| [tpu-v4.md](tpu-v4.md) | TPU v4 generation in general (v4-8 single host, v4 quirks, env pins) |
| [v5e.md](v5e.md) | TPU v5e (v5litepod-*): capacity, quirks, numbers |
| [v6e.md](v6e.md) | TPU v6e (Trillium): capacity, quirks, numbers |
