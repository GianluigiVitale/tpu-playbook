# ops/

How to operate on shared TPU infrastructure without breaking it for others or burning money and usage limits.

| Page | Scope |
|---|---|
| [shared-pod.md](shared-pod.md) | Co-tenants on a shared multi-host slice, what not to touch, guards, locks, etiquette |
| [buckets-and-cost.md](buckets-and-cost.md) | One same-region bucket, listing/sync rules, egress and storage cost |
| [launch-and-recovery.md](launch-and-recovery.md) | Launch pattern, preflight, monitoring without SSH, stop/kill, recovery after reboot |
| [long-jobs-with-agents.md](long-jobs-with-agents.md) | Detached jobs, handover files, waiter scripts, agent context and usage discipline |
