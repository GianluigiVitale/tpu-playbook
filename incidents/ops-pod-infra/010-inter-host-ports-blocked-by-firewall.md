---
id: INC-ops-2026-07-16-inter-host-ports-blocked-by-firewall
title: Ray and custom inter-host ports silently blocked; only ssh and the TPU ports pass between pod hosts
date: 2026-07-16 / open (by design; work around it)
project: glm-5.x, deepseek-v4.1, other
tags: [symptom:hang, symptom:silent-failure, layer:network, layer:launcher, hw:v4-64, stack:vllm, stack:gcloud, layer:infra, layer:runtime, stack:tpu-inference, stack:jax]
status: mitigated
---

# Ray and custom inter-host ports silently blocked; only ssh and the TPU ports pass between pod hosts

## Context
v4-64 pod, multi-host serving/launch. Occurrences:
- glm-tpu, after the July 2026 recreation: Ray workers joined rc=0 but never appeared.
- deepseek-v4.1 serving on 6 hosts, 2026-10-26: Ray ports blocked.
- co-tenant project, Nov 2026: one host could not reach services on other hosts at a custom port.

## Symptom
```
Failed to connect to GCS at <head-ip>:6379
```
(GLM; workers report success, then never show up). co-tenant project: plain connection failure to a custom port.
Misleading evidence: host `iptables` shows `INPUT ACCEPT` with 8466 and 8470-8477 open (inventory 2026-12-02),
which suggests "any port works".

## Root cause
The GCP VPC firewall, not host iptables, is the binding limit. Between hosts it passes only tcp ssh and
8470/8471/8474/8476 plus one service port [reported]. The extra Ray rule `YOUR_RAY_FIREWALL_RULE` targets a per-pod-instance network
tag, so after a recreation it points at a dead tag.

## How it was attacked
- What worked: GLM read the new tag from the metadata server and re-pointed the rule; DeepSeek avoided new ports
  altogether.
- Dead ends: trusting host iptables as proof that a port is open.

## Fix
- GLM: `gcloud compute firewall-rules update YOUR_RAY_FIREWALL_RULE --target-tags=<tag from metadata server>` on the
  recreation checklist (`glm-tpu @ c01b7a78`).
- deepseek-v4.1: Ray-free SPMD executor (`TPU_MULTIHOST_BACKEND=spmd`, `executors/spmd_multihost_executor.py`): rank 0
  broadcasts worker calls through the JAX coordination-service KV store over 8474/8471. No firewall change needed.
  Its later audit found no flow control (a follower > 256 messages behind hangs silently) and no propagation of
  host-local exceptions (SIGABRT after a 300 s barrier).
- co-tenant project: relayed through SSH tunnels (+0.5-1.3 s per call).
- Do not change firewall rules on the shared pod without the owner.

## Cost
GLM: one draw lost as INFRA [reported]. co-tenant project: +0.5-1.3 s per relayed call [measured in source].

## Generalizable rule
On the shared pod, use only the ports already open (ssh, 8470/8471/8474/8476 plus one service port): put inter-host control on the
`jax.distributed` coordinator KV store and ICI/DCN collectives, and reach dashboards via `ssh -L`. Verify a port with
a real cross-host connect, not by reading iptables.

## Evidence
- `glm-tpu @ c01b7a78`; glm-tpu `RESEARCH_LOG` 2026-07-17 03:15
- [private notes: deepseek-v4-port] items 2, 10, 11 (on a private branch)
- [private notes: co-tenant project]
- [private notes: shared-pod infra]; `notes/u5-pod-inventory.md` §1; `notes/u6-critic.md` A5
- `ergo-private/notes/playbook-src/deepseek.md` incident 33; `notes/playbook-src/glm.md` incident 16
- Related: [009](009-pod-recreation-wipes-host-state.md)

## Second report of the same event (formerly mh-015)

This event was filed twice in the working notes, once as mh-015 (Ray workers never join and custom inter-host ports are unreachable). The second report is kept below, unedited apart from heading levels and links.

### Context
v4-64 `YOUR_TPU_NAME` (YOUR_ZONE).
- glm-tpu: the whole pod was recreated (all 8 disks wiped, new hostnames) on 2026-07-16; Ray-based vLLM serving.
- deepseek-v4-port V4.1 serving on w0-w5, 2026-10-26.
- co-tenant project services on some hosts, 2026-11.

### Symptom
- glm: Ray workers joined with rc=0 but never appeared: `Failed to connect to GCS at <head-ip>:6379`.
- V4.1 (2026-10-26 P2 bring-up): Ray ports blocked between hosts; `YOUR_RAY_FIREWALL_RULE` targeted an old pod tag
  (8477 SYN-SENT, 8474/8471 connect).
- co-tenant project: one host could not reach a custom port on other hosts.
- Misleading evidence: host `iptables` shows `INPUT ACCEPT` plus explicit ACCEPT for 8466, 8470-8477 and one service port, which led
  one inventory (u5, 2026-12-02) to conclude "8476 or any port is reachable".

### Root cause
The binding limit is the GCP VPC firewall, not host iptables: between hosts it passes only ssh and tcp
8470/8471/8474/8476 plus one service port. The `YOUR_RAY_FIREWALL_RULE` rule targeted a per-pod-instance network tag, and the pod
recreation minted a new tag, orphaning the rule. Confirmed in glm by re-pointing the tag; in co-tenant project by the
failed connection.

### How it was attacked
- What worked (glm): `gcloud compute firewall-rules update YOUR_RAY_FIREWALL_RULE --target-tags=<tag from metadata server>`;
  the INFRA classifier kept the bad draw out of the verdicts.
- What worked (V4.1): no firewall change at all. A Ray-free SPMD executor (`TPU_MULTIHOST_BACKEND=spmd`): rank 0
  broadcasts worker calls through the JAX coordination-service KV store, using only ports 8474 (jax) and 8471
  (megascale).
- What worked (co-tenant project): relay through ssh tunnels (+0.5-1.3 s per call).
- Dead ends: trusting host iptables as the reachability test.

### Fix
Put all inter-host coordination on the jax.distributed coordinator KV store and ICI/DCN collectives; no custom
inter-host sockets; expose servers and `/metrics` on w0 loopback and reach them with `ssh -L`. On the shared pod,
firewall changes are not ours to make. The SPMD executor brought its own failure-propagation bugs, see
[007](../multihost-launch-runtime/007-host-local-failure-not-propagated.md).

### Cost
glm: one draw tagged INFRA [reported]; co-tenant project: +0.5-1.3 s per relayed call [reported]; otherwise unknown.

### Generalizable rule
On a TPU pod assume only ssh and the TPU ports cross hosts. Test reachability with one `nc` probe between two hosts
before designing on a port, and after any pod recreation re-check firewall target tags.

### Evidence
- `glm-tpu @ c01b7a78` (RESEARCH_LOG 2026-07-16 23:55, 2026-07-17 03:15)
- [private notes: deepseek-v4-port] L14, [private notes: deepseek-v4-port] L43, [private notes: deepseek-v4-port] L19
- [private notes: co-tenant project] (via [private notes: shared-pod infra])
- `ergo-private/notes/u5-pod-inventory.md` §1; `notes/u6-critic.md` A5; `notes/LESSONS.md` item 38
- `ergo-private/notes/playbook-src/glm.md` #16; `playbook-src/deepseek.md` #33
- Related: [007](../multihost-launch-runtime/007-host-local-failure-not-propagated.md), [014](../multihost-launch-runtime/014-ray-workers-miss-custom-env.md), [../../ops/shared-pod.md](../../ops/shared-pod.md)
