---
id: INC-serve-2026-11-11-sampler-rng-depends-on-batch-rows
title: Sampled tokens changed when a retry used fewer rows per batch; the sampler drew one random array per chunk
date: 2026-11-11 / open
project: other
tags: [symptom:drift, symptom:wrong-output, layer:sampler, layer:serving, hw:v4, stack:torch-xla]
status: mitigated
---

# Sampler RNG depended on batch rows

## Context
A torch_xla generation loop with temperature sampling (not greedy) on the shared v4-64 (another project).

## Symptom
A retry with half the rows per batch changed the sampled tokens of the same prompts.

## Root cause
One array of random numbers was drawn per chunk, shaped (new tokens, rows), so a prompt's samples depended on the
number of rows per batch and on its position in the chunk, not only on the request.

## How it was attacked
- What worked: noticed while retrying after a chip-memory fault ([load 023](../loading-checkpoints-memory/023-torch-xla-bridge-retains-first-call-inputs.md)).
- Dead ends: none recorded.

## Fix
Procedure: a retry must keep the rows per batch. Recommended design: key each sample on (request seed, absolute
position), e.g. with `jax.random.fold_in`, never on the batch layout.

## Cost
Unknown [no number in sources].

## Generalizable rule
Derive per-token randomness from (request seed, absolute position) only; any RNG drawn per batch or per chunk makes outputs
depend on batch-mates, row placement and retries.

## Evidence
- [private notes: shared-pod infra] ("Sampler RNG"); `ergo-private/notes/LESSONS.md` §8 item 17
- Related: [017](017-batched-serving-not-batch-invariant.md)
