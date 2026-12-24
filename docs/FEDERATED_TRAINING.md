# Federated local ASR training (experimental)

VoxBridge is intended to run inference offline. Training on free cloud
resources does not change the runtime's dependency on paid inference APIs.

## Why FedAvg, not cross-cloud DDP?

Colab and Kaggle are independent, ephemeral runtimes with variable free
availability, queues and networking constraints. Synchronous GPU DDP would
require reliable low-latency interconnects and persistent rendezvous.
This pilot instead uses **synchronous federated averaging (FedAvg)**:
each participant receives the same global model, independently updates it on
a disjoint shard, and returns its weights. The coordinator computes
`sum(n_i * weights_i) / sum(n_i)` in float64, then stores float32 weights.
This is sample-weighted model averaging, not identical to centralized AdamW
or per-minibatch gradient all-reduce.

The initial model is VoxBridge's existing causal GRU + CTC architecture (not
Moonshine, and not a complete translator). The first round starts from
deterministically initialized weights in a new lineage. Later rounds load the
previous verified global weights and reset local AdamW optimizers. There is no
automatic deployment, and no automatic recurring job.

## Experiment and controls

* Fixed verified Common Voice Rioplatense 1h train subset; exactly two
  deterministic, approximately clip-balanced shards, with no duplicated
  waveform content IDs. An entire epoch must finish on each worker.
* Two local epochs, fixed 128 hidden units, batch 16, AdamW learning rate
  0.001, two CPU threads. Compare with two epochs over all feasible train
  examples on one GitHub-hosted CPU, starting from the same parent.
* Verification binds the portable input inventory, stage/development
  fingerprints, architecture, vocabulary, code revision, campaign, round,
  shard and parent parameter fingerprint. Worker preparation verifies PCM
  content hashes. CTC-infeasible clips are counted and excluded explicitly;
  worker feasible counts must add up to the centralized count.
* The coordinator refuses missing/duplicate/stale updates, mismatched
  shapes or nonfinite weights, incomplete epochs, unchanged weights and
  corrupted packages. NPZ loading disables pickle; archive size is bounded.
* Only the coordinator scores the fixed Common Voice dev set. Report
  WER, nonempty hypotheses, errors, streaming replay compute/latency and
  real-time factor. Held-out test is not accessed. A lower WER on blank
  or incomplete output does not establish conversational usability.
* Report both workers' training durations, estimated wall-clock overlap
  (cross-machine clocks may be slightly offset; >5 s required), complete
  parallel phase wall time including the Colab setup/transfer, and serial
  training duration. These are not identical hardware or identical local
  optimizer trajectories; neither speedup nor improved WER is guaranteed.
* Private Drive stores the aggregated NPZ and validation summary with
  immutable names and verified readback, plus a separate attempt marker
  preventing silent reruns. No model weights, audio, transcripts or
  credentials are committed or uploaded to public Actions artifacts.

## Running

In PR #4, an owner-applied label on the same-repository research branch
launches a single bounded round after unit tests. After merge, the owner can
also manually dispatch the workflow.

| Label | Workers | Purpose |
| --- | --- | --- |
| `colab-federated-local` | Colab CPU + GitHub Actions CPU | Real fallback / orchestration proof |
| `colab-federated-kaggle` | Colab CPU + Kaggle CPU | Target cross-provider experiment |

Both require `COLAB_FREE_CONFIRMED=true`,
`COLAB_REAL_TRAINING_CONFIRMED=true`, `COLAB_EXEC_OAUTH_JSON`,
`COLAB_STORAGE_OAUTH_JSON`, the existing private storage proof and verified
`input-1h.zip`. The Kaggle mode also requires `KAGGLE_API_TOKEN`, the existing
private Kaggle dataset and a successful account/status preflight. Disable the
separate Kaggle schedule before submitting a federated round. A private
offline Kaggle notebook recreates the deterministic round-one global
parameters and checks their exact fingerprint before training. For later
rounds, inline compressed parent parameters are allowed only within a
conservative 900,000-byte total notebook source limit; a larger parent must
use a separate verified private handoff before provisioning. Never use the
notebook for private conversation media. It reads
the independently verified private dataset, and returns only a weights
archive and receipt. No Kaggle API key is sent to a notebook. Free quotas
and provider rejections remain authoritative; there are no automatic
retries, keep-alives, account switching, multiple Colab VMs, or paid GPU
requests. Only the exact Colab VM created for the round is deleted.

Set `COLAB_FEDERATED_CAMPAIGN` (default `fedavg-v1` for local proof or `fedavg-kaggle-v1` for independent Kaggle comparison) and
`COLAB_FEDERATED_SEQUENCE` (default 1, maximum four reviewed rounds).
For a subsequent round, increment the sequence only after reviewing the
previous summary and confirmed private checkpoint. If provider state is
ambiguous, inspect it before doing anything else; do not bypass the attempt
marker using new campaign names. After a verified rejected submission,
the owner may explicitly authorize **one** reviewed same-round Kaggle retry
(label `colab-federated-kaggle-retry` or manual retry input with Kaggle mode).
Require the original attempt marker, no successful checkpoint, no retry
marker, the same data/model/shard configuration except the corrected code
revision, successful read-only provider preflight and no active Colab
runtime before provisioning. Preserve both immutable attempt markers; do
not retry an ambiguous, running or successful submission. Pause when dev target is reached. If dev
WER/coverage stagnate, review the architecture or data before spending more
free compute. GPU and Moonshine/LoRA federation require their own validation.

## Current provider status

On 2026-12-23 the existing read-only Kaggle check
([Actions run 51472727183](https://github.com/marcell93/VoxBridge/actions/runs/51472727183))
still failed because `kernels.get` was denied and authenticated notebook
inventory was not confirmed. This is a real account/API blocker, not an
algorithm failure. No new Kaggle notebook was submitted. The Colab + GitHub
CPU mode can validate actual two-worker training without claiming Kaggle
was tested. Both providers must pass their own real round before claiming
Colab + Kaggle parallel training. The scratch model's earlier single-worker
development WER was 100% with blank output; distribution alone will not
solve this modeling problem or reduce inference latency.

## Real round 1: Colab + GitHub CPU (2026-12-23)

[Actions run 51473760461](https://github.com/marcell93/VoxBridge/actions/runs/51473760461)
passed its seven tests and the bounded real training round. Both workers
used the same global initialization; the private global checkpoint was
stored and read back successfully, and Colab runtime deletion was confirmed.

| Metric | Result |
| --- | ---: |
| Feasible train clips (Colab / GitHub) | 326 / 325 |
| Audio hours (Colab / GitHub) | 0.4923 / 0.5085 |
| Training seconds (Colab / GitHub) | 61.94 / 14.42 |
| Estimated training overlap | 6.76 s |
| Total distributed phase including provisioning and transfer | 103.33 s |
| Single-GitHub CPU control, two epochs | 27.12 s |
| Random parent dev WER | 115.08% |
| FedAvg dev WER | 100% |
| Serial control dev WER | 100% |
| Valid nonempty dev outputs, FedAvg / serial | 0/266 / 0/266 |
| FedAvg p95 compute time | 35.36 ms |

The overlap is approximate and hardware differs. This small experiment
demonstrates end-to-end federation, **not acceleration**: the distributed
phase was slower than the single-CPU training-only control. Moreover,
greedy CTC decoding collapsed to blanks for both candidates; WER and
inference compute are not evidence of conversational readiness. No
deployment or model promotion. The next research priority is to fix CTC
blank collapse and measure quality on larger data before scaling.

The owner also created a private empty Kaggle notebook. A new read-only
probe (label `kaggle-access-check`) checks owned inventory and existing
notebook status without logging notebook names, content or page tokens.
Kaggle CLI can prepend a pagination token to CSV/JSON; the parser now
handles this and refuses to infer absence from a denied status unless the
entire owned inventory and an existing readable notebook are confirmed.
