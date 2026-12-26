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

## Real Colab + Kaggle infrastructure round (2026-12-24)

The bounded CPU comparison completed successfully ([Actions run
51510770477](https://github.com/marcell93/VoxBridge/actions/runs/51510770477)).
The two independently verified contributions were merged, read back from
private storage, and the created Colab runtime was deleted. The transport
source was 64,061 bytes. Only aggregate research measurements are recorded
here; no audio, transcript, private checkpoint, or credentials are published.

| Metric | Result |
| --- | ---: |
| Train clips | 651 (326 + 325) |
| Train audio hours | 1.00076 |
| Colab / Kaggle effective training seconds | 47.60 / 43.52 |
| End-to-end distributed seconds | 322.54 |
| Estimated overlap | 0 s |
| Single-CPU control training seconds | 39.53 |
| Combined / single-CPU WER | 100% / 100% |
| Combined nonempty dev outputs | 0 / 266 |
| Combined p95 computation | 37.73 ms |

This is a successful infrastructure proof, not a speed or recognition
improvement. The original two-epoch recipe remains reproducible; it is
not promoted.

## Coverage-v2 quality campaign and bounded continuation

**Research hypothesis, not a new production model version.** The
`ctc-coverage-v2` recipe uses causal 20 ms frame sampling (the 25 ms
analysis window is unchanged), a deterministic lower initial blank bias,
a bounded nonblank occupancy penalty, and a two-epoch weak monotonic
alignment warmup. The unmodified CTC label sequence remains the target;
greedy streaming decoding is unchanged in principle and does not force
tokens or mask blank. The warmup alignment is approximate, not ground
truth. Only real held-out dev scoring can show whether this helps.

The first pilot is 16 epochs or a 20-minute training budget, whichever
comes first. It runs on a CPU in GitHub Actions before consuming more
limited Colab/Kaggle sessions. Every complete epoch has an atomic local
model/optimizer snapshot; every four epochs (and at a normal budget stop)
an evaluated checkpoint is stored under its immutable epoch identity in the
dedicated private Drive folder and read back. If the job is abruptly
interrupted, resume from the last **durably saved** block, not the discarded
partial epoch. Resume preserves the optimizer, epoch, deterministic shuffle
and exact recipe/data identity. The source, feature extractor, corpus,
and validation split are fingerprinted. No training text or weights are
logged or published. Aggregate WER, nonempty coverage, critical word
mismatches and computation/streaming latency are logged.

- Owner label `quality-pilot`: initial bounded session.
- Owner label `quality-resume`: discover the newest private epoch and
  resume from it, never overwrite an existing result.
- Owner label `quality-plan`: read-only dataset/checkpoint availability.
- Repository variables: `QUALITY_CAMPAIGN`, `QUALITY_STAGE` (1h, 4h, 8h,
  full), `QUALITY_TARGET_EPOCHS` (1–200),
  `QUALITY_BUDGET_MINUTES` (5–90; default 20).
- The optional daily schedule operates only after the workflow is on the
  default branch, in a public repository, with explicit
  `QUALITY_DAILY_TRAIN_ENABLED=true` and existing free-research
  confirmations. It is off by default. It does not retry a recorded
  failed attempt, skip a missing dataset, or run indefinitely. It pauses
  for review at the dev target, the epoch cap, or a measured plateau
  after warmup. A private repository must use owner-reviewed/manual runs
  within its own Actions allowance.
- Stages need their own verified private Common Voice train/dev input; use
  the existing `colab-remote-bootstrap` and private Kaggle bootstrap for
  the selected stage. A stage change is a new experiment, not a resume
  with different data. No YouTube or private conversation audio is fetched.
- A research candidate must have at least 95% nonempty dev outputs
  and WER below 100%. To mark a candidate as better than another
  eligible candidate, require at least 0.1 percentage points WER improvement,
  no lower coverage, and no increase in critical lexical mismatches.
  These are research gates, **not release approval**. Independent
  speaker/device holdout, streaming conversation testing and licensing
  review are still required before versioning or deployment.

### Federated continuation of the new recipe

The owner-reviewed `colab-federated-quality` label selects the new
recipe/campaign and eight local epochs by default; it refuses to start
unless the chosen private serial-pilot checkpoint passes measured WER and
coverage gates on the same exact stage and validation split. Its first
round uses the common deterministic initialization. Train data is split
by verified clip identity, no dev/test training. It queues Kaggle first,
waits for the provider to report running, then provisions a single
eligible free Colab CPU. This aims to overlap actual training, without
assuming queue/transfer time is training. The receipt still measures
clock-derived overlap and elapsed time; the coordinator runs a matched
serial control.

For subsequent rounds, a tentative merged checkpoint may be explicitly
rounded to IEEE float16 and expanded back to float32. The full and rounded
models are separately evaluated; compact transport is permitted only if
WER is not worse by more than 0.1 percentage points and coverage and
critical errors do not regress. A compact parent is verified as **exactly
representable** and its expanded float32 fingerprint must match on both
providers; no silent lossy reconstruction. Training itself remains
float32. This research option limits round-two notebook source size; if
the compact gate fails, preserve the full checkpoint and stop before
provisioning the next round. No private dataset publishing workaround.

The federated workflow recognizes
`COLAB_FEDERATED_STAGE`, `COLAB_FEDERATED_EPOCHS`,
`COLAB_FEDERATED_QUALITY_CAMPAIGN`, and
`COLAB_FEDERATED_QUALITY_EPOCH` (selected pilot checkpoint, default 16).
The existing owner-only round/attempt markers and free-plan/API eligibility
checks are retained. The synchronous Colab RPC is still bounded to one
short worker segment; hours of training require successive reviewed
rounds or bounded quality sessions, not a long uninterruptible RPC.
GPU experiments remain separately opt-in and require their own validation.
No guarantee of provider quota availability or conversational readiness.

### Data-stage expansion without redundant downloads or GPU launches

The owner-only labels `quality-bootstrap-4h`, `quality-bootstrap-8h`
and `quality-bootstrap-full` prepare the corresponding original licensed
Common Voice train/dev stage in private Drive. The workflow checks for an
existing private stage first and skips the download when already present.
The 1h stage is not overwritten. Use `quality-plan` to see which stages
exist. Once a stage is ready, the owner-only labels `kaggle-data-4h`,
`kaggle-data-8h` and `kaggle-data-full` reuse that verified portable Drive
input rather than downloading Common Voice a second time. They create only
an absent private Kaggle dataset, do not update an existing dataset and do
not start a notebook or GPU. Unknown/denied provider status fails closed.
The resumed quality campaign defaults to a 48-epoch ceiling when the owner
has not supplied a different target. The initial pilot remains 16 epochs.

### Coverage-v2 real serial pilot (2026-12-24)

[Actions run 51513517475](https://github.com/marcell93/VoxBridge/actions/runs/51513517475)
completed 16 epochs on 651 clips (1.00076 hours); effective training was
96.88 seconds and the session including evaluation and storage was
129.97 seconds. All four block checkpoints were verified in private storage.

| Epoch | Dev WER | Nonempty outputs | p95 compute |
| ---: | ---: | ---: | ---: |
| 4 | 99.92% | 266/266 | 26.19 ms |
| 8 | 100% | 0/266 | 26.03 ms |
| 12 | 100% | 0/266 | 25.71 ms |
| 16 | 100% | 0/266 | 25.99 ms |

The recipe temporarily restored output coverage but did not achieve useful
recognition; later epochs collapsed. Do not spend further federation compute
on this result. The preflight now additionally requires WER <= 95%, not
merely an almost-empty improvement below 100%. The 5% project target is
unchanged.

A separate `ctc-alignment-v3` hypothesis uses causal 30 ms sampling and a
transcript-constrained Viterbi CTC path with a persistent nonblank-token
auxiliary loss. Repeated labels require intervening blanks. The inferred
alignment is only a training objective; greedy validation/inference never
uses reference text or forces nonblank predictions. This is a new
initialization/recipe experiment, not a retry of the failed v2 experiment.
It retains the 16-epoch bounded pilot and the stricter 95% WER / 95% coverage
research gate. Owner labels `quality-pilot-v3`, `quality-resume-v3` and
`colab-federated-alignment` select separate immutable v3 campaigns.
The federated run is gated on the exact recipe/data fingerprint and a
qualifying real serial pilot. There is no promotion solely because
training loss decreases.

### Alignment-v3 real serial pilot (2026-12-24)

[Actions run 51514536620](https://github.com/marcell93/VoxBridge/actions/runs/51514536620)
completed the 16-epoch 1h pilot (651 training clips, 266 development clips).
Effective training took 118.28 s; the measured session took 147.23 s.
Each checkpoint was read back from private storage.

| Epoch | Dev WER | Nonempty outputs | p95 compute |
| ---: | ---: | ---: | ---: |
| 4 | 100% | 0/266 | 20.945 ms |
| 8 | 99.92% | 266/266 | 20.920 ms |
| 12 | 99.92% | 266/266 | 21.529 ms |
| 16 | 99.74% | 266/266 | 21.241 ms |

Coverage recovered, but WER remains unacceptable. No checkpoint meets
the 95% WER research gate, much less the 5% objective.

### Controlled 48-epoch comparison

The owner-only `quality-compare-48` PR label triggers two independent
GitHub-hosted CPU workers in parallel, after the quality tests pass:

| Arm | Starting point | Target | Session budget |
| --- | --- | ---: | ---: |
| Common Voice 1h | Verified v3 epoch 16, including optimizer state | 48 epochs | 20 min |
| Common Voice 4h | Same v3 deterministic initialization, new campaign | 48 epochs | 60 min |

The 4h input was prepared and read back privately in
[run 51514537921](https://github.com/marcell93/VoxBridge/actions/runs/51514537921).
Both experiments verify the dev identity against the 1h epoch-16 receipt
before training. The 4h arm starts at epoch zero so the final comparison
isolates training-data size at equal epochs; it is not a warm-start
continuation on the larger corpus. Only this explicitly selected
comparison ignores the plateau stopping criterion. Accuracy target,
invalid data/metrics, free-only confirmations and resource limits
continue to apply. Separate campaign names and concurrency locks protect
each immutable optimizer checkpoint. Every four epochs, score the same
dev clips and verify the private checkpoint before recording metrics.

The workflow report posts aggregate per-block WER, output coverage,
critical lexical mismatches, finalization within 700 ms, compute p95
and session timing directly to this PR. It also reports incomplete or
missing results rather than declaring a success. Neither the private
corpus nor weights, transcripts, private identifiers or storage receipts
are published. No paid inference or GPU services are used. This is a
controlled training-data/epoch experiment, not a distributed weight
merge or an end-to-end conversational-latency test. Do not promote a
model before independent held-out and device-level evaluation.

### Completed 48-epoch comparison (2026-12-24)

[Actions run 51575221179](https://github.com/marcell93/VoxBridge/actions/runs/51575221179)
and [the complete PR #4 report](https://github.com/marcell93/VoxBridge/pull/4#issuecomment-8031861726)
confirmed both arms reached epoch 48 with immutable private checkpoints
and the same 266 development clips. The 1h arm used 651 clips (1.001 h)
and continued from epoch 16; the 4h arm used 2,609 clips (4.001 h) and
started at epoch zero. Effective training/session seconds: 337.86/421.04
for the 1h continuation (118.28 additional effective seconds in its
prior pilot), 1,035.32/1,136.35 for 4h.

| Epoch | 1h WER % | 1h p95 compute ms | 4h WER % | 4h p95 compute ms |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 100.00 | 20.945 | 98.42 | 23.85 |
| 8 | 99.92 | 20.920 | 99.66 | 24.09 |
| 12 | 99.92 | 21.529 | 99.06 | 24.84 |
| 16 | 99.74 | 21.241 | 100.64 | 23.91 |
| 20 | 99.89 | 38.45 | 104.19 | 25.41 |
| 24 | 99.74 | 38.53 | 106.00 | 24.99 |
| 28 | 98.68 | 38.16 | 106.60 | 25.14 |
| 32 | 100.11 | 39.01 | 104.26 | 24.65 |
| 36 | 99.66 | 38.45 | 99.89 | 25.28 |
| 40 | 98.49 | 38.22 | 99.85 | 25.34 |
| 44 | 99.21 | 38.50 | 110.07 | 25.39 |
| 48 | 98.91 | 38.29 | 99.70 | 25.26 |

All measured blocks from epoch 20 onward in the 1h continuation and
all 4h blocks produced 266/266 nonempty outputs, 21 critical lexical
mismatches and 266/266 finals within 700 ms. The first 1h block at epoch
4 had 0/266 nonempty outputs; epochs 8–16 had 266/266. The original linked
reports preserve the complete per-block detail. WER may exceed 100%
because of insertion errors. Best WER was 98.49% (1h, epoch 40) and
98.42% (4h, epoch 4); neither passed the research gate. Timing comparisons
across different hosted CPUs are not controlled, and compute time is not
conversation latency. Keep these checkpoints research-only. There is no
evidence that increasing epochs or data alone solves the failure.

See [ASR_RESEARCH_V2.md](ASR_RESEARCH_V2.md) for the follow-up design.
