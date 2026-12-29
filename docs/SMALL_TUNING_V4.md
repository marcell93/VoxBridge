# Small continuation v4 — recover, refine, retest

## Evidence from the previous run

[Round 3 workflow](https://github.com/marcell93/VoxBridge/actions/runs/52114748653)
and [aggregate results](https://github.com/marcell93/VoxBridge/pull/6#issuecomment-8135032468):
all seven arms completed their allotted training steps and independently
verified compact and full checkpoint readback. The best observed dev
WER was 5.88% (G), versus matching original base 7.20% and incumbent
7.09%. This is an observed development score, not a sealed test.

| Arm | Dev WER (%) observed |
|---|---|
| A, 2 epochs | 6.18–6.37 |
| B, 4 epochs | 6.15, 6.18 |
| C, rank 8 | 6.60 (one replay) |
| D, rank 16 | 6.41 (one replay) |
| E, both sites | 6.79 |
| F, augmented | 6.00 (one replay) |
| G, half LR | 6.22, 5.88 |

C, D and F were stopped during evaluation by the job limit, not lost
training. Nothing passed the strict matched gate; the streaming cadence
study also did not establish a speed-up. Do not compare latencies from
different runners or interpret first-final as end-to-end translation.

## Round 4

Use the same approved private 8h corpus (5,244 train and 266 dev clips),
fixed batch 8, encoder-only rank 4, 2 CPU threads, deterministic seed,
200-step validation, and the original pinned model and tokenizer.

| Arm | Verified parent | Additional epochs | LR vs original default | Augmentation |
|---|---|---:|---:|---|
| H | G | 2 | 0.25× | No |
| I | G | 2 | 0.25× | Yes |
| J | F | 2 | 0.50× | No |

Each starts from the parent's actual merged weights, with a fresh LoRA
adapter and optimizer, not a resumed optimizer state. Record parent
archive SHA and exact merged file hashes only privately. Train the
same bounded 1,312 steps, subject to the existing budget calculation,
and preserve the best dev checkpoint. H/I isolate added augmentation
from the same initialization; J explores the independent F lineage.
The stored adapter is relative to the verified parent, not by itself
applicable to the public original checkpoint.

The owner-only `small-continuation-run-v4` label triggers the free
CPU experiment. Private storage smoke validates the presence of prior
indexes and adapters and writes only synthetic bytes. New training
persists adapter and sharded full checkpoints before leaving the
training job. Separate independent jobs recover the prior B/C/D/F/G
arms and compare native INT8 export against the exact base and incumbent;
one new job compares H/I/J against those references and B/F/G.
Every group uses two opposite-order replays of the same full dev set
on the same runner, reports WER, latency, coverage, critical lexical
errors and strict gates, and bootstraps gains by **clip**, not by
counting repetitions as independent audio. Missing checkpoints or
exports cannot be silently accepted. Raw audio, weights, and full
score rows stay private. Reports are automatically added to this PR.
Local extraction is discarded after export to limit runner disk usage.

The independent latency workstream benchmarks G at native 100 ms chunks
and 200 ms update interval across available CPU affinity budgets (1/2/4
logical CPUs, when available), with reversed order and paired paced
confirmation only if accuracy and latency gates pass. Affinity is a
CPU budget, not a guarantee of exact ONNX thread counts.

Training and evaluation are bounded by separate job timeouts; expected
training time is roughly 1–3 hours per arm depending on runner speed,
with additional storage/export/replay time and maximum two concurrent
training arms. No guarantee of completion, availability, or reaching
5% WER. Neither sealed test, paid APIs, Scratch, nor production defaults
are affected. Free-only confirmations remain required. No model
promotion without separate held-out and target-device validation, plus
full STT→translation→TTS conversational evaluation.

## Verification

Tests cover immutable checkpoint restoration, wrong-lineage and corrupt
adapter rejection, clustered bootstrap and fixed arm/run identities;
previous tuning, ASR and Colab test suites run before storage.
