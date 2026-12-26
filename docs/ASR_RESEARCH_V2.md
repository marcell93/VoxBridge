# ASR research v2: diagnose learnability, adapt pretrained models

## Why change direction?

The 48-epoch Scratch comparison failed the recognition gate at both
data budgets; see [FEDERATED_TRAINING.md](FEDERATED_TRAINING.md).
In the previous real Colab experiment, Small ES 1h LoRA achieved
7.09% → 6.86% WER on the Common Voice dev split, but first-final p95
regressed from 683.419 to 1180.782 ms, RTF p95 from .696 to .859,
and critical lexical mismatches from 0 to 1. These are development
observations, not a deployment approval
([PR #4 report](https://github.com/marcell93/VoxBridge/pull/4#issuecomment-7998475693)).
Do not confuse Common Voice dev WER with the historic conversation
benchmark WER or with actual speaker-to-speaker translated audio latency.

## Independent experiments

The owner-only `asr-research-v2-run` label on the
`research/asr-learnability-v2` PR starts four independent CPU jobs after
unit tests. Each reads and verifies the existing private Common Voice
1h train/dev-only bundle, with 651 train and 266 dev clips expected.
No new data download, GPU provisioning, paid API, scheduled training,
test set, automatic version increment or promotion. Jobs are bounded by
GitHub Actions timeouts and use standard CPU runners, not Colab/Kaggle
GPU quota. Only anonymized aggregates are uploaded or commented;
checkpoints are immutable and verified in the dedicated private Drive.

### Scratch learnability gate

Use exactly 16 deterministically selected feasible train clips between
2 and 8 seconds (at least three words). Compare three identical random
initializations, batch 4, at most 180 epochs / five minutes each:

- Alignment-v3 control, with its original 30 ms sampling and objective.
- Full 10 ms causal frames, per-frame normalization, standard CTC.
- Same normalization and CTC, with a fixed monotonic alignment auxiliary
  loss that fades to zero over the first 24 epochs. This differs from
  self-reinforcing model-derived Viterbi paths. The forced training path
  includes blanks for repeats. Inference sees no reference text.

Record train WER, CER, direct greedy CER without the silence tail,
fraction of blank frames, coverage, compute p95 and optimization loss.
Streaming inference uses the same framer as training. A synthetic
optimizer positive control with exact frame labels tests the basic learning
mechanism. A first synthetic warm-up/CTC check reduced loss but decoded the
wrong tokens; see [failed initial gate](https://github.com/marcell93/VoxBridge/actions/runs/51951256557).
The actual CTC hypotheses must still satisfy the separate real-audio
memorization gate; synthetic loss or oracle-alignment accuracy alone is
not evidence of speech recognition. The
memorization gate is 100% nonempty, CER <=10%, WER <=30% on the
16 training clips; **not** a generalization or release gate. If none
passes, do not start a larger Scratch run. If one passes, select using
only train probe metrics and start a new random 1h, 16-epoch pilot;
evaluate the untouched dev split every four epochs, persist optimizer
checkpoints privately, and report partial progress if budget expires.

### Tiny and Small supervised adaptation

Use independent official Spanish streaming checkpoints (resolve a
public Hugging Face revision once, pin during each arm), encoder-only
LoRA, rank 4, batch 8, one full nominal epoch, eval every 25 steps.
The prior GPU trainer was not resumable inside an arm; these jobs
preserve completed adapters, full adapted weights and receipts.
Using encoder-only low rank and one epoch is an explicit initial
controlled choice, not a claim that it is the optimal recipe.
Use the existing pinned export stack and real native INT8 streaming
replay, with identical dev inputs, baseline and candidate on the
same CPU. Measure WER, critical words, coverage, first-final p95,
compute p95, RTF p95, and finals within 700 ms. The existing paired
research policy requires ≥0.2 percentage point improvement, no
critical/completeness regression, valid final times and bounded
first-final and RTF regression. A pass only unlocks further testing.

### Reference-filtered Tiny sequence distillation

Run the pinned public Small Spanish streaming model on **train only**
using native incremental audio. Select non-identical teacher hypotheses
with word edit ratio ≤20% against the human train reference, same critical
number/negation sequence, valid short text. Deterministically substitute
at most 25% of train targets; retain all audio, other human annotations
and the original untouched dev manifest. If none qualifies, skip the
redundant arm. A new derived local manifest has a distinct fingerprint.
Train Tiny with the exact same nominal LoRA recipe as the supervised
arm and compare against an unadapted Tiny baseline on the same CPU.
Compare WER versus supervised Tiny only if their public base revisions
match; cross-runner latency comparisons are not controlled. This is
sequence-level, reference-filtered distillation, not logit distillation
or automatically superior ground truth. No teacher text is published.
[Upstream model license](https://github.com/moonshine-ai/moonshine/blob/main/docs/license.md)
describes streaming models as MIT; verify all model/data notices before
any distribution. All candidate checkpoints remain private.

## Real-world quality gate

A lower WER on scripted development audio is insufficient. Keep the
original test and conversation benchmarks sealed for final selection,
and require independent representative speech/device testing, real
paced Spanish/English streaming, no lost utterances or critical errors,
and measured speaker-to-speaker time to first synthesized audio on the
target Windows hardware. Do not promote or change runtime defaults
until a candidate passes the complete release protocol.

## Completed 1h results (2026-12-26)

[Run 51951489526](https://github.com/marcell93/VoxBridge/actions/runs/51951489526)
and [aggregate PR report](https://github.com/marcell93/VoxBridge/pull/5#issuecomment-8094798484).
All timings below are within matched 2-thread CPU runs. Seven unit tests
passed. Scratch real-audio memorization used 16 clips (90.98 s); all
three recipes failed at epoch 180:

| Probe | Train WER | Train CER |
|---|---:|---:|
| Alignment-v3 | 98.22% | 88.82% |
| Normalized CTC | 99.41% | 94.71% |
| Normalized warm-up | 99.41% | 94.71% |

Scratch probe elapsed 355.61 seconds; no larger pilot unlocked. More
epochs alone are not justified. Tiny and Small each completed 82/82
optimizer steps, representing one nominal epoch.

| Model | Matched WER base → candidate | First-final p95 ms | Final ≤700 ms | Critical mismatches | RTF p95 | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| Tiny 1h | 8.07 → 8.30% | 253.98 → 262.64 | 266 → 266 | 1 → 1 | .099 → .101 | 190.04 |
| Small 1h | 7.16 → 6.83% | 532.544 → 620.50 | 260 → 257 | 1 → 0 | .496 → .511 | 1299.791 |

Both reported 266/266 nonempty. Small compute p95 was 3623.90 →
3594.33 ms (total per clip, not first-final latency). Total Small wall
time was 3373.754 s including input, training, export and evaluation.
Small passed the previous research gate, Tiny did not. Small's initial
unmatched baseline WER was 7.35%, versus 7.16% in the matched replay,
so repeated same-run comparisons are necessary. No model is promoted.
Small 1h is the private research incumbent, not the default release.

Reference-filtered distillation changed 130/651 train targets (teacher
train WER 5.85%); Tiny-distill completed 82/82 steps in 250.08 s,
but best step was zero and reported dev loss remained 0.2546.
A BrokenPipeError occurred during private checkpoint persistence; no
verified readback or candidate WER was obtained. Do not claim a
distillation gain. Storage now retries bounded resumable chunks and
checks for an exact private bundle after an ambiguous final response,
never creating a duplicate. A failed checkpoint transfer no longer
prevents local native replay; it blocks eligibility and fails the job.

## Small scale-up, 4h and 8h

The owner-only `small-scale-run-v1` label on this same PR launches two
independent standard GitHub Actions CPU jobs in parallel after unit
tests. No Colab/Kaggle runtime or paid inference call is initiated.
The existing 4h input is reused. If absent, 8h input is prepared from
the original checksum-verified Common Voice source and reserved
benchmark archive while that artifact remains available; only
train/dev is persisted in owner-private Drive. No held-out benchmark
or test audio participates in tuning. A bootstrap failure is explicit,
not silently replaced by a different dataset.

Both arms start from exactly the original public Small ES revision
`8cb0974f29ca24d6b645518c430efc8c57cd0073`, encoder-only LoRA rank
4, batch 8, two CPU threads, one full epoch, evaluations every 100
steps (changed from 25 for the larger arms). Independent starts isolate
the effect of the training-data budget more cleanly than chaining
adapters; the cadence change is a potential confound. Do not compare
wall-clock time as if it were solely training time. The previous
1h checkpoint is verified against the same development identity and
used as a second comparator. Each job exports base, 1h incumbent and
new candidate to native INT8; repeats the same dev replay in forward
and reverse model order; and reports the original research gate and
a stricter exploratory gate against **both** comparators, both repeats:

- WER gain >= 0.2 percentage points; no loss of nonempty outputs or
  regression in critical number/negation mismatches.
- No regression in number of finals within 700 ms; p95 first-final
  <= 700 ms and within the existing relative research bound.
- Compute p95 within 110% of comparator, RTF p95 <= 1 and <= 110%
  of comparator.
- Paired clip bootstrap (2,000 draws, fixed seed) 95% lower gain bound
  greater than zero. This is not speaker-cluster uncertainty and the
  dev set is used for checkpoint selection, so it is not a test-set CI.
- Verified private checkpoint readback; no candidate promotion otherwise.

Record audio budget, train clips, optimizer steps, best step, training
seconds, elapsed wall time, all aggregate metrics, and reasons in
numeric JSON and the automatic PR report. Caps: 225 minutes (4h),
350 minutes (8h). Rough extrapolation from the preceding 1h run is
~87 and ~173 minutes of optimizer training respectively, **not a
guarantee**; exports, downloads, repeated replay, machine contention
and the larger evaluation cadence add time. Checkpoints from
interrupted Moonshine arms cannot be resumed mid-optimizer. A lower
development WER is not evidence of end-to-end conversational speed
or a guarantee of reaching 5%.

## Scratch: owner-operated Windows CPU experiment

See [LOCAL_SCRATCH_TRAINING.md](LOCAL_SCRATCH_TRAINING.md). The
new causal conv/GRU recipe is intentionally separate from prior
failed models. Scratch's real-audio training is local only in this
round; its unit checks run in CI. The probe is a necessary
learnability check, not a release claim.
