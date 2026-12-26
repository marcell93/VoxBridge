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
