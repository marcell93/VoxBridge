# Official TinyASR matched streaming research

## Why this is a serious candidate

The official [TinyASR model card](https://huggingface.co/TelegramMessenger/TinyASR)
and [Rust library](https://github.com/dkaraush/tinyasr) describe quantized
INT4 recognition with streaming partials, final commits, VAD and a
full-context re-decode. The Spanish/English/Italian/Portuguese pack is
approximately 30.7 MiB compressed (plus the VAD). The published Spanish
benchmark reports 5.7% WER on FLEURS and 8.9% on Common Voice 17; these are
**not** our Rioplatense scores, CPU timing or proof of real conversation
accuracy. The current upstream model card and native library are Apache-2.0
(at the pinned Rust commit, the LICENSE has been verified). No weight or
upstream binary is committed to VoxBridge.

The existing VoxBridge local lab has an optional earlier TinyASR Python
wrapper. This comparison specifically uses the official TelegramMessenger
pack, checks both compressed file SHA-256 values, and calls the pinned
official native C API v10 directly instead of depending on that wrapper.
The exact Rust revision is c2e03f26442ab2e4b9e14c3919a85eede2f86d84.

## What will be measured

Round 4 [results](https://github.com/marcell93/VoxBridge/pull/6#issuecomment-8199339839)
completed every training and replay. F (augmented, four epochs) obtained
5.92% / 5.69% in the recovered group and 5.77% / 5.92% in the continuation
group; G's recovered group was 6.07% / 6.00%, J's continuation group 5.81% /
6.00%. No candidate passed the strict gate across both replays. We do not
assume that more training is better or compare latency across hosts.

Compare six engines in one matched Linux CPU job:

| Engine | Identity |
|---|---|
| Moonshine Small base | Original pinned ES revision, exported native INT8 |
| Small F | Verified round-3 8h augmented checkpoint |
| Small G | Verified round-3 8h half-LR checkpoint |
| Small J | Verified round-4 continuation of F |
| TinyASR beam 4 | Official INT4 pack, default full-context beam |
| TinyASR beam 1 | Same pack, greedy full-context re-decode |

All process the same 266 verified private Rioplatense validation clips
twice, forward/reverse **model order**, 100 ms PCM frames, 600 ms trailing
silence, two logical CPUs, warmed-up sessions, no future audio or reference
hints. Then repeat a predetermined 20-clip subset twice with actual
capture-clock pacing. Streaming partials and native final commits are
measured, not offline full-file transcription; TinyASR's live full-context
beam operates only during its streaming session and finish. End-of-turn is
the native recognizer's behavior; forced finish is not proof of natural
endpoint detection. Report WER, critical words, coverage, partial changes,
first-partial/first-final/all-text p95 after speech, RTF, compute, model
size, process-local load time and RSS. Each replay runs in a new process
with the same CPU budget; RSS includes shared Python overhead and clip
buffers and load includes identity hashing (not a controlled cold disk cache).

The existing strict gate is reported against each Moonshine reference
per repeat. Report paired, repeated, clip-clustered confidence intervals;
a separate exploratory speed/non-inferiority gate requires the lower WER
gain confidence bound ≥ −0.25 pp, ≥15% first-final p95 speed improvement
and no losses in nonempty clips, critical mismatches, 700 ms coverage, RTF
or all-text p95. Both repeats must pass. Paced results are small-subset
diagnostics, not a statistically powerful release gate. No threshold
silently changes from prior experiments.

## Isolation and trigger

Owner-only label `tinyasr-matched-run-v1` on PR #6 triggers the bounded
standard public-repository CPU job. First, unit tests, then a real official
native ES/EN silence smoke before private input access. Private data and
verified checkpoints are restored using the existing dedicated credential;
only dev clips are copied for evaluation, training data discarded from
ephemeral disk. The subsequent inference step has no credential and uses
an unprivileged process in a fresh network namespace. Reports and Actions
artifacts contain only aggregate metrics; raw transcripts, corpus IDs,
private paths and weights are not uploaded. GitHub free-only vars must
still be true; no paid inference or new remote GPU work.

The Spanish dev experiment does not establish English WER. The pack
supports English; smoke checks initialization and streaming in both
languages, not English accuracy. A separate non-sealed English development
corpus, spontaneous speech, noisy overlapping conversation and target
Windows/i7 hardware validation are required before considering a default
change. No production engine is replaced, no sealed test accessed, and
no model promotion or fine-tuning is performed.

## Testing

Run `python -m unittest discover -s tests -p 'test_tinyasr_research.py' -v`.
The synthetic compiled C ABI test checks streaming binding lifecycle,
native event conversion, PCM handling and final text, not recognition
quality. Real native smoke and the matched benchmark execute in CI.
