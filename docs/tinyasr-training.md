# TinyASR-only research campaign

Decision: TinyASR is the only model to receive new ASR training investment in
this PR. Moonshine Small/Tiny and VoxBridge Scratch remain archived comparison
results and reproducible historical experiments. No new Moonshine or Scratch
training is triggered by the TinyASR workflow. No paid STT service is needed.

## Why TinyASR

The previous matched 266-clip Rioplatense dev run (PR #6) found about **6.33% WER**
for original TinyASR INT4 beam 4 and **266–267 ms p95 first-final delay**;
Moonshine Small J measured 5.84–5.92% WER and 542–564 ms first-final delay.
TinyASR did not pass the prior strict quality gate. First-final latency is not
end-to-end translation latency. We are targeting WER below 5% while retaining
the streaming speed and small runtime, not assuming that training makes
inference faster.

## Sources and reproducibility

- Official [Apache-2.0 TinyASR release](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239)
  and its [training guide](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/README.md).
- Multilingual en-es-it-pt pack; original FP32 Zipformer, not Zapformer or
  dequantized runtime weights. Exact checkpoint SHA-256 and tokenizer sizes are
  checked; official training config is reconciled with the pack config. No
  partial-weight fallback; strict initialization is required.
- Official Zipformer launcher, trainer, and native mixed INT4/INT8 exporter.
  PyTorch/torchaudio 2.6.0 CUDA 12.4, matching k2 wheel, pinned Icefall source.
  GPU availability is mandatory; no CPU fallback or synthetic training claim.
- Train/dev-only private, byte-verified portable Common Voice Rioplatense 8h
  corpus, 266 held-out-from-training development examples. No sealed test,
  no YouTube scraping, no paid API, no audio/transcripts exported.
- Pilot: 100 requested update steps, low learning-rate scale 0.05, duration
  batch 60 seconds, fresh optimizer. The 8 hours are **available audio**,
  not actual GPU duration or number of epochs; the pilot does not claim to
  have seen every clip. Later 500 and 1500 update campaigns are separately
  gated warm-starts from a verified parent, not optimizer-state resume.
- CUDA setup, training/export, transfer and private checkpoint readback
  are separately bounded. No keepalive or free quota circumvention. Native
  CPU evaluation replays the same dev data in reversed order twice using
  beam 4, 2 threads, original VAD and identical engine commit.
- Gate: paired gain, clip-cluster bootstrap, coverage, critical-word errors,
  p95 first-final/compute/all-text latency, RTF, runtime size. The parent
  must pass strict dev evaluation before a larger warm-start is accepted.
  English silence smoke checks loadability only. Independent English speech
  evaluation and licensed English replay, paced conversational evaluation,
  sealed test and target-device full STT→MT→TTS measurement are mandatory
  before any promotion. English accuracy could regress from Spanish-only
  adaptation. No automatic release or version bump.

## Running the experiment

GitHub PR #6: add the owner-only label `tinyasr-train-100` (remove/re-add only
after reviewing any failure). Unit tests and a public official dry-run execute
first. The train job requires the existing free-plan and real-training
confirmations, plus dedicated Colab execution/storage credentials. The
controller checks the actual FREE subscription, T4 eligibility and absence
of active runtimes before requesting exactly one T4. It deletes only the
runtime it created; no retry on errors or unavailable capacity. The previous
`input-8h.zip` in the private Drive store must exist and validate. No secrets
are passed to the training VM. Only aggregate JSON reaches GitHub Actions.
Weights are sharded, checksum-validated and read back privately.

If the completed 100-step run passes dev gates, store its `runID-attempt`
in repository variable `TINYASR_PARENT_RUN` and add `tinyasr-train-500`;
then `tinyasr-train-1500` with the accepted 500-step ID. Longer runs never
blindly overwrite earlier checkpoints. Stop when WER goals are met or
quality stalls; if a pilot worsens, change one experimental factor from the
original checkpoint before spending additional GPU quota.

If Colab API access or T4 eligibility is unavailable, use
[manual Colab notebook](../notebooks/voxbridge_tinyasr_training.ipynb)
with an owner-controlled T4 or another Linux NVIDIA CUDA machine. The
notebook needs the verified portable `input-8h.zip` (the dedicated private
VoxBridge remote lab folder), not the original Common Voice archive alone.
It never mounts or searches other Drive directories beyond the explicit path.
A manually produced checkpoint requires independent native scoring before
any promotion. Kaggle GPU execution is not asserted until its actual
permissions and quota are validated.

## Evidence

Local synthetic unit tests and public dry-run are implementation checks only.
A run is real training evidence only when the upstream trainer completes
the requested checkpoint, parameters demonstrably change, INT4 export
succeeds, and private byte-identical readback is confirmed. Failed or
skipped jobs are recorded as such. The PR receives the measured aggregate
table automatically; no fabricated WER or GPU-time estimate.
