# VoxBridge Scratch v4 — local CPU research

This is an experimental **randomly initialized** Spanish character
CTC acoustic model, not Moonshine adaptation and not a complete
translator. Current prior scratch recipes failed their learnability
gate. The intention is to diagnose learning before spending hours
locally. No API key, pretrained checkpoint, paid service, automatic
push or test data is needed.

## 1. Prepare Windows

Recommended for the previously reported i7-6820HQ, 32 GB RAM and
Quadro M1000M 2 GB: CPU PyTorch, four threads to start (two to keep
the PC responsive). Python 3.12 64-bit. From PowerShell in the
VoxBridge repository:

```powershell
git fetch origin
git switch research/asr-learnability-v2
git pull --ff-only
py -3.12 -m venv .venv-scratch
.\.venv-scratch\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv-scratch\Scripts\python.exe -m pip install numpy httpx
New-Item -ItemType Directory -Force C:\VoxBridgeLab
```

If the branch is not already local, replace the switch command with
`git switch --track origin/research/asr-learnability-v2`.
Do not commit .venv, data or checkpoints. Pull only with a clean worktree.

## 2. Private training data

In your Google Drive, open the dedicated owner-only **VoxBridge remote lab**
folder and download `input-1h.zip` to
`C:\VoxBridgeLab\input-1h.zip`. This is the existing portable private
train/dev-only archive (not the raw Common Voice tar or the benchmark ZIP).
Leave it zipped. The script checks the archive inventory, SHA-256 and
manifest split; original waveforms are verified by content address.
Use the 1h budget first. Keep downloaded data and outputs outside the
repository. If the bundle is not visible, locate it by exact filename
in your own Drive, not by sharing a public link.

## 3. Learnability and eventual 48-epoch pilot

Run in PowerShell from the repo:

```powershell
.\.venv-scratch\Scripts\python.exe scripts\local_scratch_train.py --input C:\VoxBridgeLab\input-1h.zip --output C:\VoxBridgeLab\scratch-v4 --threads 4 --probe-epochs 200 --train-epochs 48 --budget-minutes 180 --train-after-probe
```

The trainer keeps a verified data tree under `<output>/verified-data` so
resumes do not re-unzip the input archive. Mel features for each probe
phase are cached beside the checkpoints. Optional tuning: `--probe-eval-every`
(default 5), `--pilot-eval-every` (4), `--checkpoint-every` (1). Trainer
code may change between resumes; recipe/data identity must not.

The local trainer attempts nested 1, 4 and 16 real training clips,
without consulting dev. Each stage must reach 100% nonempty streaming
outputs, CER <=10% and WER <=30%. Otherwise it stops at the configured
epoch cap; it does not waste hours on the full stage. Increase
`--probe-epochs` (e.g. 400) only if the metrics show meaningful progress.
Omit `--train-after-probe` to stop after the diagnostic stages.
When all pass, the explicit flag unlocks the full 1h training pilot
for up to 48 epochs from the probe weights; dev is scored at epoch 1
and every four epochs and at the target. This is a warm start (not a
fresh random pilot). No test set is evaluated or model deployed.
For a future verified 4h run use the matching private ZIP, `--stage 4h`
and a **new** output folder. Do not launch two processes writing the
same output directory.

- Architecture: causal 5-frame convolution, train-only per-mel-band
  fixed normalization (fit on the 16 probe clips), layer normalization,
  two GRU layers, character CTC. Recurrent state and 4-frame conv
  history persist across incoming audio chunks. 10 ms frame hop.
- Fixed monotonic training scaffold, with explicit blanks for repeated
  characters and 600 ms trailing silence: epochs 1–40 class-balanced
  frame CE; 41–80 blend to CTC; then CTC plus 0.1 auxiliary CE. Pilot
  uses CTC plus 0.1 auxiliary CE from the start. Approximate timings
  are not ground truth, and target text is never passed to inference.
- Scores greedy streaming recognition, with the real replay tail.
  Reports CER, WER, blank fraction, output coverage, compute and
  first-final p95, RTF. This is ASR, not actual translation latency.
- Saves `training.pt` (model, optimizer, recipe/data identity,
  completed phase/epoch, history) atomically every completed epoch;
  `metrics.json` contains aggregate diagnostics. `best-dev.pt` retains
  the best observed pilot dev WER. On **Windows**, a completion toast
  and `training-finished.txt` are written when the run exits normally
  or after Ctrl+C; pass `--no-notify` to disable. Restart the same command to resume.
  Ctrl+C or time expiry during an epoch retains the last completed
  epoch; an interrupted epoch is repeated. Budget is checked at
  batch boundaries, so data preparation/evaluation can finish past
  the nominal budget. Allow sufficient disk space for private extraction.
- Change time budget/epoch caps freely; changing hidden width, batch,
  source identity or trainer code requires a new run directory. No
  automatic publishing of weights or audio.

## 4. Report back

Send only the numeric `metrics.json` (or its WER/CER, phase and epoch
values), not audio, transcripts or private weights. Record total
training hours and local CPU latency separately from the corpus
hours. If 16-clip memorization still fails, diagnose collapsed
outputs/alignments or change architecture before increasing data.
There is no established evidence yet that Scratch can beat 5% WER
or a pretrained model. Only a successful, independent matched
dev and later sealed-test / real conversation evaluation could
justify a version change.
