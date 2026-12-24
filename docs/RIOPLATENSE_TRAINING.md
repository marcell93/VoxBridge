# VoxBridge: Spanish Rioplatense GPU fine-tuning notebook

[Open notebook in Google Colab](https://colab.research.google.com/github/marcell93/VoxBridge/blob/research/local-translation-models/notebooks/voxbridge_rioplatense_training.ipynb) · [Source notebook](../notebooks/voxbridge_rioplatense_training.ipynb)

**Goal:** improve streaming Spanish word error rate (WER), initially target
below 8% on the same held-out Spanish benchmark, with no runtime API calls.
16 hours of read speech is a starting hypothesis, not proof of achieving
8%; natural conversations, diverse accents and noisy calls may require more
licensed audio. This phase improves only Spanish ASR; English ASR, translation,
TTS and two-way end-to-end audio remain separate gates.

## Run in Colab

1. From the notebook link choose GPU in Runtime → Change runtime type.
2. In Google Drive create `MyDrive/VoxBridge/datasets/`.
   - Download the [CC0 Rioplatense Common Voice v26 archive](https://mozilladatacollective.com/datasets/cmr468dhn00lvmm07a22jwgh5)
     after reviewing its conditions (9,903 train, 266 dev, 224 test before
     filtering; ~16 h overall). Save as `rioplatense.tar.gz`.
   - If Drive already contains `streaming-1000-corpus.zip.part01`, `.part02` and
     `.parts.json`, Colab reconstructs the exact original ZIP in temporary storage
     and checks each part and the full archive SHA-256. No GitHub token needed.
     Otherwise download the original **streaming-1000-corpus** ZIP from
     [Actions run 50930235003](https://github.com/marcell93/VoxBridge/actions/runs/50930235003)
     signed into GitHub and save as `streaming-1000-corpus.zip`. If expired,
     stop and recover the original verified corpus; don't silently regenerate it.
   - Alternatively grant the notebook access to Colab Secrets `MDC_API_KEY`
     (after agreeing to dataset conditions) and `GH_TOKEN` (only Actions read
     for this repo); it downloads both files automatically. No key needed
     if the original archives (or verified benchmark parts) are present. No keys in code, output or GitHub.
3. Run in order. Default `STAGES="1h"`, Small ES, rank 8 LoRA both
   encoder and decoder, batch 4. If CUDA OOM, reduce batch to 2 and choose a
   **new** experiment name if settings differ. The 5,000-step default is a safety cap;
   increase if the selected batch size requires more steps per epoch. When satisfied, set
   `STAGES="all"` to run remaining 4 h, 8 h, full budgets that actually fit
   the filtered corpus. Completed arms are skipped on reconnect.
4. Review dev WER; only after all arms are finished set `FINALIZE=True`.
   This freezes dev selection and compares the winner and exported baseline
   on untouched test and the **same** 100 Spanish recordings used in the
   previous Soniox A/B, plus ten paced replays. Explicitly sealing a subset
   is CLI-only (`--finalize --finalize-partial`); once sealed, new arms need
   a new experiment, not repeated test-driven tuning.

## Why these particular controls

- Preserve official speaker-disjoint splits, prioritizing test then dev.
  Filter vote failures, overlaps with reserved Spanish normalized text, exact
  PCM duplicates across all splits and the full benchmark (including differing
  WAV headers), and speaker overlaps. Decode to 16 kHz mono PCM16. Audit
  discarded counts; this cannot detect every near-duplicate or mislabel.
- Deterministic speaker-round-robin nested training subsets; report exact
  hours, not the nominal archive duration. Independent 1/4/8/full arms start
  from the same pinned Spanish-specific HF revision; no sequential carryover.
- Upstream `moonshine_voice.lora.fit_adapter` authentic training, real
  gradients, explicit dev tail built exclusively from the published dev split,
  best-loss checkpoint including step zero. Reject a step cap below one
  full epoch and allow at least one pass before early stopping; the recorded
  hours are the selected training pool, while steps and best-step report actual optimization. Never invoke the upstream default
  English Medium model, its English WER normalizer or English replay corpus.
  This **first experiment has no general-domain replay**. Later consider
  a separate rights-cleared Spanish replay ablation and keep the canary untouched.
- Upstream export tooling pinned to Moonshine commit
  `d8d8fa29d05ca67441a7719e70099f9f48917a93`. Convert five streaming graphs
  to native ORT using official per-channel INT8 recipe, paired with tokenizer
  from the matching published Spanish model size. Export the exact pretrained
  HF baseline by the same path; compare quantized baseline and adapted models,
  not float generation vs native streaming. Record model and tokenizer hashes.
- Dev uses real native streaming with the existing Spanish WER normalizer,
  incomplete hypotheses counted. A candidate cannot win if it drops more
  utterances than the baseline. Ties keep the baseline. Test is accessed by
  the evaluator only after selection has been frozen, not used in training.
  WER, lexical checks, p50/p95 first final, RTF, coverage and errors remain
  separate; no automatic promotion on WER alone.

## Results and persistence

Only archives, logs/reports, checkpoints and runtime exports remain in
the user's Drive. Temporary decoded files/cache are recreated on reconnect.
An interrupted arm is preserved and restarted (not resumed from the middle
of an optimizer step). Drive needs several GB free for multiple merged
checkpoints and native INT8 exports; Colab free GPU availability is not
guaranteed. All inference benchmark timings are CPU, not GPU. They are
Colab machine measurements, not estimates for the i7-6820HQ. Results from
different Colab sessions may run on different CPUs; remeasure baseline and
candidate locally for latency comparisons. Neither API tokens nor training
audio/identifying metadata are committed. Share aggregate `final-report.json`
with the PR instead of uploaded raw data or model weights.

After downloading original benchmark archive and the winning `exports/<arm>/ort`
folder, use the existing Windows-side harness (isolated Python venv):

```powershell
python -m pip install moonshine-voice==0.1.6 httpx numpy
python scripts/local_streaming_asr.py --model moonshine-small --language es --corpus bench-local/corpus --output bench-local/rioplatense-adapted.json --model-dir path/to/ort
python scripts/local_streaming_asr.py --model moonshine-small --language es --corpus bench-local/corpus --output bench-local/moonshine-baseline.json
```

Use `moonshine-tiny` if Tiny was used. Repeat with `--paced`, measure audio
output via Piper/translation, and test real microphone/virtual cable under
Windows. Prior Soniox 8.04% is an aggregate ES/EN WER, not the identical
Spanish-only target; ASR timing is not first synthesized WAV.

## Validation

`tests/test_rioplatense_lab.py` checks speaker/text/PCM overlap, exact dev
partition, deterministic nested budgets, baseline retention, split archive
reconstruction and corruption rejection, and notebook syntax.
`rioplatense-training-smoke.yml` is a separate CPU Actions run with four
original synthetic TTS sentences and a real Tiny ES base: two training steps,
full native INT8 export and a real replay. It is a wiring check, not a model
quality test. The real Common Voice GPU run requires the user's accepted
dataset download and GPU session; until run, no new ASR WER is claimed.
Production profiles and dependencies unchanged.

Upstream references: [training](https://moonshine-voice.readthedocs.io/en/stable/models/domain-customization/),
[Spanish Tiny](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny-es),
[Spanish Small](https://huggingface.co/moonshine-ai/moonshine-streaming-small-es),
[MDC SDK](https://mozilla-data-collective.github.io/datacollective-python/).


### Initial integration evidence (23 Dec 2026)

[Hosted CPU smoke 51343473123](https://github.com/marcell93/VoxBridge/actions/runs/51343473123)
passed all steps on commit `e48239a315eadcedf67988109bfefec89b8d66f9`.
Actual Tiny Spanish optimization trained 122,880 of 27,138,241 parameters,
ran two optimizer steps, selected step 2 (dev loss 1.8392 → 1.8329),
saved a ~484 KB adapter and successfully exported/quantized/loaded the
native streaming model and replayed a held-out invented TTS sentence.
This is solely an implementation smoke, NOT evidence of lowering WER
on the real Rioplatense corpus. GPU and large-corpus training remain pending.

### Reserved benchmark integrity

The original 1,000-clip ZIP from artifact 17492364385 is 182,092,582 bytes;
SHA-256: `2892425859b029ad76ff66be401b95f838692a124c8f2a233ecc7e9b8783b36d`.
The notebook verifies that exact archive whether supplied intact or reconstructed
from parts. Do not replace it with a newly generated corpus.

## Free Colab companion (GPU training, CPU evaluation)

[Open free-plan notebook](https://colab.research.google.com/github/marcell93/VoxBridge/blob/research/local-translation-models/notebooks/voxbridge_rioplatense_free.ipynb).

Do not run two notebooks on the same experiment simultaneously. The companion
is separate from the original notebook and preserves its completed arms. It
does not install a keep-alive, create accounts, bypass Colab quotas, or assume
a guaranteed GPU lifetime.

- `MODE=plan` on CPU: estimate the next missing arms using measured training
  time and a conservative 2x multiplier. The first run without measurements
  schedules only the smallest missing arm. Five minutes of overhead is reserved.
- `MODE=train` with GPU: run the budget-fitting missing arms in one call, reuse
  the pinned base and write verified completed checkpoints. No CPU export or
  replay in this phase. A hard disconnect inside an arm still loses its
  optimizer progress: the upstream implementation does not expose exact
  mid-arm resume. Completed arms remain immutable.
- `MODE=evaluate` with CPU: compare the same dev recordings, same thread count,
  baseline and candidates **in the same process/runtime**. Copy the verified
  runtime exports to temporary local disk. Preserve each completed pair in a
  unique session; a later session remeasures its own baseline before scoring
  any new candidate. `REMEASURE=True` explicitly requests fresh measurements.
  A user-selected duration governs whether additional work is started, not
  killing a running training/export/score operation. Actual durations vary.
- The accuracy-only original notebook remains available. The new experimental
  screen requires at least 0.2 percentage-point WER gain, no new critical
  lexical mismatches, no lost transcriptions or errors, no more than 10%
  relative p95 RTF regression (also RTF <= 1), and p95 final latency within
  10% plus 50 ms of the paired baseline. The thresholds are tunable research
  policy, not deployment certification. Separate native paced tests and the
  user's Windows CPU remain necessary.
- Compare dev only. Do not repeatedly select against the sealed test set.
  `free-eval/session-*/summary.json` contains aggregate metrics and
  `pair-*.json` contains model identities; the full score files may contain
  utterance/transcript details and must remain private.
- For future continuous data ingestion, use rights-cleared audio with consent
  and independently validated labels. Keep source and speaker-disjoint
  validation/test sets, deduplicate PCM/text, maintain an approved replay pool,
  and version each dataset. Do not automatically train on repeated video
  subtitles as if they were verified ground truth. The companion does not
  implement or overwrite external notebook edits or YouTube ingestion.

### First real Colab pilot (23 Dec 2026, read from private experiment receipts)

The Common Voice archive was downloaded successfully. The prepared corpus
contains 9,903 train clips / 15.3168 h, 266 dev clips, and 224 held-out test
clips. Original reserved benchmark ZIP SHA-256 matches the pinned artifact.
The Small ES `1h` arm trained 651 clips (1.001 h), rank 8 LoRA encoder+decoder,
326 steps; dev loss fell from 0.20783 to 0.18540. Exact same 266 dev recordings
(2,652 reference words) scored:

| Metric | Baseline | 1h adapted |
|---|---:|---:|
| WER | 7.09% | 6.86% |
| Word edits | 188 | 182 |
| Nonempty | 266/266 | 266/266 |
| First-final p95, unpaced replay | 683.419 ms | 1180.782 ms |
| RTF p95 | 0.696 | 0.859 |
| Critical number/negation mismatches | 0 | 1 |

Relative latency/RTF increased in this initial run. It is not enough evidence
to promote the adapted model, and even the small WER reduction needs
confirmation on independent held-out conversations. These are two original
Colab dev reports; their machine metadata is not proof of a truly paired
latency session. The new free-plan companion will run paired comparisons
before any candidate recommendation. No held-out test or Windows end-to-end
metrics are claimed.

### Shipping a tested model

There is **no automatic model push** from Colab. Retain trainer checkpoints and
complete native `ort/` exports in Drive, with hash receipts. After validation,
publish only the approved aggregate report and a model manifest in a PR; after
manual approval, deliver a versioned full native export through a suitable
model release/artifact store (respecting the base model and training-data
license). Pin the exact version and checksum in VoxBridge and keep the
previous validated model as a rollback. Never commit API keys, private
transcripts, dataset clips, partial adapters or every checkpoint. No runtime
default or weights were changed by this companion.

## Continuous-learning integration: review of modified Colab (23 Dec 2026)

The supplied notebook was reviewed as source only (18 cells). It had a
useful Drive mounting fix: the active shortcut was named `VoxBridge (1)`,
and copying archives locally avoided repeated Drive I/O. The YouTube cell
only downloaded the latest video, cut ten arbitrary 10-second clips, and
stored them temporarily. It **did not generate labels, build a usable
training manifest, train from any video, detect saturation, or persist the
new corpus**. Diagnostics also recursively moved files in Drive, remounted
Drive and rewrote the input receipt without comparing its identity. Those
diagnostics, account identity outputs and unrestricted downloading are not
copied to this repository.

The free-plan notebook now resolves the top-level Drive folder by the existing
experiment or complete dataset; when ambiguous, set `DRIVE_FOLDER` to the
exact path component (e.g. `VoxBridge (1)`). The Common Voice and reserved
benchmark archives are copied atomically to VM disk with pinned SHA-256,
reused when valid, and never moved recursively or overwritten in Drive.
All original experiment receipts and checkpoints remain unchanged.
The original Common Voice dataset snapshot SHA-256 is
`0c69b1e1f49b02afbe2f99af90651b8867cf5c7e9ea02137c995518e575546ec`.

### Authorized conversation corpus (optional)

The channel [El Espectador 810](https://www.youtube.com/@elespectador810) is
a candidate *source* for natural Uruguayan conversational speech, not an
authorized dataset by default. Obtain permission for the recording and training
use and obtain files through a permitted method. YouTube availability or
automatic captions alone do not confer training rights. Do not include private
calls without appropriate consent. Diversify across domains and speakers.

Store the private manifest and authorized media in
`MyDrive/<VoxBridge folder>/datasets/continual/`. Each line of
`sources.jsonl` is a JSON object for one aligned, verified 0.5–25 second
clip; use stable pseudonymous speaker IDs and session/recording IDs. Use a
single source ID per original media file. Assign entire recordings and
speakers to one split. Example schema (illustrative placeholders, not data or
permission granted by this project):

```json
{"audio":"media/authorized-interview.wav","audio_sha256":"<sha256 of the full file>","source_id":"recording-001","speaker":"speaker-012","session":"session-001","split":"train","start_ms":10400,"end_ms":16800,"text":"<independently verified aligned transcript>","license":"<actual license>","permission_reference":"<private permission record>","rights_confirmed":true,"transcript_verified":true}
```

If you have authorized recordings but no labels, install the optional
`faster-whisper` package in a CPU environment and generate *draft* labels:

```bash
python -m pip install faster-whisper
python scripts/draft_rioplatense_segments.py --media /path/to/continual/media/interview.wav \
  --out /path/to/continual/draft-recording-001.jsonl --source-id recording-001 \
  --permission-reference 'private permission record' --license 'actual license' \
  --split train --authorized-source
```

The draft teacher detects speech and supplies segment times; low-confidence or
out-of-range segments are discarded. It does NOT mark labels verified. Review
the transcript against the audio, fill stable speaker IDs, correct segment
boundaries when needed and set `transcript_verified: true` only after checking.
Merge approved entries into the private manifest. The program refuses
unverified labels, unauthorized entries and unsafe file paths; it checks
source media SHA-256, exact PCM/text overlap, overlapping time ranges, and
speaker/session/source/file splits against the preserved Common Voice and
reserved evaluation corpus. It cannot detect every near-duplicate, speaker
identity collision across data providers or wrong human annotation.

For a first meaningful continual snapshot, require at least 30 minutes of
new approved train segments, 30 separate conversation dev clips and 30
separate conversation test clips. Current policy selects at most four hours
of new train audio and 12,000 total train clips, preserving the original
Common Voice training data as replay. The nested arms favor up to 60% new
duration while new clips remain available; the actual ratio depends on the
available material and duration/clip cap. This is independent training from
the pinned base with old+new data, **not** exact optimizer resume nor
incremental distillation from previous candidate weights. Include prior
approved conversations in subsequent manifests; a fresh manifest hash
creates a separate experiment. The original Common Voice dev/test remains
unchanged; conversation dev/test never enters training.

Set `DATA_MODE=continual` in the free notebook after preparing the manifest.
Use `MODE=plan` in CPU, then `MODE=train` in GPU and `MODE=evaluate` in CPU.
The current authorized-data integration doesn't run a background crawler:
when the GPU quota runs out or there is no new approved material, stop
without burning resources and resume on the next permitted session.
External conversation dev is additionally scored against the incumbent, and
both dev screens must pass before finalization.

### Versioned model proposals, not automated deployment

The first incumbent is v0 (the pinned pretrained baseline; no release has
yet been approved). Future incumbents are loaded only from
`models/vNNNN/manifest.json` and `ort/` in Drive, where the manifest
declares `status: "approved"`, `windows_end_to_end_validated: true` and
records the exact runtime hashes. Set `INCUMBENT_VERSION` in the notebook.
Compare each candidate to the **current approved incumbent**, not just the
original baseline.

Once a matched same-runtime dev pair passes the research gates, explicitly
select a pair file and run `MODE=finalize` with `CONFIRM_FINALIZE` enabled
on CPU. The exact candidate/previous version and runtime hashes are frozen
before test access. The release evaluator measures the untouched Common Voice
test, the same 100 reserved Spanish clips, 30 paced replays, and independent
conversation test when present. If every required gate passes, it saves
`release-evaluation/candidate-proposal.json` with version = incumbent + 1.
If any gate fails, retain the incumbent and do not generate a version
proposal. The gates are intentionally conservative; recurring experiments
must use fresh independent conversation holdouts and must not tune against
previously observed test results.

A proposal **is not a production release or automatic GitHub push**.
Require Windows target-device and end-to-end bidirectional conversation
validation first. After manual approval, publish only the approved runtime
as a versioned artifact/release with checksums, update the repository's
version pointer through a reviewed PR, and retain the previous approved
version for rollback. No raw transcripts, private permission references,
credentials, checkpoints or unapproved model weights are sent to GitHub.
No video-derived model or new full GPU quality result has been measured.

The prior free-plan commit's three GitHub workflows, including real Tiny
training/export/replay smoke, completed successfully:
[Rioplatense smoke](https://github.com/marcell93/VoxBridge/actions/runs/51370268483),
[audio tests](https://github.com/marcell93/VoxBridge/actions/runs/51370268554),
and [local translation lab](https://github.com/marcell93/VoxBridge/actions/runs/51370268521).

### Reproducible free-plan session (23 Dec 2026)

Both Colab notebooks are maintained in English in the repository, including
instructions, code comments, progress messages and errors. Spanish source
transcripts and evaluation labels remain in their original language. Use the
versioned [free-plan notebook](../notebooks/voxbridge_rioplatense_free.ipynb)
for the staged workflow; the original
[training notebook](../notebooks/voxbridge_rioplatense_training.ipynb) remains
available for the original experiment.

The recommended first GPU session continues the existing Small ES experiment
with these Colab form values:

| Parameter | Value |
|---|---|
| MODE | train |
| INCUMBENT_VERSION | 0 (pretrained baseline) |
| FINALIZE_PAIR | empty |
| CONFIRM_FINALIZE | false |
| BUDGET_MINUTES | 180 |
| REMEASURE | false |
| MODEL_SIZE | small |
| SITES | both |
| BATCH | 4 |
| MAX_STEPS | 5000 |
| EXPERIMENT | rioplatense-v1 |
| DRIVE_FOLDER | auto |
| DATA_MODE | common-voice |

Use a GPU runtime and run the notebook in order. Auto folder detection is
restricted to known VoxBridge directories; if it reports ambiguity, set
`DRIVE_FOLDER` to the exact existing folder name (for example
`VoxBridge (1)`). Do not create a second experiment or move its receipts merely
to change the interface language. The time budget is a scheduling estimate,
not a guarantee of free GPU availability. After a completed training arm,
switch to a CPU runtime with `MODE=evaluate` and leave the other experiment
settings unchanged. Keep finalization disabled until reviewing the paired
dev evidence. Use `DATA_MODE=continual` only with a prepared, authorized,
verified conversation manifest.

The GitHub notebook is the canonical reproducible source; a Drive copy and
its Colab form changes are independent and are not automatically pushed to
GitHub. Save experiment results in Drive, document aggregate evidence in the
same research PR, and propose a new model version only after the release
gates pass. Updating explanatory text does not change experiment settings or
require restarting an active training session.

The continual-integration revision
`7ad3af388f090801bdd9c15ecc67548521b13a1f` passed the
[real Tiny CPU training/export/replay smoke](https://github.com/marcell93/VoxBridge/actions/runs/51374019621)
and [local translation lab](https://github.com/marcell93/VoxBridge/actions/runs/51374019551).
These checks validate the implementation, not a new Common Voice WER or
a model release.

## Time-to-target experiment: <5% WER and real conversations (23 Dec 2026)

**Status: hypothesis and measured pilot, not a target achieved.** Distinguish
recorded audio hours, elapsed GPU training time, total Colab session time
(including data preparation and interruptions), and CPU evaluation time.
A small error rate alone does not establish conversational usability.

### First full learning curve

The existing private `input-data.json` and `1h/complete.json` receipts record
651 clips (1.001 h), Small ES, rank 8, both sites, batch 4, CUDA, 326 actual
steps, and **128.449 seconds** elapsed in the training arm (including its
validation and checkpoint saving; excluding shared preprocessing/downloads).
The separate 266-clip dev reports recorded 7.09% baseline and 6.86% adapted
WER. The remaining arms are not measured yet. The recorded time implies
0.394 seconds per step, not a hardware-independent speed rating.

| Independent arm | Selected audio hours | Train clips | Planned steps (2 epochs, 5,000 cap) | Arm time at pilot rate | Conservative scheduler estimate | Dev WER |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained v0 | 0 | 0 | 0 | 0 | — | 7.09% |
| 1h (completed) | 1.001 | 651 | 326 | 128.449 s (observed) | — | 6.86% |
| 4h | 4.001 | 2,609 | 1,306 | 8.58 min | 20.17 min | pending |
| 8h | 8.000 | 5,244 | 2,622 | 17.22 min | 37.45 min | pending |
| full | 15.317 | 9,903 | 4,952 | 32.52 min | 68.05 min | pending |

The remaining arms sum to approximately **58.3 minutes** at the pilot rate.
The existing planner uses `ceil(steps * worst_observed_seconds_per_step * 2
+ 180)` for each arm and reserves five minutes of session overhead: the
current projection is approximately **130.7 minutes**, nominally fitting
the 180-minute GPU budget. This excludes unpredictable downloads/preparation,
resource contention, Colab quota/disconnects and separate CPU evaluation.
Early stopping, GPU type, clip duration and batch padding affect actual time;
never report these estimates as completed GPU-hours. All arms start from the
same pinned base, not sequentially from one another. The full arm includes
the previous subsets; the total audio selected across experiments is not
unique corpus duration.

1. Continue the existing Small experiment with `MODE=train`,
   `BUDGET_MINUTES=180`, `MAX_STEPS=5000`, `BATCH=4`, `SITES=both`.
   Leave finalization off. Re-run if the free session ends; do not change
   experiment identity just to continue missing arms.
2. Switch to CPU, `MODE=evaluate`. Run all completed arms against v0 in the
   same runtime with matching threads, quantization and clips. Record each
   arm's actual steps, elapsed seconds from its receipt and cumulative
   experimental GPU time as well as CPU export/evaluation durations; include
   environment, seed, dataset hashes, WER, error counts and coverage, critical
   lexical errors, real-time factor and p50/p95 timing. Collect setup/restart
   time separately. Mark missing/not measured explicitly.
3. Plot dev WER and latency vs unique input hours and vs cumulative measured
   GPU hours. Choose the smallest/fastest eligible arm. Do not fit a linear
   WER extrapolation from one adapted data point or assume more audio/epochs
   must help. If 5% is not reached or improvement plateaus, study remaining
   error categories, add authorized diverse natural conversational data
   with verified labels and independent conversation dev/test, compare
   encoder/decoder sites and Tiny/Small under the same evidence policy.
   New data, seeds, batch sizes or optimization settings require distinct
   experiment identities. The amount of GPU time to reach 5% is unknown
   until a passing model is observed; report failed experiments as part of
   the total research compute, not just the winning checkpoint.
4. Select on dev only. Freeze the candidate and metric policy before
   one-time held-out evaluation; do not repeatedly tune against the test.
   Report uncertainty (speaker/session-cluster bootstrap where feasible)
   and sample counts. The 5% target requires separately measured Spanish
   WER below 5% on representative held-out spontaneous speech, not only
   read Common Voice or synthetic phrases. English WER and translation
   quality need separate evaluation; this experiment changes Spanish ASR
   only. If the target is missed, retain v0 and document the miss.

### Speed is a separate optimization track

Merged LoRA changes weights, not the dense forward-pass architecture
([LoRA paper](https://arxiv.org/abs/2106.09685);
[Moonshine customization](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/domain-customization.md)).
It may improve recognition and reduce unnecessary decoding/corrections,
but cannot guarantee a faster inference or fewer FLOPs. The pilot's
unpaired Colab p95 final latency was 683 ms baseline versus 1,181 ms adapted,
and p95 RTF 0.696 versus 0.859; these are **not** a controlled speed comparison
or end-to-end speech translation. Keep the paired regression gates.

Compare original and adapted Small INT8 on the same Windows target and
benchmark Tiny INT8 as a separate trained candidate; optimize ONNX kernels,
CPU thread allocation, streaming frame/chunk size, endpointing, stable partial
hypotheses, and concurrent incremental translation/TTS. Quantization is
already part of the current export, not an additional speedup to assume.
If needed, test a smaller student via distillation from a more accurate
teacher using licensed labels, and assess any quality regression. Training
hardware time does not imply inference time on another device.

### Proposed research acceptance for real-world use

The following are engineering targets (not measured results, universal
human-perception thresholds, or automatic release gates). They complement
the existing conservative release checks and need real hardware validation.

| Metric | Proposed target |
|---|---|
| Spanish ASR WER | <5% on representative independent conversational speech; report read speech separately |
| Streaming ASR speed | p95 real-time factor <=0.5 (compute headroom), no lost utterances, no increase in critical number/negation errors |
| Speech-to-speech latency | p50 <=0.5 s and p95 <=1.5 s from the end of a translatable source segment to first audible translated output; report onset-to-output delay separately |
| Sustained conversation | 30 minutes or more; no growing audio queue, drops or unresolved overlap; measure bidirectional load |
| Translation quality | Human bilingual assessment of meaning, polarity, numbers, terminology, omissions, naturalness; report ES→EN and EN→ES separately |
| Local resource footprint | CPU utilization, RAM, sustained thermals, and end-to-end operation with no paid API/network inference |

Run on the intended Windows CPU class (including modest hardware); record
device, OS, thread count, runtime versions, audio routing, and actual
segment boundaries. Use at least 200 held-out conversational turns across
both directions from multiple speakers/sessions, varied noise, pauses,
interruptions and spontaneous phrasing, plus a long live-call test.
Compare the same inputs/configuration and expose p50/p95/worst-case
latency for ASR, translation, TTS and end-to-end playback. Record whether
audio was intelligible and whether dialog required repeats. An ASR-only
benchmark is insufficient to declare the system ready.

For the final research report, state the first experimentally observed
candidate satisfying **both** the quality and speed targets, its unique
training audio hours, actual successful GPU-arm time, cumulative research
GPU time (include interrupted/repeated attempts if known), CPU evaluation
time and elapsed calendar/session time. If neither model meets the targets,
publish the measured frontier and gaps instead of claiming a number of
hours needed to reach the target. No model version is promoted solely for
finishing the sweep or lowering WER.

## Three-track local-only experiment

The free-plan notebook now offers these model choices:

| MODEL_SIZE | What runs |
|---|---|
| all (default) | Tiny, Small, and VoxBridge Scratch |
| both | Tiny and Small |
| tiny / small | Only that pretrained Spanish adaptation |
| scratch | Only the randomly initialized VoxBridge acoustic model |

Use `MODE=train`, `EXPERIMENT=rioplatense-v1`, `DATA_MODE=common-voice`,
`BUDGET_MINUTES=180`, `INCUMBENT_VERSION=0`, and leave finalization disabled.
Existing Small/Tiny directories and model settings are preserved. For the
original model use `SCRATCH_STAGE=1h`, `SCRATCH_EPOCHS=20`, `SCRATCH_BATCH=16`.
A single GPU/CPU session allocates the remaining time across the selected
architectures sequentially. The less-explored Moonshine architecture goes
first; scratch receives a separate turn. Unused time passes to later jobs;
an in-progress training arm/epoch can exceed its soft budget. This does not
guarantee all arms finish in one free Colab session. Reconnect and rerun
with the same settings to preserve completed work.

Next disconnect the GPU and use `MODE=evaluate` with a CPU runtime. Then use
`MODE=compare` with `MODEL_SIZE=all` or `both` to score verified exports on
the identical dev recordings, in the same CPU process and thread setting.
The report includes WER, RTF, first-final timing, coverage, model bytes or
scratch parameter bytes, training seconds and explicitly missing arms.
It is research evidence only. If some candidates don't fit the CPU budget,
run another comparison; never combine latency measurements from different
machines to claim a paired result. Only one selected Moonshine architecture
can currently enter the release workflow; cross-architecture incumbent
promotion and scratch finalization require separate validation.

### VoxBridge Scratch: original randomly initialized streaming ASR

The project's third experiment is a compact causal acoustic model built in
PyTorch, not an adapter to an existing speech model. The design uses a 64-band
log-mel frontend (25 ms window, 10 ms hop, no centered look-ahead), a projection
and two unidirectional GRU layers (128 hidden units), and character-level CTC
with a fixed Spanish alphabet. It preserves overlapping frame samples,
recurrent state and CTC collapse state across capture chunks. Its first final
is emitted on explicit finish: it has no learned endpoint detector, external
language model, pretrained weights or English training yet.

The code trains with real backpropagation from random initialization on the
same verified training prefixes, selects by separate dev CTC loss, and scores
all dev clips by the same WER normalizer and virtual capture-clock harness.
The trainer records clips excluded by infeasible CTC alignments and unknown
characters; evaluation does not omit them. A training checkpoint includes
current weights, optimizer, best weights, best epoch and actual per-epoch
duration; completed epochs resume on reconnect, an interrupted epoch restarts.
Use the same stage and settings to increase the epoch target, or a new
experiment for changed settings. Scratch data is stored under its own
`<experiment>-scratch-ctc/<stage>` directory, with no pretrained download.
The checkpoint is not a deployment artifact. It is a genuine experiment in
building our own model, not evidence that 15.3 hours is enough for a 5% WER.

The no-paid-API Actions smoke now runs Tiny, Small and scratch on invented
TTS inputs, exercising optimizer steps and real replay; it tests integration,
not quality. Report actual GPU-hours and WER from the full real corpus only
after completing the Colab experiments. The proposed 5% WER and bidirectional
conversation objectives remain unchanged. Native Moonshine exports can be
tried in the local HTTP adapter ([LOCAL_CPU.md](LOCAL_CPU.md)); the existing
Rust HTTP path still processes completed VAD utterances.

The user-supplied paid keys are exclusively for optional
[matched reference benchmarks](LOCAL_REFERENCE.md). Nothing in this notebook
sends audio to paid APIs or automatically uploads new weights to GitHub.

## Additional free GPU provider

See [Kaggle continual training](KAGGLE_TRAINING.md) for the private,
checkpointed Scratch campaign and owner-opt-in GitHub scheduler. This
complements the Colab GPU lab without remote-control workarounds.
