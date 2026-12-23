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
