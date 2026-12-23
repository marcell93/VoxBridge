# Local model research (experimental)

Goal: offline Spanish ↔ English conversation translation on a modest CPU,
with no per-minute API cost. The stable Soniox/cloud path is unchanged. The
first milestone tests the ASR separately, so no unmeasured combination is
claimed to beat the production streaming pipeline.

## Matched ASR comparison

Reuse the existing [1,000 recording corpus](https://github.com/marcell93/VoxBridge/actions/runs/50930235003)
and exactly the same 200 recordings used in the paid Soniox guarded/fluid A/B
(100 per direction, 50 human + 50 synthetic per language, with quiet and noise
conditions). The pure `paired_corpus.select` was extracted without changing
its sampling or random seed. All downloaded WAV hashes and PCM formats are
verified before inference; empty/failed hypotheses count in WER.

The no-secret workflow runs these CPU-only candidates:

| Candidate | Languages | Notes |
|---|---|---|
| Moonshine Tiny Streaming | ES, EN | 34M parameters; explicit streaming architecture |
| Moonshine Small Streaming | ES, EN | 123M parameters; explicit streaming architecture |
| Vosk small | ES, EN | 39 MB Spanish / small English baseline |
| Sherpa ONNX Zipformer 20M | EN only | Quantized encoder and joiner; English checkpoint only |
| TinyASR | ES, EN | Optional isolated benchmark, not a runtime dependency; GPL-3.0 |

Nine model-language combinations × 100 matched recordings = 900 clip executions
plus ten paced replays per combination (90). **No paid provider keys are
passed to any job.** This is not training on the evaluation corpus.

The harness feeds PCM16 mono at 16 kHz in 100 ms frames. Each clip has a 600 ms
silence tail. The bulk run measures CPU wall time and a *simulated capture clock*
(max of actual frame arrival and prior completion, plus measured decode time);
the smaller run actually paces capture in wall time. First partial text,
first finalized segment, complete transcript, RTF (compute/audio length),
WER (edit distance / reference words), critical lexical tokens, number of
partial revisions, failure counts and identity hashes are retained. Negative
first-final time means a segment was finalized before the source file ended,
not a negative network delay. Full clips may contain several phrases. A fast
first segment does not establish complete translation accuracy.

CPU affinity is limited to two CPUs on Linux; library thread settings are
requested where supported. CPU families may vary across runners and the
user's i7-6820HQ may be slower. Model-loading/download/hash time is separated
from inference. No real microphone, audio mixer, TTS, or call transport is
measured here. Prior Soniox's 123/784 ms p50/p95 is first **WAV** relative
to clip end, not first ASR final; do not compare these as equivalent.

### Reproduce

Download/extract the corpus artifact to a local folder, then use an isolated
venv. For example:

```sh
python -m pip install "moonshine-voice==0.1.6" numpy httpx
python scripts/local_streaming_asr.py --model moonshine-tiny --language es --corpus bench-local/corpus --output bench-local/moonshine-es.json
python scripts/local_streaming_asr.py --model moonshine-tiny --language es --corpus bench-local/corpus --output bench-local/moonshine-es-paced.json --paced
```

Windows uses the same Python command and local model cache; the selected
checkpoint can be given with `--model-dir`. Linux's CPU affinity restriction
does not apply on Windows. Model imports are isolated; no change to Rust
production dependencies or provider defaults. The optional `--keyterms` file
is a fixed, independently written list of up to 200 terms, not a list generated
from evaluation references. Compare the same list/unaltered samples to assess
false-positive as well as domain-term rates.

### Sources and model licensing

- [Moonshine streaming architecture and license](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md): streaming ES/EN MIT; not the old noncommercial Spanish Base.
- [Vosk model list](https://alphacephei.com/vosk/models): small ES and EN models Apache-2.0.
- [Sherpa Zipformer 20M English checkpoint](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html): check model attribution before distributing.
- [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR): GPL-3.0 model/library. Lab-only, not linked into or distributed with the MIT/Apache VoxBridge application. Resolve licenses before any product integration.
- [Domain customization](https://moonshine-voice.readthedocs.io/en/stable/models/domain-customization/): published streaming keyterm biasing and decoder LoRA recipe.

### Next acceptance gates

A winning ASR must also pass translation and Piper PCM timing on the same
recordings; WER alone is insufficient. Preserve the held-out corpus for
evaluation. Train only with appropriately licensed public data or consented
recordings, partition by speaker/session, check exact and normalized text
overlap, measure general-domain regression. To deploy, verify two-way real
device playback on the user's Windows machine. The lab does not change the
default profile based on external model-card scores.

## Training the translation stage

This is actual CPU training, not a model identifier or a prompt wrapper. The
lab compares four paths independently for ES→EN and EN→ES:

- OPUS-MT converted to CTranslate2 INT8 (pretrained baseline).
- A 278K-parameter GRU/attention student with random initialization, a
  train-only 768-token SentencePiece vocabulary and cached incremental decoder.
- The same student with sequence-level teacher distillation (half of TRAIN
  labels replaced by teacher predictions; no extra held-out data).
- Pretrained Marian adaptation: freeze all but the final decoder block,
  optimize 16 steps, choose the checkpoint using DEV loss including step zero,
  then convert to INT8. No test-set checkpoint selection.

The 1,080 original synthetic phrase pairs split by template family: 720 train,
144 dev and 216 held-out. All 100 established bilingual dialogues are untouched
and additionally evaluated in each direction. This intentionally small proof
of concept is **not representative of arbitrary natural conversation**.
Custom licensed parallel TSVs can be passed with `--dataset` and
`--provenance`. Rows require `group,split,es,en`; splits are grouped and
normalized sentence overlap with the held-out benchmark is rejected.
Teacher weight hashes, training losses, model size and per-example inference
timing/quality are retained. Character n-gram F1 is a custom 1–6 gram similarity
metric, not standard chrF or a human assessment of translation accuracy.

Run locally with an isolated Python environment:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 ctranslate2==4.9.3 sentencepiece==0.2.3 httpx numpy
python scripts/local_translation_lab.py --language es --output bench-local/training-es --teacher /path/to/opus-mt-es-en --epochs 12 --adapt-steps 16 --threads 2
```

Without `--teacher`, only the supervised scratch model runs. Public teacher
downloads are explicit in the new Actions workflow; no API key is required.
The workflow publishes result JSON, student tokenizer/config and student
weights for both directions. Do not upload custom private datasets or their
per-example reports to public Actions. ASR jobs now trigger on PR open/reopen
or manual dispatch, rather than repeating all nine expensive jobs on each
unrelated training commit; manually rerun after ASR harness/model changes.

### First measured ES→EN experiment (local CPU, 2 threads)

100 untouched dialogue sentences, warmed single-sentence inference:

| Variant | Char n-gram F1 (%) | Exact (%) | Critical lexical match /100 | p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| OPUS-MT INT8 | 74.58 | 22 | 93 | 58.70 / 105.88 |
| Student from scratch | 16.11 | 0 | 36 | 2.41 / 3.20 |
| Distilled student | 16.95 | 0 | 45 | 2.84 / 3.30 |
| Adapted OPUS-MT INT8 | 74.51 | 22 | 95 | 61.82 / 130.96 |

Adaptation (separate execution, same baseline checkpoint/data) trained 4.2M
of 77.9M parameters, reducing dev loss 0.861→0.620 in 21 seconds; step 16
selected. Scratch and distilled checkpoints are ~1.12 MB each, but their
very poor transfer to unseen sentences rules them out for production.
Synthetic holdout F1: 79.42 baseline, 22.12 scratch, 22.37 distilled.
Do not infer a training speed or memory guarantee on the older Windows PC.
The adapted model is not a clear overall improvement; only repeated tests
with meaningful in-domain data and general-domain canaries justify adoption.

### Speech adaptation (next data milestone)

`scripts/prepare_asr_finetune.py` validates a local, rights-declared TSV
(`audio,text,language,speaker,session,split,license`, tab-separated) against
the entire reserved 1,000-clip manifest. It produces train/dev/test JSONL
in Moonshine's documented clip/text format. Speaker and session must not
cross splits, audio must be valid 16 kHz mono PCM16, and duplicate file hashes
and normalized transcript overlap are rejected. Use globally unique session
IDs. The validator cannot establish actual rights or detect every waveform
re-encoding/near-duplicate; also audit sources and speaker IDs manually.

```sh
python scripts/prepare_asr_finetune.py --manifest consented.tsv --heldout bench-local/corpus/manifest.json --language en --output bench-local/asr-en
python -m pip install "moonshine-voice[finetune]==0.1.6"
python -m moonshine_voice.lora --help
```

Follow the linked upstream domain-customization recipe, confirming checkpoint
and language support with the installed CLI; use the chosen language-specific
streaming checkpoint, not an English default for Spanish. For the supported
English recipe, pass `--train-manifest bench-local/asr-en/train.jsonl` and
`--eval-manifest bench-local/asr-en/dev.jsonl --eval --canary`, select with dev
plus general canary, export/quantize using the upstream tools, then measure
the untouched test set and full VoxBridge ASR corpus with `--model-dir`.
Use only consented or suitably licensed audio. **No ASR model was fine-tuned
in this PR**: the only available matched speech corpus is reserved for
evaluation; training on it would invalidate comparison.

## First streaming results

[Actions run](https://github.com/marcell93/VoxBridge/actions/runs/51334381836),
initial ASR commit, 100 clips per candidate/source language; p50/p95 first
ASR final after clip end on the virtual capture clock, not end-to-end audio.
RTF is compute time / clip duration (lower is better). Paced replay is also
available in the artifacts.

| Candidate | WER (%) | First final p50 / p95 (ms) | RTF p95 | Nonempty /100 |
|---|---:|---:|---:|---:|
| Moonshine Tiny ES | 18.58 | 96 / 649 | .237 | 100 |
| Moonshine Tiny EN | 29.86 | 175 / 688 | .372 | 100 |
| Moonshine Small ES | 16.27 | 245 / 800 | .631 | 100 |
| Moonshine Small EN | 16.38 | 157 / 775 | .589 | 100 |
| Vosk Small ES | 17.15 | 525 / 621 | .247 | 100 |
| Vosk Small EN | 33.84 | 416 / 621 | .411 | 100 |
| Zipformer 20M EN | 79.57 | 111 / 606 | .051 | 48 |

Zipformer is disqualified on this run (52 empty transcripts; investigate
checkpoint/endpoint configuration before concluding model quality).
Moonshine Small is the best measured accuracy of these seven configurations;
Tiny ES and Vosk ES deserve CPU testing on low-end hardware. Previous Soniox
fluid WER across the matched 200 utterances was 8.04%; none of the measured
configurations establishes superiority. Remaining jobs are in the linked
run; do not silently assume successful completion or equivalence.

### GPU notebook for Rioplatense Spanish

See [the Colab training workflow](RIOPLATENSE_TRAINING.md) for licensed Common
Voice v26 data intake, speaker-disjoint nested 1/4/8-hour/full LoRA arms,
checkpoint persistence, native INT8 export and an explicitly frozen
dev/test decision. No paid speech providers are involved.
