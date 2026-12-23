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
