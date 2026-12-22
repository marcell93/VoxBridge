# Measuring VoxBridge on a CPU

A quick translation is only useful if it preserves the words. Use the same
recordings to compare two configurations and check both latency and recognition
errors. Keep microphone recordings on your own machine.

## Record once on Windows

From the project root, use Python 3.10+ and the default microphone. The prompts
include minimal pairs such as “El servidor no funciona” and “El servidor
funciona”, and 15 versus 50 users. Read the numbers aloud in Spanish.

```powershell
python -m pip install sounddevice httpx
python scripts/record_bench.py
```

The recorder asks before each recording, stops at ten seconds, and skips
existing files on the next run. It writes 16 kHz mono PCM16 WAVs to
`bench-local/`, which Git ignores. Check the files before timing. Delete one
bad take to record it again. Rebuild the reference report if any audio changes.

To use an existing dataset, pass `--manifest my.csv --audio-dir my-folder`.
Use the [sample CSV](../benchmarks/es.csv) format with one unique WAV filename
and the **human reference** per row. Quote text containing commas. Use consented,
held-out speech. Keep calibration material separate from test recordings.

## Time the speech services

Start the servers in [the local CPU guide](LOCAL_CPU.md). Before starting
Whisper, set the following in its terminal so testing cannot add new clips
to the training set or carry history across examples.

```powershell
$env:VOXBRIDGE_SAVE_CLIPS = "0"
$env:VOXBRIDGE_WHISPER_CONTEXT = "0"
$env:VOXBRIDGE_STT_LEXICON = "hints"
$env:VOXBRIDGE_WHISPER_BEAM_SHORT = "1"
.\scripts\start_stt.ps1
```

For outbound-only calls you can save memory by setting
`$env:VOXBRIDGE_MT_PRELOAD = "es-en"` in the OPUS-MT terminal before launch.
The reverse pair will load on its first request. Default preload is `both`.
To limit PyTorch CPU threads, try `$env:VOXBRIDGE_MT_THREADS = "3"`.
Measure one setting at a time and keep the machine on the same power plan.

With the servers running, collect a baseline in another terminal.

```powershell
python scripts/bench_speech.py --full --out bench-local/main.json
```

Stop Whisper, change only `$env:VOXBRIDGE_WHISPER_BEAM_SHORT = "2"` and
restart it. Repeat the measurement on exactly the same WAVs.

```powershell
python scripts/bench_speech.py --full --baseline bench-local/main.json --out bench-local/beam2.json
```

- Omit `--full` in both commands for Whisper alone. Full mode uses the local
  ES → EN services on 8080 (Whisper), 8082 (OPUS-MT) and 8081 (Piper). The
  client ignores proxy variables and refuses redirects. It never joins a call.
- The report contains aggregate scores, a hash of the ordered WAVs and
  normalized references, and selected settings. Service logs can contain text.
  Use `--show-text` for a private, per-phrase check of recognition and translation.
- One complete warm-up is excluded. Three passes over the corpus follow.
  Set `--repeats 5` for longer runs. Compare the same machine, test set, mode,
  repeats, ambient load and calibration files. Change only the item under test.
- Exit 0 means the run finished and any requested comparison passed. Exit 1
  flags more word edits, empty transcripts, digit or negation mismatches, fewer
  completed stages, or a stage p50 or p95 increase above `--tolerance-pct`
  (default 10). The candidate JSON is still saved. Exit 2 indicates invalid
  input, service failure or an incompatible baseline. Investigate changes
  before adopting a new baseline. Repeat borderline results on an idle CPU.

## Interpret the numbers

| Metric | What it measures |
| --- | --- |
| `stt`, `mt`, `tts` | Round trips in ms, including the local HTTP request and response |
| `total` | Per completed turn, from posting the WAV through receiving the complete synthesized WAV |
| `p50_ms`, `p95_ms` | Nearest-rank median and tail latency. With fewer than 20 trials p95 is the maximum |
| `stt_rtf` | Total STT time divided by input audio duration. Below 1 means processing faster than audio duration on average |
| `wer_pct` | 100 × total word insertions, deletions and substitutions divided by reference words |
| `critical_mismatches` | Turns with a changed ordered sequence of digits or the Spanish words no, nunca, sin, tampoco, nada |
| `empty` | Empty STT results, counted as deletions. They skip MT and TTS and never lower completed-turn timings artificially |

Scoring ignores case and punctuation. Accents and number formatting count,
so “50” and “cincuenta” differ. Inspect flagged phrases. WER scores the Spanish
transcript. Check English meaning and voice quality separately.

Service timings exclude speech, the VAD pause, Rust processing, queued audio,
device playback and the remote call. The Rust trace retains the historical
`4_tts_sent` event key for compatibility. It means synthesized audio is ready.
Measure what the listener hears separately with a consented loopback test.

## Reproduce the audio benchmark without models

```powershell
cargo test --locked --release --no-default-features
python -m pip install numpy fastapi uvicorn python-multipart httpx
python -m unittest discover -s tests -v
cargo run --locked --release --no-default-features --example bench_audio
```

The release binary reports p50 and p95 microseconds for eight seconds of
synthetic PCM, after five warm-ups and 101 measured iterations. It exercises
live framing with preroll, a worst-case single backlog, and resampling a Piper
clip from 22,050 to 16,000 Hz. The framing benchmark uses identical blocks on
both revisions to isolate CPU work from changes in capture cadence.

GitHub Actions builds the same harness against the PR and its base, runs
both on the same Linux runner, and publishes JSON plus a comparison table.
Timings on shared runners are advisory. Failures in deterministic tests block
a passing check, including sample loss, extra previews in the CPU profile and
changes to its pause budget. The current profile finalizes after 300 ms of
hangover plus one 20 ms decision frame in an aligned synthetic turn.
The CI workload uses no voice models, private recordings or microphone.

For a paid, opt-in comparison using the same corpus and local Piper voice, see
[the hybrid cloud test procedure](CLOUD.md). It includes cost estimates and a
minimum p50 improvement gate without relaxing the accuracy checks.
